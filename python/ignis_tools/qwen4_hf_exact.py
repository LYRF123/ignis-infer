"""Pinned Hugging Face Qwen4 with FP64 math and strict checkpoint loading."""

import ast
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import textwrap

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

TRANSFORMERS_COMMIT = "cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9"
EXACT_PATCHES = {
    "Qwen4MoeTextRMSNorm.forward": (2, 0),
    "Qwen4MoeTextRMSNormGated.forward": (0, 2),
    "torch_chunk_gated_delta_rule": (0, 1),
    "torch_recurrent_gated_delta_rule": (0, 1),
    "Qwen4MoeTextGatedDeltaNet.forward": (2, 0),
    "Qwen4MoeTextTopKRouter.forward": (0, 1),
    "Qwen4MoeTextQSAIndexer.forward": (3, 0),
    "eager_attention_forward": (0, 1),
}
PATCH_HASH = hashlib.sha256(
    json.dumps([EXACT_PATCHES, "stable index top-k", "stable exact router top-k"], sort_keys=True).encode()
).hexdigest()


def check_environment():
    if sys.version_info[:2] < (3, 11):
        raise RuntimeError("The pinned Transformers revision requires Python 3.11 or newer")
    dist = importlib.metadata.distribution("transformers")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = direct.get("vcs_info", {}).get("commit_id")
    if commit != TRANSFORMERS_COMMIT:
        raise RuntimeError(f"Expected Transformers {TRANSFORMERS_COMMIT}, found {commit}")
    for package in ("fla", "causal_conv1d", "kernels"):
        if importlib.util.find_spec(package) is not None:
            raise RuntimeError(f"{package} is importable and can override the reference kernels")
    modeling()
    return {"transformers_commit": commit, "transformers_version": dist.version,
            "torch": torch.__version__, "python": sys.version.split()[0]}


def modeling():
    from transformers.models.qwen4_moe import modeling_qwen4_moe
    return modeling_qwen4_moe


class ExactRewrite(ast.NodeTransformer):
    def __init__(self, stable_index=False, stable_router=False):
        self.float_calls = 0
        self.dtype_constants = 0
        self.stable_index = stable_index
        self.stable_router = stable_router
        self.topk = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "float" and not node.args and not node.keywords:
            node.func.attr = "double"
            self.float_calls += 1
        return node

    def visit_Assign(self, node):
        self.generic_visit(node)
        value = node.value
        if (self.stable_router and isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                and isinstance(value.func.value, ast.Name) and value.func.value.id == "torch"
                and value.func.attr == "topk"):
            self.topk += 1
            order, = ast.parse(
                "stable_ids = torch.argsort(router_logits, dim=-1, descending=True, stable=True)[..., :self.top_k]"
            ).body
            node.value = ast.parse("(router_probs.gather(-1, stable_ids), stable_ids)", mode="eval").body
            return [ast.copy_location(order, node), node]
        return node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "torch" and node.attr in {"float", "float32"}:
            node.attr = "float64"
            self.dtype_constants += 1
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if self.stable_index and node.name == "select_topk_indices":
            node.body.insert(0, ast.parse("deterministic = True").body[0])
        return node


def rewritten(module, function, transform):
    source = textwrap.dedent(inspect.getsource(inspect.unwrap(function)))
    tree = ast.parse(source)
    # Upstream forward decorators are needed for cache aliases and RoPE.
    # Their original expressions are evaluated in the pinned module namespace.
    tree = ast.fix_missing_locations(transform.visit(tree))
    local = {}
    exec(compile(tree, inspect.getsourcefile(function) or "<exact64>", "exec"), vars(module), local)
    return local[inspect.unwrap(function).__name__]


@contextmanager
def apply_exact64(exact=True):
    """Patch only the pinned text math for the duration of the caller."""
    module = modeling()
    changes = []
    try:
        for name, counts in {"select_topk_indices": (0, 0), **(EXACT_PATCHES if exact else {})}.items():
            group, _, method = name.rpartition(".")
            owner = getattr(module, group) if group else module
            original = getattr(owner, method)
            rewrite = ExactRewrite(stable_index=name == "select_topk_indices",
                                   stable_router=name == "Qwen4MoeTextTopKRouter.forward")
            patch = rewritten(module, original, rewrite)
            if (rewrite.float_calls, rewrite.dtype_constants) != counts:
                raise RuntimeError(f"Unexpected exact64 rewrite count in {name}")
            if rewrite.stable_router and rewrite.topk != 1:
                raise RuntimeError("The pinned router top-k call changed")
            changes.append((owner, method, original))
            setattr(owner, method, patch)
        yield module
    finally:
        for owner, method, original in reversed(changes):
            setattr(owner, method, original)


def fp8_lut(device):
    raw = torch.arange(256, device="cpu", dtype=torch.int16).to(torch.uint8)
    return raw.view(torch.float8_e4m3fn).float().double().to(device)


class Checkpoint:
    """Consume each indexed tensor once and verify shard headers against the index."""

    def __init__(self, directory):
        self.directory = Path(directory)
        index = json.loads((self.directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.pending = {}
        self.headers = {}
        shards = {}
        for key, filename in index.items():
            if Path(filename).name != filename or filename in ("", ".", ".."):
                raise ValueError(f"Invalid checkpoint shard name {filename!r}")
            shards.setdefault(filename, set()).add(key)
        for filename, expected in sorted(shards.items()):
            path = self.directory / filename
            with path.open("rb") as stream:
                length = int.from_bytes(stream.read(8), "little")
                if not 0 < length <= min(100_000_000, path.stat().st_size - 8):
                    raise ValueError(f"Invalid checkpoint header size {path.name}")
                header = json.loads(stream.read(length))
            names = set(header) - {"__metadata__"}
            if names != expected:
                raise ValueError(f"Index disagrees with {path.name}")
            self.headers[path] = (8 + length, header)
            for name in names:
                if name.startswith(("model.visual.", "visual.", "mtp.")):
                    continue
                mapped = "model." + name.removeprefix("model.language_model.") if name.startswith(
                    "model.language_model.") else name
                if mapped in self.pending:
                    raise ValueError(f"Duplicate name after mapping {name}")
                self.pending[mapped] = (path, name)

    def tensor(self, key, dtype=None, shape=None):
        path, name = self.pending.pop(key)
        with safe_open(path, framework="pt", device="cpu") as file:
            value = file.get_tensor(name)
        if (dtype is not None and value.dtype != dtype) or (shape is not None and tuple(value.shape) != tuple(shape)):
            raise ValueError(f"Unexpected tensor layout for {name}: {value.dtype} {tuple(value.shape)}")
        return value

    def rows(self, prefix):
        keys = [key for key in self.pending if key.startswith(prefix + ".shard_")]
        expected = [f"{prefix}.shard_{i}.weight" for i in range(len(keys))]
        if not keys or set(keys) != set(expected):
            raise ValueError(f"Incomplete PLE shard list at {prefix}")
        for key in expected:
            path, name = self.pending.pop(key)
            header_size, header = self.headers[path]
            entry = header[name]
            start, end = entry["data_offsets"]
            shape = tuple(entry["shape"])
            if (entry["dtype"] != "F8_E4M3" or len(shape) != 2 or min(shape) <= 0 or start < 0
                    or math.prod(shape) != end - start or header_size + end > path.stat().st_size):
                raise ValueError(f"Invalid FP8 table shard {name}")
            yield np.memmap(path, dtype=np.uint8, mode="r", offset=header_size + start, shape=shape)


class ShardedFp8Rows(nn.Module):
    def __init__(self, shards, scale, shape, dtype, device):
        super().__init__()
        self.shards = list(shards)
        self.rows_per_shard, width = self.shards[0].shape
        if (len(self.shards) * self.rows_per_shard, width) != tuple(shape) or any(
                array.shape != self.shards[0].shape for array in self.shards):
            raise ValueError("PLE shard dimensions disagree with HF")
        self.scale = scale
        self.dtype = dtype
        self.lut = fp8_lut("cpu")
        # Upstream Qwen4MoeTextPleEmbedding reads self.ngram_embedding.weight.device before lookup.
        self.register_buffer("weight", torch.empty(0, dtype=torch.float8_e4m3fn, device=device), persistent=False)

    def forward(self, ids):
        row_ids = ids.cpu().numpy()
        flat = row_ids.reshape(-1)
        width = self.shards[0].shape[1]
        raw = np.empty((flat.size, width), dtype=np.uint8)
        if np.any(flat < 0) or np.any(flat >= self.rows_per_shard * len(self.shards)):
            raise IndexError("PLE table index outside checkpoint")
        for shard, table in enumerate(self.shards):
            start = shard * self.rows_per_shard
            hit = (flat >= start) & (flat < start + self.rows_per_shard)
            raw[hit] = table[flat[hit] - start]
        values = (self.lut[torch.from_numpy(raw).long()] * self.scale).to(torch.bfloat16)
        return values.reshape(*row_ids.shape, width).to(device=self.weight.device, dtype=self.dtype)


class LazyFp8Experts(nn.Module):
    def __init__(self, reader, prefix, stock, block_size, device, dtype):
        super().__init__()
        self.num_experts = stock.num_experts
        self.hidden_dim = stock.hidden_dim
        self.intermediate_dim = stock.intermediate_dim
        self.act_fn = stock.act_fn
        self.block_size = block_size
        self.lut = fp8_lut(device)
        self.dtype = dtype
        self.experts = []
        for i in range(self.num_experts):
            expert = []
            for name, n, k in (("gate_proj", self.intermediate_dim, self.hidden_dim),
                               ("up_proj", self.intermediate_dim, self.hidden_dim),
                               ("down_proj", self.hidden_dim, self.intermediate_dim)):
                path = f"{prefix}.{i}.{name}"
                raw = reader.tensor(path + ".weight", torch.float8_e4m3fn, (n, k)).view(torch.uint8)
                bn, bk = block_size
                grid = ((n + bn - 1) // bn, (k + bk - 1) // bk)
                scales = reader.tensor(path + ".weight_scale_inv", torch.float32, grid)
                if not bool(torch.isfinite(scales).all() and (scales > 0).all()):
                    raise ValueError(f"Invalid FP8 scale at {path}")
                expert.append((raw.to(device), scales.to(device)))
            self.experts.append(tuple(expert))

    def weight(self, pair):
        raw, scales = pair
        bn, bk = self.block_size
        n, k = raw.shape
        # Expand scales along weight axes. FP8 times FP32 is exact in FP64.
        scale = scales.repeat_interleave(bn, 0).repeat_interleave(bk, 1)[:n, :k]
        return (self.lut[raw.long()] * scale).to(self.dtype)

    def expert_weights(self, expert):
        gate, up, down = self.experts[expert]
        return torch.cat((self.weight(gate), self.weight(up))), self.weight(down)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().flatten()
        for expert in expert_hit.tolist():
            if expert == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert])
            gate_up, down = self.expert_weights(expert)
            gate, up = F.linear(hidden_states[token_idx], gate_up).chunk(2, dim=-1)
            values = F.linear(self.act_fn(gate) * up, down)
            values = values * top_k_weights[token_idx, top_k_pos, None]
            output.index_add_(0, token_idx, values.to(output.dtype))
        return output


def load_checkpoint(directory, device="cpu", dtype=torch.float64):
    root = json.loads((Path(directory) / "config.json").read_text())
    module = modeling()
    config = module.Qwen4MoeTextConfig(**root.get("text_config", root))
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    block = tuple(root["quantization_config"]["weight_block_size"])
    reader = Checkpoint(directory)
    with torch.device("meta"):
        model = module.Qwen4MoeForCausalLM(config)
    for name, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{name}"
        layer.mlp.experts = LazyFp8Experts(reader, prefix + ".mlp.experts", layer.mlp.experts, block, device, dtype)
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            path = prefix + ".ple.ple_embedding.ngram_embedding"
            scale = reader.tensor(path + ".weight_scale", torch.bfloat16, (1,)).item()
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid PLE scale at {path}")
            emb.ngram_embedding = ShardedFp8Rows(reader.rows(path), scale, emb.ngram_embedding.weight.shape,
                                                 dtype, device)
    for name, param in list(model.named_parameters()):
        parent, _, leaf = name.rpartition(".")
        value = reader.tensor(name, torch.bfloat16, param.shape)
        setattr(model.get_submodule(parent), leaf, nn.Parameter(value.to(device=device, dtype=dtype), requires_grad=False))
    for name, buf in list(model.named_buffers()):
        parent, _, leaf = name.rpartition(".")
        owner = model.get_submodule(parent)
        if isinstance(owner, ShardedFp8Rows) and leaf == "weight":
            # The PLE device buffer is initialized by the wrapper.
            continue
        if isinstance(owner, module.Qwen4MoeTextRotaryEmbedding):
            if leaf not in {"inv_freq", "original_inv_freq"}:
                raise ValueError(f"Unexpected RoPE buffer {name}")
            value, _ = owner.compute_default_rope_parameters(config)
        else:
            if not isinstance(owner, module.Qwen4MoeTextNGramEmbedding):
                raise ValueError(f"Unexpected persistent buffer {name}")
            if leaf == "layer_multipliers":
                expected = module._build_layer_multipliers(config.vocab_size, config.ngram_size,
                                                           owner.ple_layer_index, config.seed)
            elif leaf == "ngram_heads_vocab_sizes":
                expected = torch.tensor(owner.head_vocab_sizes)
            elif leaf == "ngram_heads_offsets":
                expected = torch.tensor(owner.head_offsets)
            else:
                raise ValueError(f"Unexpected PLE buffer {name}")
            value = reader.tensor(name, torch.int64, buf.shape)
            if not torch.equal(value, expected):
                raise ValueError(f"Checkpoint buffer disagrees with HF: {name}")
        setattr(owner, leaf, value.to(device=device))
    if reader.pending:
        raise ValueError(f"Unused checkpoint keys: {sorted(reader.pending)[:20]}")
    return model.eval()
