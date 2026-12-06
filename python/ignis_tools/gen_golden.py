"""Generate Ignis acceptance fixtures on CPU using local reference models."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import tempfile

import safetensors
from safetensors.torch import save_file
import tokenizers
import torch
import transformers

from .tokenizer_corpus import CASES, fuzz_cases

PROMPTS = (
    "The capital of France is",
    "人工智能的发展历程可以分为以下几个阶段：",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
)


def versions():
    return {
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "safetensors": safetensors.__version__,
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temp:
        name = Path(temp.name)
        json.dump(data, temp, ensure_ascii=False, indent=2, sort_keys=True)
        temp.write("\n")
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def update_manifest(out, artifacts):
    path = out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    entries = manifest.setdefault("artifacts", {})
    for artifact in artifacts:
        entries[str(artifact.relative_to(out))] = {"sha256": sha256(artifact), **versions()}
    manifest["versions"] = versions()
    write_json(path, manifest)


def generate_dtype(args):
    output = args.out / "dtype" / "dtype_golden.safetensors"
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    half = raw.view(torch.float16).float()
    bfloat = raw.view(torch.bfloat16).float()
    parts = [
        torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan")]),
        torch.tensor([torch.finfo(torch.float32).max, torch.finfo(torch.float32).tiny]),
        torch.tensor([2.0**-24, 2.0**-25, 1.5 * 2.0**-24, 65504, 65520, 2.0**-133]),
        torch.randn(200_000) * torch.pow(10.0, torch.randint(-8, 9, (200_000,))),
    ]
    for expanded in (half, bfloat):
        positive = expanded[:32768].double()
        midpoints = ((positive[:-1] + positive[1:]) * 0.5).float()
        midpoints = midpoints[torch.isfinite(midpoints)]
        parts.extend((positive[torch.isfinite(positive)].float(), midpoints, -midpoints))
    inputs = torch.cat(parts)
    save_file({
        "f32_inputs": inputs,
        "to_bf16": inputs.bfloat16(),
        "to_f16": inputs.half(),
        "bf16_all_as_f32": bfloat,
        "f16_all_as_f32": half,
    }, output)
    return [output]


def generate_tokenizer(args):
    source = args.tokenizer_json.resolve()
    tok = tokenizers.Tokenizer.from_file(str(source))
    output = args.out / "tokenizer" / f"{args.name}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        def line(value):
            file.write(json.dumps(value, ensure_ascii=False) + "\n")

        line({"meta": {
            "tokenizer_json": str(source), "sha256": sha256(source),
            "tokenizers_version": tokenizers.__version__,
        }})
        for text in (*CASES, *fuzz_cases()):
            for special in (False, True):
                ids = tok.encode(text, add_special_tokens=special).ids
                line({
                    "text": text, "add_special_tokens": special, "ids": ids,
                    "decoded": tok.decode(ids, skip_special_tokens=False),
                    "decoded_skip": tok.decode(ids, skip_special_tokens=True),
                })
    return [output]


def tiny_config(name, config_cls):
    settings = dict(
        vocab_size=512, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32 if name == "qwen3" else 16,
        max_position_embeddings=256, hidden_act="silu", rms_norm_eps=1e-6,
        tie_word_embeddings=name == "qwen2", attention_bias=name == "qwen2",
        bos_token_id=510, eos_token_id=511,
    )
    theta = 1e6 if name == "qwen2" else 10000.0
    rope = {"rope_type": "default"}
    if name == "llama":
        rope = {
            "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 32,
        }
    if int(transformers.__version__.split(".", 1)[0]) >= 5:
        settings["rope_parameters"] = {**rope, "rope_theta": theta}
    else:
        settings["rope_theta"] = theta
        if name == "llama":
            settings["rope_scaling"] = rope
    config = config_cls(**settings)
    config._attn_implementation = "eager"
    return config


@torch.no_grad()
def generate_tiny(args):
    variants = (
        ("llama", transformers.LlamaConfig, transformers.LlamaForCausalLM),
        ("qwen2", transformers.Qwen2Config, transformers.Qwen2ForCausalLM),
        ("qwen3", transformers.Qwen3Config, transformers.Qwen3ForCausalLM),
    )
    artifacts = []
    for name, config_cls, model_cls in variants:
        for dtype in (torch.float32, torch.bfloat16):
            model = model_cls(tiny_config(name, config_cls)).eval()
            for param_name, param in model.named_parameters():
                if param_name.endswith(".bias"):
                    param.uniform_(-0.1, 0.1)
                elif "norm.weight" in param_name:
                    param.uniform_(0.9, 1.1)
                elif "embed_tokens.weight" in param_name:
                    param.uniform_(-0.5, 0.5)
                else:
                    param.uniform_(-0.15, 0.15)
                # Round only parameters. Preserve the HF float32 rotary buffers.
                param.data = param.data.to(dtype)
            out = args.out / "tiny" / (name + ("-bf16" if dtype == torch.bfloat16 else ""))
            model.save_pretrained(out, safe_serialization=True)
            ids = torch.randint(0, 512, (40,), dtype=torch.int32)
            inv_freq = model.model.rotary_emb.inv_freq.detach().float().clone().contiguous()
            logits = model.double()(input_ids=ids.long()[None], use_cache=False).logits[0].float()
            golden = out / "golden.safetensors"
            save_file({"input_ids": ids, "logits": logits.contiguous(), "inv_freq": inv_freq}, golden)
            meta = out / "meta.json"
            write_json(meta, {"architecture": name, "dtype": str(dtype), "versions": versions()})
            artifacts.extend((golden, meta, out / "config.json", out / "model.safetensors"))
    return artifacts


@torch.no_grad()
def generate_model(args):
    source = args.model_dir.resolve()
    tokenizer = transformers.AutoTokenizer.from_pretrained(source, local_files_only=True)
    load = {"local_files_only": True, "attn_implementation": "eager"}

    def load_model(dtype):
        key = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
        return transformers.AutoModelForCausalLM.from_pretrained(source, **load, **{key: dtype}).eval()

    model = load_model(torch.float64)
    result = {}
    prompt_meta = []
    for k, text in enumerate(PROMPTS):
        prompt = tokenizer.encode(text, add_special_tokens=True)[:32]
        ids = torch.tensor([prompt], dtype=torch.long)
        for _ in range(8):
            logits = model(input_ids=ids, use_cache=False).logits
            ids = torch.cat((ids, logits[:, -1].argmax(dim=-1, keepdim=True)), dim=1)
        logits = model(input_ids=ids, use_cache=False).logits[0]
        prefix = f"p{k}"
        result[f"{prefix}.input_ids"] = ids[0].int().contiguous()
        result[f"{prefix}.prompt_len"] = torch.tensor([len(prompt)], dtype=torch.int32)
        result[f"{prefix}.logits"] = logits.float().contiguous()
        prompt_meta.append({"text": text, "prompt_len": len(prompt)})
    del model
    model = load_model(torch.float32)
    largest_difference = 0.0
    for k, meta in enumerate(prompt_meta):
        prefix = f"p{k}"
        ids = result[f"{prefix}.input_ids"].long()[None]
        fp32 = model(input_ids=ids, use_cache=False).logits[0].float()
        difference = (fp32 - result[f"{prefix}.logits"]).abs().max().item()
        meta["noise_floor_fp32_vs_fp64"] = difference
        largest_difference = max(largest_difference, difference)
    out = args.out / "real" / args.name
    out.mkdir(parents=True, exist_ok=True)
    golden = out / "golden.safetensors"
    save_file(result, golden)
    meta = out / "meta.json"
    write_json(meta, {
        "model_dir": str(source), "config_sha256": sha256(source / "config.json"),
        "noise_floor_fp32_vs_fp64": largest_difference, "prompts": prompt_meta,
        "versions": versions(),
    })
    return [golden, meta]


def main():
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="subcommand", required=True)
    for name, handler in (
        ("dtype", generate_dtype), ("tokenizer", generate_tokenizer),
        ("tiny", generate_tiny), ("model", generate_model),
    ):
        command = subcommands.add_parser(name)
        command.add_argument("--out", type=Path, required=True, help="root directory for golden fixtures")
        if name == "tokenizer":
            command.add_argument("--tokenizer-json", type=Path, required=True)
            command.add_argument("--name", required=True)
        elif name == "model":
            command.add_argument("--model-dir", type=Path, required=True)
            command.add_argument("--name", required=True)
        command.set_defaults(handler=handler)
    args = parser.parse_args()
    if hasattr(args, "name") and (Path(args.name).name != args.name or args.name in {"", ".", ".."}):
        parser.error("--name must be a single filename component")
    args.out = args.out.resolve()
    torch.manual_seed(1234)
    torch.set_num_threads(16)
    torch.use_deterministic_algorithms(True)
    update_manifest(args.out, args.handler(args))


if __name__ == "__main__":
    main()
