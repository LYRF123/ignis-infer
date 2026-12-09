"""Generate and verify the M2 differential fixtures using pinned Transformers."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from safetensors.torch import load_file, save_file

from .qwen4_hf_exact import PATCH_HASH, apply_exact64, check_environment, load_checkpoint, modeling
from . import qwen4_spec_ref


def tiny_ids(length):
    ids = [(19 + 73 * i) % 319 for i in range(length)]
    for i in (0, 5, 6, 17, 30):
        ids[i] = 319
    return ids


def tensor(model, ids):
    return torch.tensor([ids], dtype=torch.long, device=model.lm_head.weight.device)


def run(model, ids, cache=None, keep=0):
    return model(tensor(model, ids), cache=cache, use_cache=True, logits_to_keep=keep)


def continuations(model, cache, first, steps):
    scores, ids, margins = [], [], []
    logits = first
    for step in range(steps):
        top = logits.topk(2)
        next_id = int(top.indices[0])
        scores.append(logits.float().cpu())
        ids.append(next_id)
        margins.append(float(top.values[0] - top.values[1]))
        if step + 1 < steps:
            out = run(model, [next_id], cache, keep=1)
            cache, logits = out.cache, out.logits[0, -1]
    return {"decode_ids": torch.tensor(ids, dtype=torch.int32),
            "decode_logits": torch.stack(scores), "decode_margins": torch.tensor(margins, dtype=torch.float64)}


@contextmanager
def observe(model, output, prefix, streams=False, selections=False, sparse_start=0):
    hooks = []
    hidden, routers, margins, masks, mask_margins, mask_peaks = [], [], [], [], [], []
    module = modeling()
    orig_select = module.select_compression_indices
    if streams:
        hooks.append(model.model.embed_tokens.register_forward_hook(
            lambda _m, _a, out: hidden.append(out[0].repeat(1, model.config.hc_count).float().cpu())))
    for layer in model.model.layers:
        if streams:
            hooks.append(layer.register_forward_hook(lambda _m, _a, out: hidden.append(out[0].float().cpu())))

        def router(_m, _a, out):
            logits, _, ids = out
            k = ids.shape[-1]
            tops = logits.topk(k + 1, dim=-1).values
            routers.append(ids.sort(dim=-1).values.int().cpu())
            margins.append((tops[:, k - 1] - tops[:, k]).cpu())

        hooks.append(layer.mlp.gate.register_forward_hook(router))

    def capture(scores, attention_mask, budget, group_size, include_tail=True):
        selection = orig_select(scores, attention_mask, budget, group_size, include_tail)
        # Full, unpadded prefill. Group j is eligible from position G*j+G-1.
        p = torch.arange(scores.shape[-2], device=scores.device)
        groups = torch.arange(scores.shape[-1], device=scores.device)
        valid = groups[None, :] < ((p + 1) // group_size)[:, None]
        eligible = scores[0].masked_fill(~valid, -torch.inf)
        k = budget // group_size
        gaps = torch.full((len(p),), math.inf, dtype=scores.dtype, device=scores.device)
        peak = torch.zeros_like(gaps)
        if eligible.shape[-1] > k:
            tops = eligible[sparse_start:].topk(k + 1, dim=-1).values
            runner_up = tops[:, k]
            # With fewer than k + 1 eligible groups, no group competes at the cutoff.
            gaps[sparse_start:] = torch.where(torch.isneginf(runner_up), math.inf, tops[:, k - 1] - runner_up)
            best = tops[:, 0]
            peak[sparse_start:] = best.masked_fill(torch.isneginf(best), 0).abs()
        normalized = selection[0, sparse_start:].masked_fill(selection[0, sparse_start:] < 0,
                                                             torch.iinfo(torch.int32).max)
        normalized = normalized.sort(dim=-1).values
        masks.append(normalized.masked_fill(normalized == torch.iinfo(torch.int32).max, -1).int().cpu())
        mask_margins.append(gaps[sparse_start:].double().cpu())
        mask_peaks.append(peak[sparse_start:].double().cpu())
        return selection

    if selections:
        module.select_compression_indices = capture
    try:
        yield
    finally:
        module.select_compression_indices = orig_select
        for hook in hooks:
            hook.remove()
    gathered = dict(router=torch.stack(routers), router_margins=torch.stack(margins))
    if streams:
        gathered["streams"] = torch.stack(hidden)
    if selections:
        gathered.update(selection=torch.stack(masks), selection_margins=torch.stack(mask_margins),
                        selection_peaks=torch.stack(mask_peaks))
    output.update({prefix + key: value for key, value in gathered.items()})


def selftest(directory):
    ids = tiny_ids(40)
    with apply_exact64() as hf, torch.inference_mode():
        model = load_checkpoint(directory)
        lazy = model.model.layers[0].mlp.experts
        expert = hf.Qwen4MoeTextExperts(model.config).double()
        for i in range(lazy.num_experts):
            gu, down = lazy.expert_weights(i)
            expert.gate_up_proj[i].copy_(gu)
            expert.down_proj[i].copy_(down)
        rng = torch.Generator().manual_seed(42)
        x = torch.randn((16, lazy.hidden_dim), generator=rng, dtype=torch.float64)
        routes = torch.arange(16 * 2).reshape(16, 2) % lazy.num_experts
        w = torch.rand((16, 2), generator=rng, dtype=torch.float64)
        torch.testing.assert_close(lazy(x, routes, w), expert(x, routes, w), rtol=0, atol=0)
        exact = run(model, ids).logits
        for chunks in ([1] * 40, [3, 5, 1, 7, 13, 11], [1, 1, 38], [12] + [1] * 28, [11, 1, 1, 27]):
            cache, offset, outputs = None, 0, []
            for count in chunks:
                output = run(model, ids[offset:offset + count], cache)
                cache = output.cache
                outputs.append(output.logits)
                offset += count
            torch.testing.assert_close(torch.cat(outputs, dim=1), exact, rtol=0, atol=1e-12)
        ref = qwen4_spec_ref.forward(model, ids)
        torch.testing.assert_close(ref, exact[0], rtol=0, atol=1e-12)
    with apply_exact64(exact=False), torch.inference_mode():
        stock = run(model, ids).logits
    result = {"selftest_lazy_bit_exact": True, "selftest_spec_max_abs": (ref - exact[0]).abs().max().item(),
              "selftest_stock_max_abs": (stock - exact).abs().max().item()}
    print(json.dumps(result, sort_keys=True))
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, metadata):
    path.write_text(json.dumps(metadata, sort_keys=True, indent=2, ensure_ascii=False) + "\n")


def tiny(args, environment):
    selftest(args.model_dir)
    a, b = tiny_ids(40), tiny_ids(200)
    results = {"a_ids": torch.tensor(a, dtype=torch.int32), "b_ids": torch.tensor(b, dtype=torch.int32)}
    with apply_exact64(), torch.inference_mode():
        model = load_checkpoint(args.model_dir)
        with observe(model, results, "a_", streams=True, selections=True):
            prefill = run(model, a)
        results["a_exact"] = prefill.logits[0].double().cpu()
        results["b_exact"] = run(model, b, keep=16).logits[0].double().cpu()
        results.update(continuations(model, prefill.cache, prefill.logits[0, -1], 16))
    with apply_exact64(exact=False), torch.inference_mode():
        results["a_stock"] = run(model, a).logits[0].double().cpu()
    # Stream snapshots are small in F32 and retain the FP64 reference at
    # substantially finer resolution than the layerwise acceptance threshold.
    results = {key: value.contiguous() for key, value in results.items()}
    stamps = {p.name: sha256(p) for p in sorted(args.model_dir.glob("*.safetensors"))}
    metadata = dict(environment, shards=stamps, patch_sha256=PATCH_HASH, prompts={"a": a, "b": b})
    stem = args.out / "tiny_hf_golden"
    if args.check_committed:
        committed = load_file(stem.with_suffix(".safetensors"))
        manifest = json.loads(stem.with_suffix(".json").read_text())
        for field in ("transformers_commit", "shards", "patch_sha256", "prompts"):
            if metadata[field] != manifest[field]:
                raise ValueError(f"Tiny provenance changed: {field}")
        if committed.keys() != results.keys():
            raise ValueError("Committed tiny golden keys differ")
        for key in results:
            torch.testing.assert_close(committed[key], results[key], rtol=0, atol=1e-10, msg=key)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        destination = stem.with_suffix(".safetensors")
        save_file(results, destination)
        if destination.stat().st_size > 512 * 1024:
            destination.unlink()
            raise ValueError("Tiny golden exceeds 512 KiB")
        write_json(stem.with_suffix(".json"), metadata)


def prompts(directory):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer-compat" / "tokenizer.json"))
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    template_file = directory / "tokenizer-compat" / "chat_template.jinja"
    if not template_file.is_file():
        template_file = directory / "chat_template.jinja"
    if template_file.is_file():
        template = template_file.read_text()
    else:
        cfg = json.loads((directory / "tokenizer_config.json").read_text())
        template = cfg["chat_template"]
    reasoning = "A shop discounts a $64 item by 25%, then charges 10% tax. What is the final price?"
    rendered, _ = render_jinja_template(conversations=[[{"role": "user", "content": reasoning}]],
                                         chat_template=template, add_generation_prompt=True)
    texts = [
        "The capital of France is Paris, and the Seine flows through the city.",
        rendered[0],
        "请用简短的中文解释为什么月亮看起来会改变形状。",
        "देवनागरी में नमस्ते। Tiếng Việt có dấu và cafe\u0301 uses a combining accent.",
        "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        "An EOS appears inside this prompt before the next sentence.",
    ]
    ids = [encode(text) for text in texts]
    ids[5] = ids[5][:4] + [248044] + ids[5][4:8] + [248046] + ids[5][8:]
    long_text = "".join(f"Sentence {i}: report the next observation in the series.\n" for i in range(256))
    long_ids = encode(long_text)[:2304]
    if len(long_ids) != 2304:
        raise ValueError("P7 source text tokenizes to fewer than 2304 tokens")
    ids.append(long_ids)
    texts.append(tokenizer.decode(long_ids, skip_special_tokens=False))
    return list(zip(texts, ids))


def real(args, environment):
    selftest(args.tiny_model_dir)
    if args.device == "cuda" and torch.cuda.mem_get_info()[0] < 60 * 1024 ** 3:
        raise RuntimeError("Real exact64 golden requires at least 60 GiB free CUDA memory")
    prompt_cases = prompts(args.model_dir)
    answers = {}
    manifest = {}
    with apply_exact64(), torch.inference_mode():
        model = load_checkpoint(args.model_dir, args.device)
        for number, (text, ids) in enumerate(prompt_cases, 1):
            prefix = f"p{number}_"
            manifest[f"p{number}"] = {"text": text, "ids": ids}
            answers[prefix + "ids"] = torch.tensor(ids, dtype=torch.int32)
            if number == 7:
                sparse = model.config.indexer_budget + model.config.indexer_compress_ratio - 1
                with observe(model, answers, prefix, selections=True, sparse_start=sparse):
                    backbone = model.model(tensor(model, ids), use_cache=True)
                wanted = sorted({0, 1, 2, 3, 511, 1023, *range(2047, 2052), *range(len(ids) - 64, len(ids))})
                hidden = backbone.last_hidden_state[0]
                answers[prefix + "positions"] = torch.tensor(wanted, dtype=torch.int32)
                stored, best, values = [], [], []
                for start in range(0, len(ids), 64):
                    logits = model.lm_head(hidden[start:start + 64])
                    tops = logits.topk(20, dim=-1)
                    best.append(tops.indices.int().cpu())
                    values.append(tops.values.cpu())
                    inside = [p - start for p in wanted if start <= p < start + len(logits)]
                    if inside:
                        stored.append(logits[inside].float().cpu())
                answers[prefix + "logits"] = torch.cat(stored)
                answers[prefix + "top20_ids"] = torch.cat(best)
                answers[prefix + "top20_values"] = torch.cat(values)
            else:
                with observe(model, answers, prefix, streams=number == 1):
                    output = run(model, ids)
                answers[prefix + "logits"] = output.logits[0].float().cpu()
                tops = output.logits[0].topk(6, dim=-1)
                answers[prefix + "top6_ids"] = tops.indices.int().cpu()
                answers[prefix + "top6_values"] = tops.values.cpu()
                answers.update({prefix + key: value for key, value in
                                continuations(model, output.cache, output.logits[0, -1], 32).items()})
            print(f"Generated P{number} with {len(ids)} tokens", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in answers.items()}, args.out / "real_hf_golden.safetensors")
    metadata = dict(environment, patch_sha256=PATCH_HASH, prompts=manifest)
    if args.device == "cuda":
        metadata["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        metadata["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    write_json(args.out / "real_hf_golden.json", metadata)


def real_stock(args):
    from transformers import FineGrainedFP8Config, Qwen4MoeForConditionalGeneration

    golden = load_file(args.out / "real_hf_golden.safetensors")
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map=args.device, local_files_only=True,
        quantization_config=FineGrainedFP8Config(dequantize=True),
    ).eval()
    metrics = {}
    with torch.inference_mode():
        for n in range(1, 7):
            ids = golden[f"p{n}_ids"].to(device=args.device, dtype=torch.long).unsqueeze(0)
            ref = golden[f"p{n}_logits"]
            actual = model(input_ids=ids, use_cache=False).logits[0].float().cpu()
            ref_prob = ref.log_softmax(dim=-1)
            kl = (ref_prob.exp() * (ref_prob - actual.log_softmax(dim=-1))).sum(dim=-1)
            metrics[f"p{n}"] = {
                "cosine": torch.nn.functional.cosine_similarity(ref, actual).mean().item(),
                "top1": (ref.argmax(dim=-1) == actual.argmax(dim=-1)).float().mean().item(),
                "kl": kl.mean().item(),
            }
    if args.device == "cuda":
        metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        metrics["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    write_json(args.out / "real_stock.json", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-env")
    for name in ("selftest", "tiny", "real", "real-stock"):
        command = sub.add_parser(name)
        command.add_argument("--model-dir", required=True, type=Path)
        if name != "selftest":
            command.add_argument("--out", required=True, type=Path)
        if name == "tiny":
            command.add_argument("--check-committed", action="store_true")
        if name == "real":
            command.add_argument("--tiny-model-dir", type=Path, required=True)
        if name.startswith("real"):
            command.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    environment = check_environment()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(12, os.cpu_count() or 1))
    if args.command == "check-env":
        print(json.dumps(environment, sort_keys=True))
    elif args.command == "selftest":
        selftest(args.model_dir)
    elif args.command == "tiny":
        tiny(args, environment)
    elif args.command == "real":
        real(args, environment)
    else:
        real_stock(args)


if __name__ == "__main__":
    main()
