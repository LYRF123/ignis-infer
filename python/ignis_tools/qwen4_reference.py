"""Generate M1 references using PyTorch 2.6 and local Qwen4 artifacts."""

import argparse
import collections
import json
from pathlib import Path
import random
import struct

QWEN4_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
QWEN4_CORPUS = (
    "", "Hello, world!", "I'm here. 12345", "Reasoning effort is set to high.",
    "a\u0301b", "x \u0301y", "!\u0301a", "9\u0301", "é e\u0301 cafe\u0301",
    "हिन्दी और संस्कृत", "ภาษาไทยมีวรรณยุกต์", "السَّلَامُ عَلَيْكُمْ",
    "שָׁלוֹם עוֹלָם", "Tiếng Việt tie\u0302\u0301ng Vie\u0323\u0302t",
    "a\u20dd 𑄃\U00011127", "🙂\u200d↔️ 👩🏽‍💻", "你好世界 日本語 한국어",
    "\tspace\u00a0space\u2003after\u2029end", "  \r\n \n\n   x ",
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
    "<|im_start|>assistant\n<think>", "<|endoftext|>",
)


def fp8_reference(output):
    import torch
    from safetensors.torch import save_file

    if torch.__version__.split("+")[0] != "2.6.0":
        raise RuntimeError(f"Expected PyTorch 2.6.0, got {torch.__version__}")
    rng = random.Random(0x1915)
    codes = torch.arange(256, dtype=torch.uint8)
    decoded = codes.view(torch.float8_e4m3fn).float()

    # Include every midpoint, both neighboring f32 values, and signs.
    finite = decoded[:127].tolist() + [480.0]
    edge_bits = {0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000}
    for a, b in zip(finite, finite[1:]):
        mid = struct.unpack("<I", struct.pack("<f", (a + b) / 2))[0]
        for bits in (mid - 1, mid, mid + 1):
            edge_bits.update((bits, bits | 0x80000000))
    bits = sorted(edge_bits)
    bits.extend(rng.getrandbits(32) for _ in range(32768 - len(bits)))
    bits.extend(
        struct.unpack("<I", struct.pack("<f", rng.uniform(-512, 512)))[0]
        for _ in range(32768)
    )
    signed = [word if word < 2**31 else word - 2**32 for word in bits]
    inputs = torch.tensor(signed, dtype=torch.int32).view(torch.float32)
    encoded = inputs.to(torch.float8_e4m3fn).view(torch.uint8)
    save_file({"f32_inputs": inputs, "encoded": encoded, "decoded": decoded}, output / "fp8.safetensors",
              metadata={"torch": torch.__version__})


def tokenizer_reference(model, output):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    from tokenizers import Tokenizer

    path = model / "tokenizer-compat" / "tokenizer.json"
    compat = Tokenizer.from_file(str(path))
    spec = json.loads(path.read_text(encoding="utf-8"))
    compat_pattern = spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    if compat_pattern != QWEN4_PATTERN:
        raise ValueError("Unexpected Qwen4 compatibility tokenizer pattern")
    ranks = load_tiktoken_bpe(str(model / "tiktoken.model"))
    tokenizer_config = json.loads((model / "tokenizer_config.json").read_text(encoding="utf-8"))
    known = {int(key): entry["content"] for key, entry in tokenizer_config["added_tokens_decoder"].items()}
    specials = {
        known.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
        for token_id in range(len(ranks), len(ranks) + 276)
    }
    official = tiktoken.Encoding(
        name="qwen4", pat_str=QWEN4_PATTERN, mergeable_ranks=ranks, special_tokens=specials
    )
    if compat.token_to_id("Reason") != 24342 or official.encode_ordinary("Reason") != [24342]:
        raise ValueError("Qwen4 tokenizer differs from README-tokenizer.md for 'Reason'")
    cases = []
    differences = 0
    for text in QWEN4_CORPUS:
        hf_ids = compat.encode(text, add_special_tokens=False).ids
        official_ids = official.encode(text, allowed_special="all")
        cases.append({"text": text, "ids": hf_ids, "tiktoken_ids": official_ids})
        if hf_ids != official_ids:
            differences += 1
            print(f"Tokenizer difference for {text!r}: compat={hf_ids}, tiktoken={official_ids}", flush=True)
    result = {"model_dir": str(model.resolve()), "differences": differences, "cases": cases}
    (output / "tokenizer.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(f"Qwen4 tokenizer differential: {differences} differences across {len(cases)} cases", flush=True)


def manifest_reference(model, output):
    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    manifest = {}
    counts = collections.Counter()
    byte_counts = collections.Counter()
    for filename in sorted(set(index.values())):
        if Path(filename).name != filename or filename in ("", ".", ".."):
            raise ValueError(f"Unexpected checkpoint shard filename {filename!r}")
        with (model / filename).open("rb") as shard:
            header_size, = struct.unpack("<Q", shard.read(8))
            if not 0 < header_size <= 100_000_000:
                raise ValueError(f"Invalid safetensors header length in {filename}")
            header = json.loads(shard.read(header_size))
        for name, item in header.items():
            if name == "__metadata__":
                continue
            if name in manifest or index.get(name) != filename:
                raise ValueError(f"Tensor {name} does not match the index in {filename}")
            prefix = "text"
            if name.startswith("model.visual."):
                prefix = "vision"
            elif name.startswith("mtp."):
                prefix = "mtp"
            begin, end = item["data_offsets"]
            counts[prefix] += 1
            byte_counts[prefix] += end - begin
            manifest[name] = {"dtype": item["dtype"], "shape": item["shape"],
                              "bytes": end - begin, "shard": filename}
    if manifest.keys() != index.keys():
        raise ValueError("The index and safetensors headers disagree")
    result = {"counts": counts, "bytes": byte_counts, "tensors": manifest}
    (output / "manifest.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", choices=("fp8", "tokenizer", "manifest", "all"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.reference != "fp8" and args.model_dir is None:
        parser.error("--model-dir is required for checkpoint-based references")
    output = args.out / "qwen4"
    output.mkdir(parents=True, exist_ok=True)
    if args.reference in ("fp8", "all"):
        fp8_reference(output)
    if args.reference in ("tokenizer", "all"):
        tokenizer_reference(args.model_dir, output)
    if args.reference in ("manifest", "all"):
        manifest_reference(args.model_dir, output)


if __name__ == "__main__":
    main()
