"""Check that the CLI streams model-only IDs as empty text and feeds them back."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def run(cli, *args):
    result = subprocess.run([cli, *args], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"ignis_cli exited with status {result.returncode}\n{result.stderr}")
    return result


with tempfile.TemporaryDirectory(prefix="ignis-cli-padding-") as tmp:
    cli = sys.argv[1]
    model = Path(tmp)
    run(cli, "--synthetic", "qwen2", "--synthetic-dir", tmp, "--prompt-ids", "5",
        "--max-seq-len", "8", "--max-new-tokens", "0")

    tokenizer_file = model / "tokenizer.json"
    tokenizer = json.loads(tokenizer_file.read_text(encoding="utf-8"))
    bpe = tokenizer["model"]
    bpe["vocab"] = {token: idx for token, idx in bpe["vocab"].items() if idx < 256}
    bpe["merges"] = []
    tokenizer["added_tokens"] = []
    tokenizer_file.write_text(json.dumps(tokenizer), encoding="utf-8")

    config_file = model / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    padding_id = config["vocab_size"] - 1
    config["eos_token_id"] = padding_id - 1
    config_file.write_text(json.dumps(config), encoding="utf-8")

    # Qwen2 ties its weights. With zero layer weights, the final normalized
    # residual aligns with the embedding row for both prompt and feedback IDs.
    weights_file = model / "model.safetensors"
    weights = weights_file.read_bytes()
    header_length = struct.unpack_from("<Q", weights)[0]
    data_start = 8 + header_length
    header = json.loads(weights[8:data_start])
    data = bytearray(len(weights) - data_start)
    embed = header["model.embed_tokens.weight"]["data_offsets"][0]
    hidden = config["hidden_size"]
    struct.pack_into("<f", data, embed + 5 * hidden * 4, 1.0)
    struct.pack_into("<f", data, embed + padding_id * hidden * 4, 2.0)
    norm = header["model.norm.weight"]["data_offsets"][0]
    struct.pack_into(f"<{hidden}f", data, norm, *([1.0] * hidden))
    weights_file.write_bytes(weights[:data_start] + data)

    result = run(cli, "--model", tmp, "--prompt-ids", "5", "--max-seq-len", "8",
                 "--max-new-tokens", "2", "--print-ids")
    assert result.stdout == "", repr(result.stdout)
    assert f"output_ids={padding_id},{padding_id}\n" in result.stderr, result.stderr
