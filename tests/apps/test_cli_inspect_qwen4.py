import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def inspect(cli, *options):
    result = subprocess.run([cli, "inspect", *options], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def main():
    cli = sys.argv[1]
    with TemporaryDirectory() as directory:
        generated = inspect(cli, "--synthetic", "qwen4", "--synthetic-dir", directory)
        assert len(list(Path(directory).glob("*.safetensors"))) == 3
        assert generated == inspect(cli, "--model", directory)
        assert generated["model_type"] == "qwen4_moe"
        assert generated["linear_layers"] == 3
        assert generated["indexed_layers"] == 1
        assert generated["skipped_vision"] == generated["skipped_mtp"] == 2
        assert generated["bound"] == 299
        assert generated["weight_block_size"] == [16, 16]
        assert generated["ple_tables"][0]["rows_per_shard"] == 1024
        assert generated["bytes"]["ple_table"] == 65536
        assert sum(generated["bytes"].values()) == generated["total_bytes"]


if __name__ == "__main__":
    main()
