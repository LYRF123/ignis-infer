import os
import re
import subprocess
import sys
import tempfile


def generate(cli, args):
    result = subprocess.run(
        [cli, *args, "--max-new-tokens", "8", "--print-ids"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise AssertionError(f"CLI exited {result.returncode}:\n{result.stderr}")
    match = re.search(r"^output_ids=(\d+(?:,\d+)*)$", result.stderr, re.MULTILINE)
    if not match or not re.search(r"finish=(eos|length)\b", result.stderr):
        raise AssertionError(result.stderr)
    return match.group(1)


def main():
    cli = sys.argv[1]
    if len(sys.argv) == 3 and sys.argv[2] == "--real":
        directory = os.environ.get("IGNIS_QWEN4_DIR")
        if not directory:
            if os.environ.get("IGNIS_REQUIRE_QWEN4_M2") == "1":
                raise RuntimeError("IGNIS_QWEN4_DIR is required")
            sys.exit(77)
        generate(cli, ["--model", directory, "--prompt", "The capital of France is",
                       "--threads", os.environ.get("IGNIS_M2_THREADS", "12")])
        return
    with tempfile.TemporaryDirectory() as directory:
        common = ["--prompt", "hello world", "--max-seq-len", "256", "--max-num-tokens", "4"]
        serial = generate(cli, ["--synthetic", "qwen4", "--synthetic-dir", directory, "--threads", "1", *common])
        parallel = generate(cli, ["--model", directory, "--threads", "4", *common])
        if serial != parallel:
            raise AssertionError(f"thread-dependent output: {serial} versus {parallel}")


if __name__ == "__main__":
    main()
