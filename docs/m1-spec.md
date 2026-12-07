# M1 Qwen4 checkpoint ingestion

[M1 implementation specification](m1-qwen4-spec.md) defines the supported checkpoint layout,
validation rules, fixture and acceptance criteria. [Qwen4 architecture](qwen4/ARCHITECTURE.md) lists
the pinned upstream references and their tensor and compute contracts.

```bash
ignis_cli inspect --synthetic qwen4
ignis_cli inspect --model /path/to/Qwen4-35B-A3B-FP8
IGNIS_QWEN4_DIR=/path/to/Qwen4-35B-A3B-FP8 bash scripts/run_m1_acceptance.sh
```

The H100 acceptance script runs both CPU presets and records the tested revision, host, tests,
GLIBC and GLIBCXX symbol versions, and real checkpoint inspection JSON. Use an existing local
checkpoint and the PyTorch 2.6.0+cu124 environment with [Qwen4 reference dependencies](../python/requirements-qwen4.txt).
The inspection JSON is saved as `build/linux-cpu-release/m1-inspect.json` for the PR.
