# H100 build and acceptance

| 步骤 | 命令 | 资源（推算值） | 如何停止 |
|---|---|---|---|
| 0 | 在 Mac 上执行 `scripts/sync_h100.sh` | — | — |
| 1 | `export PATH=/workdir1/root_conda/envs/ignis-cu124/bin:$PATH; bash scripts/h100_preflight.sh` | 可忽略 | — |
| 2 | `cmake --preset linux-cpu-debug-nosan && cmake --build --preset linux-cpu-debug-nosan && ctest --preset linux-cpu-debug-nosan` | 48 路编译，内存峰值约 30 GB；测试几分钟 | Ctrl-C |
| 3 | golden 生成：`dtype`、`tokenizer`×N、`tiny`、`model`（Qwen2.5-0.5B 在 CPU 上以 fp64 运行，16 线程） | 内存约 8 GB，几分钟，**不占用 GPU** | Ctrl-C |
| 4 | `cmake --preset linux-cpu-release && cmake --build --preset linux-cpu-release && ctest --preset m0-acceptance` | Qwen2.5 的 golden 测试是单线程朴素 CPU 实现，每个测试用例约 1–3 分钟，ctest 会并行；每个进程约 3 GB（权重 mmap 共享页缓存） | Ctrl-C |
| 5 | `cmake --preset cuda-sm90 && cmake --build --preset cuda-sm90 && ctest --preset cuda-sm90 -L cuda` | **GPU 占用 <1 秒、约 10 MB** | 自动结束 |
| 6 | `objdump -T build/linux-cpu-release/bin/ignis_cli \| grep -o 'GLIBC[XX]*_[0-9.]*' \| sort -uV`，以及用 CLI 对 synthetic 和 Qwen2.5-0.5B 各生成 16 个 token | 可忽略 | — |

**M0 完成标准：**
- H100 Debug 构建 **0 警告**，断言和测试全部通过。Ubuntu CI 的 `linux-cpu-debug` 负责 ASan、UBSan 和 LSan 检查。
- `m0-acceptance` 全部通过，**不允许出现 SKIP**（Llama-3 分词器除外，需在报告中注明）。
- Qwen2.5 满足 `max_abs ≤ 1e-3`，top-1 100%，贪心生成的 8 个 token 完全一致；分词器 golden 100% 一致。
- `cuda_probe` 通过。
- release 版 CLI 满足 GLIBCXX ≤ 3.4.19、GLIBC ≤ 2.17。
- lint 通过；no-alloc 测试通过。

**建议的实现顺序（Coder 照此一次写完）：** 构建系统 → core → loader → backend（含 KV 缓存）→ tokenizer → synthetic → llama_family → runtime → CLI → 测试 → Python 工具 → 脚本。在 Mac 上只能跑 `check_forbidden_features.sh` 和 `python -m py_compile`，不运行 CMake。
