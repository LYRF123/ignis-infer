# Ignis Infer agent instructions

## Ownership and execution

| Role | Assignment |
| --- | --- |
| Chief Architect | Claude Opus 5.5 on the VM. Owns architecture, interfaces, and milestone acceptance. |
| Coder | GPT-6.2-Sol in the local Mac code-only checkout. Implements the agreed scope and runs static checks. |
| Independent Reviewer | GPT-6.2-Sol in a separate task. Reviews the final diff and build evidence independently of the Coder. |
| Primary build, test, and profiling host | `ssh -p 16534 h100`, checkout `/workdir/ignis-infer`, conda environment `ignis-cu124`, and devtoolset-11 GCC/G++ 11.2.1. |
| Multi-GPU and cross-architecture matrix | Modal under `mmachangchun`. Keep job definitions under `modal/`. |

Run builds, tests, and profiling on H100. On the Mac, use the code-only checkout for editing and static checks. Use `linux-cpu-debug-nosan` for H100 Debug, `linux-cpu-release` for CPU acceptance, and `cuda-sm90` for the CUDA build. Use the Ubuntu CI `linux-cpu-debug` preset for ASan, UBSan, and leak detection. Record the tested revision, host, preset, and commands.

## Invariants

- Use zero dynamic allocations on the `forward()` success path. Allocate cache and bookkeeping state ahead of time. Use caller-owned buffers and `Arena` for scratch, and restore the arena entry mark on every return.
- Keep CUDA runtime and driver headers out of `core/`, `runtime/kv/`, and `runtime/scheduler/`. Put device-specific implementation under the backend. Use `ignis/core/nvtx.h` for optional profiling ranges.
- Preserve `-ffp-contract=off` for the CPU reference. Keep fast-math disabled and preserve reference accumulation order.
- Use `Status` and `Result` to report failures in `include/` and `src/`. Code in those directories must not raise exceptions. Translate third-party exceptions to a status at their boundary.
- Keep C++20 code compatible with GCC 11.2.1 and Linux binaries compatible with glibc 2.17 and GLIBCXX 3.4.19 on H100. Avoid unsupported standard-library and glibc APIs. Keep `-static-libstdc++` and `-static-libgcc` out of the build.
- Follow the placement rules and four merge gates in [CONTRIBUTING.md](CONTRIBUTING.md). Preserve unrelated workspace changes and report verification gaps explicitly.
