# Contributing to Ignis Infer

## Repository layout

| Path | Content |
| --- | --- |
| `include/ignis/` | Public C++20 headers, organized by subsystem |
| `src/` | Implementations and private headers, organized like the public API |
| `tests/` | Unit, regression, golden, and smoke tests with small fixtures and shared helpers |
| `bench/` | Reproducible benchmarks and profiling harnesses |
| `apps/` | CLI and other executable entry points |
| `python/` | Python packages, reference tooling, and fixture generation |
| `modal/` | Modal runners and multi-GPU or cross-architecture jobs |
| `scripts/` | Build, validation, and maintenance entry points |
| `docs/` | Architecture, milestone specifications, and operational guides |

Keep the repository root limited to project metadata and build entry points. Put generated output in `build/` or `.cache/`, and keep model weights, profiling captures, and local artifacts out of Git. Put tests alongside their subsystem under `tests/`.

## Pull requests

Work on a `feat/`, `fix/`, `perf/`, `chore/`, or `docs/` branch. Keep each pull request focused on one change. Use Conventional Commits in the form `<type>(<scope>): <subject>`. Apply that format to the pull request title and the final squash commit.

Treat `main` as protected. Every pull request must clear all four merge gates.

1. Complete the PR template with accuracy and performance numbers against a named baseline. If a metric is inapplicable, explain why.
2. Build and test the PR head on H100 with zero warnings and passing applicable tests. Record the presets and results in the PR. The Ubuntu CPU sanitizer check must also pass.
3. Obtain approval from an Independent Code Reviewer on the final PR head.
4. Use Squash & Merge to land the PR on `main`.

Use the H100 build guide for commands, prerequisites, and acceptance thresholds. [H100 build and acceptance](docs/m0/BUILD_H100.md)
