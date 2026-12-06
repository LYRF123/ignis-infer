# ignis-infer

From-scratch **C++20 + CUDA (Hopper SM90)** LLM inference engine and high-performance kernel library.

- **Engine**: Native Hugging Face `safetensors` loader (Qwen2.5 / Qwen3 / Llama-3), byte-level BPE tokenizer, PagedAttention block allocator & block-level prefix cache, continuous batching + chunked prefill scheduler, CUDA Graph decode capture, single-process multi-GPU Tensor Parallelism (NCCL + NVLink P2P AllReduce), speculative decoding.
- **Kernels**: CPU reference (`cpu_ref`), portable SM80+ CUDA (`mma.sync` / `cp.async`), and Hopper SM90a (`CuTe` TMA + WGMMA + Warp-Specialized Persistent BF16/FP8 GEMM, FlashAttention / FlashDecoding).
- **License**: Apache-2.0

## Build & test (M0)

Follow the [H100 build and acceptance instructions](docs/m0/BUILD_H100.md).
