#pragma once

#include <functional>
#include "ignis/backend/backend.h"
#include "ignis/models/causal_lm.h"

namespace ignis {

struct GenerationOptions { int32_t max_new_tokens = 32; SamplingParams sampling;
                           bool stop_on_eos = true; std::vector<int32_t> extra_stop_ids; };
struct GenerationResult { std::vector<int32_t> output_ids; std::string finish_reason;  // "eos"|"length"|"max_seq_len"
                          int32_t prompt_tokens = 0; double prefill_ms = 0, decode_ms = 0; };
class Generator {                       // single-sequence offline generation
 public:
  static Result<Generator> create(CausalLM& model, Backend& backend, int32_t block_size = 16,
                                  Allocator& alloc = CpuAllocator::global());
  // KV: ceil(limits.max_seq_len/block_size) blocks; Arena(model.arena_bytes()); logits [1,V]; sample ws.
  Result<GenerationResult> generate(std::span<const int32_t> prompt_ids, const GenerationOptions& opts,
                                    const std::function<void(int32_t)>& on_token = {});
  // Prefill in chunks of limits.max_num_tokens (logits only for the last prompt token);
  // decode T=1; sampling step = number of tokens generated so far; blocks freed at end.
 private:
  CausalLM* model_ = nullptr;
  Backend* backend_ = nullptr;
  int32_t block_size_ = 0;
  PagedKvCache kv_;
  std::unique_ptr<SequenceStateStore> state_;
  Arena arena_;
  Buffer logits_;
  Buffer sample_workspace_;
  std::vector<int32_t> blocks_, positions_, slots_;
  bool generating_ = false;
};

}  // namespace ignis
