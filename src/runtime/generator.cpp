#include "ignis/runtime/generator.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace ignis {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

}  // namespace

Result<Generator> Generator::create(CausalLM& model, Backend& backend, int32_t block_size,
                                    Allocator& alloc) {
  IGNIS_RETURN_IF_ERROR(model.config().validate());
  const auto& limits = model.limits();
  const auto& cfg = model.config();
  if (block_size <= 0 || model.kv_block_multiple() <= 0 ||
      block_size % model.kv_block_multiple() || limits.max_seq_len <= 0 || limits.max_num_seqs <= 0 ||
      limits.max_num_tokens <= 0 || limits.max_seq_len > cfg.max_position_embeddings) {
    return invalid_argument("invalid generation limits");
  }
  if (backend.device() != Device::cpu() || alloc.device() != backend.device()) {
    return unimplemented("generation requires CPU buffers");
  }
  const auto blocks = static_cast<int32_t>((int64_t{limits.max_seq_len} + block_size - 1) / block_size);
  Generator generator;
  generator.model_ = &model;
  generator.backend_ = &backend;
  generator.block_size_ = block_size;
  IGNIS_ASSIGN_OR_RETURN(generator.kv_, PagedKvCache::create(alloc,
      model.kv_cache_config(blocks, block_size)));
  IGNIS_ASSIGN_OR_RETURN(generator.state_, model.create_state_store(1, alloc));
  IGNIS_ASSIGN_OR_RETURN(generator.arena_, Arena::create(alloc, model.arena_bytes()));
  IGNIS_ASSIGN_OR_RETURN(generator.logits_, Buffer::allocate(alloc, cfg.vocab_size * sizeof(float)));
  const auto sample_bytes = backend.sample_workspace_bytes(1, cfg.vocab_size);
  if (sample_bytes > INT64_MAX) return resource_exhausted("sampling workspace too large");
  IGNIS_ASSIGN_OR_RETURN(generator.sample_workspace_, Buffer::allocate(alloc, sample_bytes));
  generator.blocks_.reserve(blocks);
  generator.positions_.resize(std::min(limits.max_seq_len, limits.max_num_tokens));
  generator.slots_.resize(generator.positions_.size());
  return generator;
}

Result<GenerationResult> Generator::generate(std::span<const int32_t> prompt,
                                             const GenerationOptions& options,
                                             const std::function<void(int32_t)>& on_token) {
  if (!model_ || !backend_ || !logits_.size()) {
    return failed_precondition("generator is not initialized");
  }
  if (generating_) return failed_precondition("generator is already running");
  const auto& limits = model_->limits();
  const auto& cfg = model_->config();
  if (prompt.empty() || options.max_new_tokens < 0 || !std::isfinite(options.sampling.temperature) ||
      options.sampling.temperature < 0 || options.sampling.top_k < 0 ||
      !(options.sampling.top_p > 0 && options.sampling.top_p <= 1)) {
    return invalid_argument("invalid prompt or generation options");
  }
  if (prompt.size() > static_cast<size_t>(limits.max_seq_len)) {
    return out_of_range("prompt exceeds max_seq_len");
  }
  for (int32_t id : prompt) {
    if (id < 0 || id >= cfg.vocab_size) return out_of_range("prompt id outside model vocabulary");
  }
  for (int32_t id : options.extra_stop_ids) {
    if (id < 0 || id >= cfg.vocab_size) return out_of_range("stop id outside model vocabulary");
  }

  GenerationResult result;
  result.prompt_tokens = static_cast<int32_t>(prompt.size());
  if (!options.max_new_tokens) {
    result.finish_reason = "length";
    return result;
  }
  const auto available = limits.max_seq_len - result.prompt_tokens;
  if (!available) {
    result.finish_reason = "max_seq_len";
    return result;
  }
  result.output_ids.reserve(std::min(options.max_new_tokens, available));

  int32_t state_slot = -1;
  if (state_) {
    IGNIS_ASSIGN_OR_RETURN(state_slot, state_->acquire());
  }
  struct Cleanup {
    bool& running;
    PagedKvCache& cache;
    std::vector<int32_t>& blocks;
    SequenceStateStore* state;
    int32_t state_slot;
    ~Cleanup() {
      if (state) IGNIS_CHECK(state->release(state_slot).ok());
      for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
        IGNIS_CHECK(cache.free_block(*it).ok());
      }
      blocks.clear();
      running = false;
    }
  } cleanup{generating_, kv_, blocks_, state_.get(), state_slot};
  generating_ = true;

  IGNIS_ASSIGN_OR_RETURN(auto logits, logits_.view(DType::kF32, {1, cfg.vocab_size}));
  IGNIS_ASSIGN_OR_RETURN(auto ws, sample_workspace_.view(
      DType::kU8, {static_cast<int64_t>(sample_workspace_.size())}));
  int32_t context = 0;
  const auto forward = [&](std::span<const int32_t> ids, bool need_logits) -> Status {
    const auto count = static_cast<int32_t>(ids.size());
    int32_t length = context + count;
    const auto needed = static_cast<size_t>((int64_t{length} + block_size_ - 1) / block_size_);
    while (blocks_.size() < needed) {
      IGNIS_ASSIGN_OR_RETURN(auto page, kv_.allocate_block());
      blocks_.push_back(page);
    }
    for (int32_t i = 0; i < count; ++i) {
      const int32_t pos = context + i;
      positions_[i] = pos;
      slots_[i] = static_cast<int32_t>(int64_t{blocks_[pos / block_size_]} * block_size_ + pos % block_size_);
    }
    int32_t starts[] = {0, count};
    int32_t last = count - 1;
    IGNIS_ASSIGN_OR_RETURN(auto tokens, TensorView::make(const_cast<int32_t*>(ids.data()), DType::kI32, {count}));
    IGNIS_ASSIGN_OR_RETURN(auto q_start, TensorView::make(starts, DType::kI32, {2}));
    IGNIS_ASSIGN_OR_RETURN(auto lens, TensorView::make(&length, DType::kI32, {1}));
    IGNIS_ASSIGN_OR_RETURN(auto blocks, TensorView::make(blocks_.data(), DType::kI32,
                                                        {1, static_cast<int64_t>(needed)}));
    IGNIS_ASSIGN_OR_RETURN(auto slots, TensorView::make(slots_.data(), DType::kI32, {count}));
    IGNIS_ASSIGN_OR_RETURN(auto positions, TensorView::make(positions_.data(), DType::kI32, {count}));
    IGNIS_ASSIGN_OR_RETURN(auto indices, TensorView::make(&last, DType::kI32, {1}));
    TensorView state_slots;
    if (state_) {
      IGNIS_ASSIGN_OR_RETURN(state_slots, TensorView::make(&state_slot, DType::kI32, {1}));
    }
    const ForwardBatch batch{tokens, {1, count, count, length, q_start, lens, blocks, slots, positions},
                             indices, state_.get(), state_slots};
    const auto status = need_logits ? model_->forward(batch, kv_, arena_, logits)
                                    : model_->prefill_kv(batch, kv_, arena_, logits);
    IGNIS_RETURN_IF_ERROR(status);
    context = length;
    return {};
  };

  auto start = Clock::now();
  for (size_t i = 0; i < prompt.size();) {
    const auto chunk = std::min(prompt.size() - i, static_cast<size_t>(limits.max_num_tokens));
    IGNIS_RETURN_IF_ERROR(forward(prompt.subspan(i, chunk), i + chunk == prompt.size()));
    i += chunk;
  }
  result.prefill_ms = elapsed_ms(start);

  start = Clock::now();
  const auto stop = [&](int32_t id) {
    const auto found = [id](const std::vector<int32_t>& ids) {
      return std::find(ids.begin(), ids.end(), id) != ids.end();
    };
    return found(options.extra_stop_ids) || (options.stop_on_eos && found(cfg.eos_token_ids));
  };
  const auto count = std::min(options.max_new_tokens, available);
  int32_t token = 0;
  IGNIS_ASSIGN_OR_RETURN(auto out_id, TensorView::make(&token, DType::kI32, {1}));
  for (int32_t step = 0; step < count; ++step) {
    const auto rng_step = static_cast<uint64_t>(step);
    IGNIS_RETURN_IF_ERROR(backend_->sample(logits, {&options.sampling, 1}, {&rng_step, 1}, ws, out_id));
    result.output_ids.push_back(token);
    if (on_token) on_token(token);
    if (stop(token)) {
      result.finish_reason = "eos";
      break;
    }
    if (step + 1 < count) IGNIS_RETURN_IF_ERROR(forward({&token, 1}, true));
  }
  if (result.finish_reason.empty()) {
    result.finish_reason = count == options.max_new_tokens ? "length" : "max_seq_len";
  }
  result.decode_ms = elapsed_ms(start);
  return result;
}

}  // namespace ignis
