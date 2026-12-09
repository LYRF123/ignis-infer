#pragma once

#include <span>

#include "ignis/core/tensor_view.h"

namespace ignis {

class LlamaFamilyModel;
class Qwen4Model;
class CpuRefBackend;
struct AttentionMetadata;

namespace detail {
class CpuRefQwen4Ops;
// Sealed token minted in place by a model for one AttentionMetadata instance
// after batch-wide KV alias validation succeeds.
class PrevalidatedKvWrites {
 public:
  constexpr PrevalidatedKvWrites() noexcept = default;
  // Copying or moving never transfers validation to another AttentionMetadata instance.
  constexpr PrevalidatedKvWrites(const PrevalidatedKvWrites&) noexcept : owner_(nullptr) {}
  constexpr PrevalidatedKvWrites& operator=(const PrevalidatedKvWrites&) noexcept {
    owner_ = nullptr;
    return *this;
  }
  constexpr PrevalidatedKvWrites(PrevalidatedKvWrites&&) noexcept : owner_(nullptr) {}
  constexpr PrevalidatedKvWrites& operator=(PrevalidatedKvWrites&&) noexcept {
    owner_ = nullptr;
    return *this;
  }

 private:
  friend class ::ignis::LlamaFamilyModel;
  friend class ::ignis::Qwen4Model;
  friend class ::ignis::CpuRefBackend;
  friend class CpuRefQwen4Ops;
  constexpr void mark_verified(const AttentionMetadata& meta) noexcept { owner_ = &meta; }
  [[nodiscard]] constexpr bool is_verified_for(const AttentionMetadata& meta) const noexcept {
    return owner_ != nullptr && owner_ == &meta;
  }
  const AttentionMetadata* owner_ = nullptr;
};
}  // namespace detail

// attention_metadata.h — flattened varlen batch (prefill, decode, chunked prefill, mixed).
struct AttentionMetadata {
  int32_t num_seqs = 0;         // B
  int32_t num_tokens = 0;       // T = query_start_loc[B]
  int32_t max_query_len = 0;
  int32_t max_seq_len = 0;      // max(seq_lens)
  TensorView query_start_loc;   // I32 [B+1]; [0]=0; non-decreasing; [B]=T
  TensorView seq_lens;          // I32 [B]; KV length AFTER this step's writes (= ctx_b + q_len_b)
  TensorView block_tables;      // I32 [B, max_blocks_per_seq]; entries beyond ceil(seq_len/BS) ignored
  TensorView slot_mapping;      // I32 [T]; = block_tables[b][pos/BS]*BS + pos%BS; -1 ⇒ reuse initialized KV
  TensorView positions;         // I32 [T]; token j of seq b: pos = seq_lens[b] - q_len_b + j
  // Optional CPU slot state after this layer's writes. Zero means unreadable.
  // Raw-buffer callers omitting this span must initialize all attended KV themselves.
  std::span<const uint8_t> kv_slot_state = {};
  detail::PrevalidatedKvWrites prevalidated_kv_writes = {};
};

}  // namespace ignis
