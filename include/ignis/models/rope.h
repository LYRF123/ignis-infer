#pragma once

#include "ignis/core/buffer.h"
#include "ignis/models/model_config.h"

namespace ignis {

// rope.h — mirrors HF fp32 recipe exactly.
std::vector<float> compute_inv_freq(const ModelConfig& cfg);
//  default: inv[i] = 1.0f / powf(float(theta), float(2*i) / float(D)),  i in [0, D/2)
//  llama3 (all float32, as HF _compute_llama3_parameters):
//    low_wl = orig/low_ff; high_wl = orig/high_ff; wl = 2π/inv;
//    inv_l = wl > low_wl ? inv/factor : inv;
//    smooth = (orig/wl - low_ff)/(high_ff - low_ff);
//    smoothed = (1-smooth)*inv_l/factor + smooth*inv_l;
//    medium = !(wl < high_wl) && !(wl > low_wl);  result = medium ? smoothed : inv_l
struct RopeTables { Buffer storage; TensorView cos, sin; };   // F32 [max_seq_len, D/2]
Result<RopeTables> build_rope_tables(const ModelConfig& cfg, int32_t max_seq_len, Allocator& alloc);
//  angle = float(pos) * inv[i] (fp32);  cos = std::cos(angle), sin = std::sin(angle) (float overloads)

Result<RopeTables> build_partial_rope_tables(double theta, int64_t rotary_dim,
                                            int32_t max_seq_len, Allocator& alloc);

}  // namespace ignis
