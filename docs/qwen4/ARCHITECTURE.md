# Qwen4-35B-A3B-FP8

M1 parses and validates the text checkpoint and loads its compatibility tokenizer. It binds
weights as views backed by safetensors mappings. The forward equations below specify the
layout of those views for M2.

## Sources

- Checkpoint revision **4d35041fcd017a5608bd83bb65388757919d029c**. Configuration values come
  from [config.json][config], names from the [safetensors index][index], and shapes and dtypes
  from the 33 shard headers. Safetensors headers are JSON records embedded in binary files.
- Transformers **cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9**. The cited line numbers refer to
  [modeling_qwen4_moe.py][modeling], [configuration_qwen4_moe.py][configuration],
  [finegrained_fp8.py][fp8], and [conversion_mapping.py][conversion].
- SGLang **436aaf0**. [qwen4_exp.py L2721–2776][sglang-load] extracts numeric shard indices and
  places them by their row offsets. [qwen4_exp.py L786][sglang-scale] applies the embedding scale.
  Transformers [conversion_mapping.py L2584][hf-concat] concatenates shards along the row dimension.

## Configuration

| Component | Checkpoint values | Source |
| --- | --- | --- |
| Text stack | Hidden 2048, 40 layers, three linear-attention layers followed by one indexed-attention layer per group, interval 4 | [config L14–20, L27–68, L95][config], [configuration L191–201][cfg-layer] |
| Attention | 16 query heads, 2 KV heads, head dim 256, bias disabled | [config L9–17, L92–96][config] |
| Rotary | Partial factor 0.25, 64 rotary dimensions, theta 10,000,000, sections [11, 11, 10], interleaved | [config L100–117][config], [modeling L1399–1488][qsa] |
| DeltaNet | 16 key and 32 value heads, head dimensions 128, convolution width 4, FP32 state, sigmoid output gate | [config L69–75, L97][config], [modeling L461–648][delta] |
| MoE | 256 routed experts, top-8, routed and shared intermediate sizes 512 | [config L78, L93–94, L119][config], [modeling L707–747][moe] |
| Hyper-connections | 4 streams, rank 256, residual width 8192 | [config L15–16][config], [modeling L1491–1519][hc] |
| PLE | One-based layer ID 2, embedding 2048, convolution width 4, maximum n-gram order 3, 8 heads per order, prime base 10,000,000, padding multiple 512, 128 shards | [config L18, L74, L90–91, L101–105, L120][config], [modeling L796–991][ple] |
| Indexer | 4 query heads, 1 KV head, head dim 128, budget 2048, compression 4 | [config L21–25][config], [modeling L1292–1359][indexer] |
| Other | Vocab 248320, RMS epsilon 1e-6, EOS 248044, max positions 1048576, untied embeddings, one MTP layer | [config L13, L76, L88, L106, L121–123][config] |
| FP8 | Method fp8, dynamic activations, blocks [128, 128], weight and activation per-tensor flags false. 809 exclusions and one explicit conversion target, PLE n-gram embedding | [config L146–968][config], [finegrained_fp8 L286–302, L449–470][fp8] |

The absent seed and top-k normalization flag use 1234 and true, respectively.
When the output gate is absent it inherits `hidden_act`. PLE layer IDs are sorted and
deduplicated. [Configuration L156, L164–165, L184, L210–212][configuration]

## Checkpoint manifest

All names below use the prefix `model.language_model.` unless written as `lm_head.weight`.
Per-layer names add `layers.{i}.` using zero-based indices. Projection, norm, and convolution
module names end in `.weight` in the index except for the explicitly named buffers.

| Location | Shape and dtype | Reference |
| --- | --- | --- |
| `embed_tokens.weight`, `lm_head.weight` | BF16 [248320, 2048] each | [Index][index], [modeling L1576–1680][flow] |
| `hyper_connection_mixer` | `hc_norm` [8192], `input_mix_weight_down` [256, 8192], `input_mix_weight_up` [8192, 256], all BF16 | [Index][index], [modeling L1491–1519][hc] |
| `attn_hyper_connection`, `mlp_hyper_connection` | Same three tensors as the mixer plus `block_inject_weight` [4, 8192], BF16 | [Index][index], [modeling L1491–1519][hc] |
| `linear_attn` in 30 layers | `in_proj_qkv` [8192, 2048], `in_proj_z` [4096, 2048], `in_proj_b` and `in_proj_a` [32, 2048], `conv1d` [8192, 1, 4], `A_log` and `dt_bias` [32], `norm` [128], `out_proj` [2048, 4096], all BF16 | [Index][index], [modeling L461–648][delta] |
| `self_attn` in layers 3, 7, …, 39 | `q_proj` [8192, 2048] laid out as 16 pairs of 256-wide query and gate slices, `k_proj` and `v_proj` [512, 2048], `o_proj` [2048, 4096], `q_norm` and `k_norm` [256], all BF16 | [Index][index], [modeling L1399–1488][qsa] |
| `self_attn.indexer` | `index_qk_proj` [640, 2048], `q_layernorm` and `k_layernorm` [128], all BF16 | [Index][index], [modeling L1292–1359][indexer] |
| `mlp.gate.weight` | BF16 [256, 2048] | [Index][index], [modeling L707–747][moe] |
| `mlp.experts.{0..255}` | `gate_proj.weight` and `up_proj.weight` F8_E4M3 [512, 2048], respective F32 `weight_scale_inv` [4, 16]. `down_proj.weight` F8_E4M3 [2048, 512] with F32 scale grid [16, 4]. Transformers fuses gate then up on load | [Index][index], [modeling L668–704][experts] |
| `mlp.shared_expert`, `mlp.shared_expert_gate.weight` | Shared gate/up [512, 2048], shared down [2048, 512], shared expert gate [1, 2048], all BF16 | [Index][index], [modeling L707–747][moe] |
| `layers.1.ple.ple_embedding` | `ngram_embedding.shard_{0..127}.weight` F8_E4M3 [1250028, 128] each, `ngram_embedding.weight_scale` BF16 [1] = 0.005126953125, `layer_multipliers` I64 [3], `ngram_heads_vocab_sizes` and `ngram_heads_offsets` I64 [16] | [Index and shard headers][index], [modeling L751–897][ple-constants] |
| `layers.1.ple` | `key_proj` [8192, 2048], `value_proj` [2048, 2048], `norm_key`, `norm_query`, `norm_conv` [8192], `conv1d` [8192, 1, 4], all BF16 | [Index][index], [modeling L796–991][ple] |

The text manifest has 62,463 tensors. The pinned text shards require zero alignment copies. The loader skips 333 `model.visual.*` tensors and
1,565 `mtp.*` tensors, including MTP's 256 routed experts. Transformers ignores unexpected
keys beginning with `mtp.`. [Checkpoint index][index], [modeling L1001][mtp]

| Text byte category | Bytes |
| --- | ---: |
| Routed experts FP8 | 32,212,254,720 |
| Routed expert scales | 7,864,320 |
| DeltaNet | 2,023,107,840 |
| Attention | 545,269,760 |
| Indexer | 26,219,520 |
| Shared experts and shared expert gates | 251,822,080 |
| Routers | 41,943,040 |
| Hyper-connections | 686,047,232 |
| Token embeddings | 1,017,118,720 |
| LM head | 1,017,118,720 |
| PLE table | 20,480,458,752 |
| PLE other | 42,058,010 |
| **Total** | **58,351,282,714** |

## Text forward equations

**Normalization and residual streams.** Grouped RMSNorm1p calculates
`x · rsqrt(mean_group(x²) + ε) · (1 + w)`. Initialize the four streams with copies of the
token embedding. For each hyper-connection, normalize each H-wide stream to obtain Xn,
calculate `a = silu(W_down Xn / 4)` and `m = sigmoid(W_up a)`, and average the four
streamwise products `m_s · Xn_s` for the sublayer input. Calculate
`inj = 2 sigmoid(W_inj Xn / 4)` and add `inj_s · f(x_in)` to the original stream X_s.
Apply PLE before the attention hyper-connection on its configured layer and then apply the
MoE hyper-connection after attention. The final mixer has no injection projection and
feeds the LM head directly. [Modeling L76–101][norm], [L1491–1519][hc], [L1576–1680][flow]

**Gated DeltaNet.** Apply width-four causal depthwise convolution and SiLU to the fused qkv
projection, producing slices of 2048, 2048, and 4096. Store the last three preactivation
samples per convolution channel. HF keeps four samples and the oldest does not
contribute to the next convolution (D8). Each pair of value heads shares one q/k head. Normalize
q and k with `rsqrt(sum(x²) + 1e-6)`, and multiply q by `1 / sqrt(128)`.
Set `β = sigmoid(W_b x)` and `g = -exp(A_log) · softplus(W_a x + dt_bias)`.
For each value head, start with an FP32 128 × 128 zero state S and update
`S ← exp(g) S`, `δ ← β(v − Sᵀ k)`, `S ← S + k δᵀ`, `o ← Sᵀ q`.
Apply RMSNorm with ordinary weight w to o and multiply by `sigmoid(W_z x)`
before the output projection. [Modeling L111–120][gate-norm], [L385–458][delta-state], [L461–648][delta]

**Indexed attention.** Split each 512-wide query projection slice into a 256-wide query
and sigmoid gate. Apply RMSNorm1p and RoPE to queries and keys. For plain text, the
three mRoPE position IDs coincide. Rotate the first 64 dimensions by pairing i with
i+32 at inverse frequencies `theta^(-2i/64)`. Compute the inverse frequencies, angles,
sine and cosine in FP32 using rotary width 64. Scale attention by 1/16, share each KV head
among eight query heads, and multiply attention output by its gate before W_o.
The indexer projects four 128-wide queries and one 128-wide key per token.
Normalize and rotate queries at position p. Average four pre-normalization keys in
group j, normalize the average, and rotate it at position 4j. Score completed groups
with `sum_h relu(q[p,h] · K[j]) / sqrt(128)`. At p select up to 512 of the
`floor((p+1)/4)` completed groups and include any uncovered tail tokens. Ignis resolves
equal scores by smaller group number. At sequence lengths up to 2051 every group is
selected and the result is dense causal attention. For p ≥ 2051, a query with
p ≡ 3 (mod 4) has an empty tail. Its own group can compete for selection, and the
current token is absent from attention if the group falls outside the budget (T4).
ReLU produces ties, including exact zero scores. Both Ignis and the M2 HF golden
use descending score and ascending group number for tie-breaking (T5).
The cache retains all KV vectors and a compressed key per completed group. [Modeling L1104–1244][qsa-compress],
[L1292–1359][indexer], [L1399–1488][qsa]

**MoE.** HF computes router logits in the model dtype, performs softmax in FP32,
selects the top eight experts, divides their weights by the selected sum, and casts them
to the model dtype. Ignis stores logits in F32, uses double for softmax and normalization,
and breaks ties by smaller expert ID. Combine routed outputs in ascending expert ID. A routed expert outputs `down(silu(gate(x)) · up(x))`.
Sum the weighted routed outputs and add the shared output multiplied by
`sigmoid(shared_expert_gate(x))`. A routed weight is
`fp8(q[n,k]) · scale_inv[n / 128, k / 128]` with integer division. The deployment
path dynamically quantizes activations in 128-wide groups. The CPU reference can
use the exact dequantized weight. [Modeling L707–747][moe], [finegrained_fp8 L286–302][fp8-moe]

**PLE.** For the current token and up to two predecessors, pad at the left edge with
the text config EOS (248044). Use the previous raw ID for the first predecessor.
Use EOS for the second predecessor if the previous raw ID was EOS. Otherwise use
the second raw ID. The current token retains its predecessors even when it is EOS.
The cache stores exactly two raw IDs initialized to EOS (D2).
XOR the products `token_i · multiplier_i` for each order (2 or 3),
compute the remainder modulo each head's prime, and add its prefix-sum offset.
Concatenate the 16 gathered BF16-rounded rows `bf16(fp8(row) · weight_scale)`.
Project the 2048-vector into key and value. Normalize keys and residual queries
per stream, compute their inner product divided by sqrt(2048), and apply
`sign(γ) · sqrt(max(abs(γ), 1e-6))` followed by sigmoid to gate the value for each
stream. Add a SiLU depthwise convolution of normalized gated values, with width 4,
dilation 3, and a state containing nine prior steps across 8192 channels. The
ring stores the output of `norm_conv`. Apply SiLU after the convolution and add
the original gated value (T3). At exactly zero similarity the sigmoid gate is 0.5.
[Modeling L796–991][ple], [finegrained_fp8 L449–470][fp8-embedding]

PLE multipliers are odd SplitMix64 values bounded so token products fit in I64.
Ignis checks the positive multiplier bound and primes when loading and uses
unsigned 64-bit multiplication, XOR, and remainder (T2). The base seed is `seed + 10007 · ple_index`. The input advances by gamma
for each component, and SplitMix64 itself adds gamma again. For this checkpoint the
three multipliers are [23703573157769, 20109073645365, 8052911324071].
The 16 head primes in numeric order are 10000019, 10000079, 10000103, 10000121,
10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
10000261, 10000271, 10000303, and 10000339. Their offsets are exclusive prefix sums.
Their sum 160003086 pads to 160003584, split evenly into 128 shards of 1250028 rows.
[Modeling L751–834][ple-constants], [checkpoint shard headers][index]

### Normalization and precision

The indexer's `q_layernorm` and `k_layernorm` names refer to RMSNorm1p. DeltaNet's
output uses plain-weight gated RMSNorm (T1).

| Operation | Stock HF precision | M2 reference |
| --- | --- | --- |
| RMSNorm1p and gated RMSNorm | FP32 islands in both BF16 and FP64 models | HF exact64 uses FP64. Ignis accumulates statistics in double and stores F32 results. |
| Delta recurrence and `A_log` expression | FP32 islands in both model dtypes | HF exact64 uses FP64. Ignis stores F32 recurrence state and uses double for the update. |
| Router and eager attention softmax | FP32, with output cast to model dtype | HF exact64 and Ignis use double. |
| Indexer mean and dot products | FP32, including with FP64 input | HF exact64 uses FP64. Ignis stores group means and per-head dots in F32 and ranks F32 scores. |
| RoPE | FP32 angles and trigonometry | FP32 in both references. |
| PLE lookup | BF16-rounded FP8 times scale in BF16 deployment | The golden loader and Ignis round the row to BF16. |
| Routed expert dequantization | Deployment kernels dynamically quantize activations | HF exact64 and Ignis multiply FP8 values by their F32 scales in double. |
| LM head | Model dtype, which is BF16 in deployment | HF exact64 produces FP64. Ignis accumulates in double and emits F32. |

### Hybrid state

Qwen4 keeps fixed-size state per sequence and a paged attention cache. A sequence
slot maintains 30 F32 DeltaNet matrices, 30 width-three DeltaNet convolution rings,
the two raw PLE IDs and its nine-step convolution ring, and one four-token indexer
tail per QSA layer. The fixed footprint is 66,179,080 bytes per sequence for the
real checkpoint. The cache stores all token K/V pairs for the ten QSA layers
and appends group-compressed keys, bringing the total to 42,240 bytes per token.
A compressed key becomes readable when the final token in its group has valid KV.

See [the M2 implementation specification](../m2-qwen4-spec.md) for rounding
points, state transaction rules, and H100 golden acceptance.

The pinned Transformers revision requires Python 3.11 or newer. The M2 setup
script creates a separate venv with PyTorch 2.6.0+cu124. Set
`IGNIS_M2_BASE_PY` if the Python 3.11 interpreter is outside the default
H100 paths. The existing M1 py310 environment is independent. The setup installs
the pinned Transformers package separately because its base dependencies now
include `kernels`, which the exact64 run excludes.
[Transformers package metadata](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/setup.py)

## Tokenizer

Use `tokenizer-compat/tokenizer.json` when there is no root tokenizer JSON. The compatibility
tokenizer has a null normalizer, ByteLevel without prefix-space insertion, and BPE with
`ignore_merges=true`. It has 248044 base tokens, 247587 merges, and 33 added tokens
(248044–248076). The tiktoken path reserves 276 slots above the base vocabulary.
[Compatibility tokenizer][compat], [tokenization_qwen4.py L29–79][tok-source]

```text
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Generation EOS IDs are [248046, 248044]. PLE uses the text config's 248044.
[Generation config][generation], [config.json L13][config], [modeling L796–991][ple]

[config]: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/config.json
[index]: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/model.safetensors.index.json
[compat]: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/tokenizer-compat/tokenizer.json
[generation]: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/generation_config.json
[tok-source]: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/tokenization_qwen4.py#L29
[modeling]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
[configuration]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py
[fp8]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/integrations/finegrained_fp8.py
[conversion]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/conversion_mapping.py
[hf-concat]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/conversion_mapping.py#L2584
[sglang-load]: https://github.com/sgl-project/sglang/blob/436aaf0/python/sglang/srt/models/qwen4_exp.py#L2721-L2776
[sglang-scale]: https://github.com/sgl-project/sglang/blob/436aaf0/python/sglang/srt/models/qwen4_exp.py#L786
[cfg-layer]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py#L191-L201
[norm]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L76-L101
[gate-norm]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L111-L120
[hc]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1491-L1519
[flow]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1576-L1680
[delta-state]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L385-L458
[delta]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L461-L648
[qsa-compress]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1104-L1244
[indexer]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1292-L1359
[qsa]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1399-L1488
[experts]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L668-L704
[moe]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L707-L747
[ple-constants]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L751-L834
[ple]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L796-L991
[mtp]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1001
[fp8-moe]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/integrations/finegrained_fp8.py#L286-L302
[fp8-embedding]: https://github.com/huggingface/transformers/blob/cff9901bbfb5/src/transformers/integrations/finegrained_fp8.py#L449-L470
