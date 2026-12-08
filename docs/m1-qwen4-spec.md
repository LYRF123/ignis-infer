# Qwen4-35B-A3B-FP8 路线图（M1–M6）与 M1（PR #2）实现规格

我只读取了上游 HF 仓库、`transformers` / SGLang 源码和 `ignis-infer` 的 `main` 分支，本地和远程都没有写文件。我认为 M1 应该拆开：先做“读入上游文件”（M1），再做“CPU 参考前向”（M2）。理由见 §2。

**核对方法**：
- config.json、model.safetensors.index.json 原文直接读取。
- 33 个分片的 safetensors 头部用 HTTP Range 请求逐个读出，得到全部张量的形状和 dtype。
- PLE 的几个 I64/BF16 小张量读出了实际数值，并用 Python 按 HF 算法重新算了一遍，结果完全一致。
- 参考实现固定在两个提交：`transformers@cff9901`（`models/qwen4_moe/modeling_qwen4_moe.py`，2026-12-04）和 `sglang@436aaf0`（`srt/models/qwen4_exp*.py`）。
- vLLM 的 `model_executor/models` 目录在 2026-12-06 查时还没有 qwen4 文件。

## 0. 与任务里预设不一致的地方

这几条会影响整体设计，请先过目：

| # | 任务里的预设 | 实际情况 | 依据 |
|---|---|---|---|
| 1 | 仓库根目录有 `tokenizer.json` | **根目录返回 404**。官方分词器是 `tiktoken.model` 加 `tokenization_qwen4.py`。HF 格式的分词器在 `tokenizer-compat/tokenizer.json` | 实际请求；README-tokenizer.md |
| 2 | 整个模型都是 FP8 | 只有两类权重是 FP8：**① 路由专家**（F8_E4M3，每 128×128 块一个 F32 `weight_scale_inv`）；**② PLE 的 n-gram 表**（F8_E4M3，整表一个 BF16 `weight_scale`）。注意力、DeltaNet、共享专家、router、超连接、embed、lm_head **全是 BF16** | 分片头部；`quantization_config.modules_to_not_convert` 共 809 条，`modules_to_convert=["ple.ple_embedding.ngram_embedding"]` |
| 3 | 专家可能是融合 3D 张量 | checkpoint 里**每个专家单独存 2D 张量**：`experts.{e}.{gate,up,down}_proj.weight`。HF 加载时才融合成 `gate_up_proj[E,2I,H]`，顺序是 gate 在前、up 在后 | 索引文件；modeling L668–704 |
| 4 | 任务没提到 | 模型有 **Hyper-Connections**：`hc_count=4`，残差流宽 4×2048=8192；每层有两个 GatedResidual；模型末尾用 `hyper_connection_mixer` 收尾，**没有 final norm** | 头部；modeling L1491–1519、L1576–1680 |
| 5 | 每层都有 PLE | **只在 0 起算的第 1 层**。config 里的 `ple_layer_ids=[2]` 是 1 起算的。PLE 表为 160,003,584 行 × 128 维 FP8，**19.07 GiB**，分成 128 个 shard | 张量名 `layers.1.ple.*`；L1529 `ple_layer_ids.index(layer_idx + 1)` |
| 6 | 归一化都是普通 RMSNorm | `Qwen4MoeTextRMSNorm` 用 **(1+w)** 形式（权重以 0 为中心），只有 DeltaNet 的门控 norm 是普通 **w**；DeltaNet 输出门是 **sigmoid** | L91–96、L111–120；`output_gate_type:"sigmoid"`；抽样实测 `linear_attn.norm.weight≈0.9`，`q_norm.weight≈0.1–0.5` |
| 7 | config.json 里有 `norm_topk_prob` | config.json 里**没有**。默认值 True | configuration_qwen4_moe.py L164 |
| 8 | MTP 可能要处理 | HF 自己加载时就忽略 `^mtp\.` | modeling L1002 `_keys_to_ignore_on_load_unexpected` |

## 1. 已核实的上游事实

### 1.1 `text_config` 的关键字段（原值）

- 结构：`hidden_size 2048`，`num_hidden_layers 40`，`layer_types` 按 [linear×3, full]×10 排列（30 层 DeltaNet + 10 层 QSA），`full_attention_interval 4`
- 注意力：`num_attention_heads 16`，`num_key_value_heads 2`，`head_dim 256`，`attention_bias false`
- RoPE：`partial_rotary_factor 0.25`（旋转维度 64），`rope_theta 1e7`，`mrope_section [11,11,10]`，`mrope_interleaved true`
- DeltaNet：`linear_num_key_heads 16`，`linear_num_value_heads 32`，`linear_key_head_dim 128`，`linear_value_head_dim 128`，`linear_conv_kernel_dim 4`，`mamba_ssm_dtype float32`，`output_gate_type sigmoid`
- MoE：`num_experts 256`，`num_experts_per_tok 8`，`moe_intermediate_size 512`，`shared_expert_intermediate_size 512`
- 超连接：`hc_count 4`，`hc_lowrank 256`
- PLE：`ple_layer_ids [2]`，`ple_embed_dim 2048`，`ple_conv_kernel_size 4`，`ngram_size 3`，`heads_per_ngram 8`，`ngram_vocab_size_base 10000000`，`make_ngram_vocab_size_divisible_by 512`，`split_ngram_parts 128`
- QSA 索引器：`indexer_n_heads 4`，`indexer_kv_heads 1`，`indexer_head_dim 128`，`indexer_budget 2048`，`indexer_compress_ratio 4`
- 其他：`vocab_size 248320`，`rms_norm_eps 1e-6`，`eos_token_id 248044`，`max_position_embeddings 1048576`，`tie_word_embeddings false`，`mtp_num_hidden_layers 1`
- `quantization_config`：`{quant_method:"fp8", activation_scheme:"dynamic", weight_block_size:[128,128], weight_per_tensor:false, act_per_tensor:false}`
- config.json 里没有、需要用代码默认值的三个键：`seed=1234`（L156）、`norm_topk_prob=True`（L164）、`output_gate_type` 缺省时用 `hidden_act`

### 1.2 张量名、形状、dtype

全部从分片头读出；前缀 `P = model.language_model.`。

- 词表两端：`P.embed_tokens.weight` BF16 [248320,2048]；`lm_head.weight` BF16 [248320,2048]
- 末尾混合器：`P.hyper_connection_mixer.{hc_norm.weight [8192], input_mix_weight_down.weight [256,8192], input_mix_weight_up.weight [8192,256]}`
- 每层（40 层）的两组超连接 `{attn,mlp}_hyper_connection.{hc_norm [8192], input_mix_weight_down [256,8192], input_mix_weight_up [8192,256], block_inject_weight [4,8192]}`，全部 BF16
- DeltaNet 层（30 层）`linear_attn.*`：
  - `in_proj_qkv [8192,2048]`，`in_proj_z [4096,2048]`，`in_proj_b [32,2048]`，`in_proj_a [32,2048]`
  - `conv1d.weight [8192,1,4]`，`A_log [32]`，`dt_bias [32]`，`norm.weight [128]`，`out_proj [2048,4096]`
  - 全部 BF16
- QSA 层（第 3、7、…、39 层）`self_attn.*`：
  - `q_proj [8192,2048]`：16 个头，每头 512 维，前 256 是 query、后 256 是门
  - `k_proj [512,2048]`，`v_proj [512,2048]`，`o_proj [2048,4096]`，`q_norm [256]`，`k_norm [256]`
  - `indexer.{index_qk_proj [640,2048], q_layernorm [128], k_layernorm [128]}`
  - 全部 BF16
- MoE（每层）：
  - `mlp.gate.weight [256,2048]` BF16
  - `mlp.experts.{0..255}.{gate,up}_proj.weight` F8_E4M3 [512,2048]，对应 `…weight_scale_inv` F32 [4,16]
  - `down_proj` F8_E4M3 [2048,512]，scale_inv F32 [16,4]
  - `mlp.shared_expert.{gate,up}_proj [512,2048]`、`down_proj [2048,512]`、`mlp.shared_expert_gate.weight [1,2048]`，全部 BF16
- PLE（只在 `layers.1`）：
  - `ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` F8_E4M3 [1250028,128]
  - `…ngram_embedding.weight_scale` BF16 [1]，实际值 0.005126953125
  - `ple_embedding.layer_multipliers` I64 [3]，实际值 [23703573157769, 20109073645365, 8052911324071]
  - `ngram_heads_vocab_sizes` I64 [16]，实际值为 10,000,000 之后的 16 个质数 10000019…10000339
  - `ngram_heads_offsets` I64 [16]，为上面的前缀和
  - `key_proj [8192,2048]`，`value_proj [2048,2048]`，`norm_key/norm_query/norm_conv [8192]`，`conv1d.weight [8192,1,4]`
- 跳过不加载的：视觉塔 333 个 BF16 张量（`model.visual.*`）；MTP（`mtp.*`），含 256 个 FP8 专家

**PLE 常量本地复算结果**：用 splitmix64 算法以 V=248320、n=3、层序号 0、seed=1234 复算出的 multipliers 与 checkpoint 里的值**完全一致**；16 个质数也一致；总行数 160,003,086，按 512 对齐填充到 160,003,584，再除以 128 个 shard 正好是每个 shard 1,250,028 行。乘积最大用到 63 位，int64 不会溢出。

**shard 拼接顺序按数字序**（shard_0、shard_1、…，不是字典序）。依据：SGLang `qwen4_exp.py` L2721–2776（`int(match)` 后 `shard_start = idx*shard_size`）；HF `conversion_mapping.py` L2580 用 `Concatenate(dim=0)`，其反操作是 `Chunk`。

### 1.3 分词器与 M0 的差异

- 规范化与 BPE：normalizer 为 null；ByteLevel 的 pre/post/decoder 都是 `add_prefix_space=false`；BPE 设置 `ignore_merges=true`（M0 已支持）。vocab 248044 个，merges 247587 条，added tokens 33 个（id 248044–248076）。模型的 `vocab_size` 是 248320，多出的 276 个是 tiktoken 路径下的保留位。
- **唯一需要改的地方是预分词正则**，和 Qwen2 相比多了 `\p{M}`（组合标记）：
  ```
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
- M0 的 `tokenizer_json.cpp` 第 71–73 行只认 Qwen2 和 Llama 两种正则的精确字符串，其他一律返回 `kUnimplemented`；`unicode.cpp` 把 Mn/Mc/Me 都归为 `kOther`。所以**当前 M0 无法加载这个分词器**。
- 生成用的 eos 来自 `generation_config`：[248046, 248044]。**PLE 里用的 EOS 是 `text_config.eos_token_id`=248044**，两者不要混用。

### 1.4 规范数学

以 HF `modeling_qwen4_moe.py@cff9901` 为准，括号里是行号。下面写的是单序列、无 padding 的情况，位置 p 从 0 开始。

**RMSNorm1p（L76–101）**：可按 G 维分组：
```
y = x · rsqrt(mean_G(x²) + ε) · (1 + w)
```
这个模型里的 RMSNorm 都是这种形式。

**超连接 GatedResidual（L1491–1519）**：X ∈ ℝ^{4H}，第 s 条流占 X[sH:(s+1)H]。
```
Xn  = RMSNorm1p_group=H(X; hc_norm)
a   = silu(W_down·Xn / 4)            ∈ ℝ^256
m   = σ(W_up·a)                       ∈ ℝ^8192
x_in = ¼ Σ_s m_s ⊙ Xn_s               ∈ ℝ^2048
inj  = 2σ(W_inj·Xn / 4)               ∈ ℝ^4
```
设子块输出为 f，则更新为 X'_s = X_s + inj_s · f(x_in)。残差用的是**未归一化的 X**。

**整体流程（L1600–1680）**：
- 初始 X⁰ = [e,e,e,e]，即 embedding 重复 4 份。
- 每层顺序：（若该层有 PLE）X += PLE(X) → attn 超连接 → token mixer → MoE 超连接。
- 输出：logits = W_lm · mixer(X)，其中 mixer 是不带 inj 的 GatedResidual。

**Gated DeltaNet（L461–648、L385–458）**：
- 输入投影：`[q̃|k̃|ṽ] = silu(causal_dwconv_K4(W_qkv x))`，拆分为 [2048 | 2048 | 4096]，每 128 维一个头。value 头 h 对应 key 头 ⌊h/2⌋。
- 预处理：
  - q = l2norm(q̃)/√128，k = l2norm(k̃)；l2norm 为 x·rsqrt(Σx²+1e-6)
  - β = σ(W_b x)
  - g = −exp(A_log) · softplus(W_a x + dt_bias)
- 递推（状态 S ∈ ℝ^{128×128}，FP32，初值 0）：
  ```
  S ← e^g S
  δ = β(v − Sᵀk)
  S ← S + k δᵀ
  o = Sᵀq
  ```
- 输出：y = RMSNorm(o; w, ε)（**普通 w**）⊙ σ(z)，z = W_z x 按 [32,128] 排布；out = W_out y。
- 卷积状态保存每个通道最近 3 个**激活前**的输入。

**QSA 注意力（L1399–1488、L1292–1359、L1104–1244，masking_utils）**：
- 投影：W_q x 按 [16,512] 排布，前 256 维为 q̃，后 256 维为 gate。
  - q = RoPE(RMSNorm1p(q̃; q_norm))
  - k = RoPE(RMSNorm1p(W_k x; k_norm))
  - v = W_v x
- RoPE：只转前 64 维，按 (i, i+32) 配对，用 rotate_half 方式；inv_freq_i = θ^{-2i/64}，i < 32。纯文本时 3 个 mRoPE 位置 id 相同，退化为普通 1D RoPE。
- 注意力：scale = 1/16；GQA 中 query 头 h 用 kv 头 ⌊h/8⌋；输出 out = W_o(attn ⊙ σ(gate))。
- 索引器：
  - `[q̃ᵢ(4×128) | k̃ᵢ(128)] = W_iqk x`
  - q 部分：qᵢ = RoPE_p(RMSNorm1p(q̃ᵢ))，只转前 64 维
  - 第 j 组 = token 4j..4j+3：Kⱼ = RoPE_{4j}(RMSNorm1p(mean(k̃ 四个 token)))
  - 打分：score(p,j) = Σ_{h<4} relu(q_{p,h}·Kⱼ)/√128
  - 候选组：j < C_p = ⌊(p+1)/4⌋
  - 选择：取 top-min(512, C_p) 个组展开成 token，再加上尾部 {4C_p … p}（最多 3 个 token）
- 推论（本地推导，不是上游文字）：**当 p+1 ≤ 2051 时，所有候选组都会被选中，QSA 与稠密因果注意力完全等价**。torch.topk 的并列顺序未定义，本项目统一按“分数降序，分数相同则组号小的优先”。
- KV 缓存保存全部 token 的 K/V，另外保存压缩后的索引 key（每 4 个 token 一个 128 维向量）。

**MoE（L707–747）**：
- 路由：p = softmax_f32(W_r x)，取 top-8，归一化 w = p_topk / Σp_topk。
- 输出：y = Σ_k w_k · down_e(silu(gate_e x) ⊙ up_e x) + σ(w_sg·x) · shared(x)。

**PLE（L796–991）**：
- 取上下文 token：t₀ 为当前 token；t₋₁、t₋₂ 往前取，**一旦遇到 EOS，就把它和更早的 token 都视为 EOS**；序列开头用 EOS 补齐。
- 哈希：
  - n=2：mix = t₀M₀ ⊕ t₋₁M₁
  - n=3：再异或 t₋₂M₂
  - 第 h 个头（n=2 为 0–7，n=3 为 8–15）：row = (mix mod size_h) + off_h
- 查表：e = concat_h bf16(fp8(row) × scale)，共 2048 维。
- 投影与门：
  - key = RMSNorm1p_g(W_k e) 按 [4,2048] 排布；value = W_v e
  - q = RMSNorm1p_g(X)
  - γ_s = ⟨key_s, q_s⟩/√2048；γ = sign·√max(|γ|, 1e-6)
  - gv_s = σ(γ_s)·value
- 输出：PLE = flat(gv) + silu(dwconv_{K=4, dilation=3}(RMSNorm1p_g(flat(gv))))，卷积状态 9 步 × 8192 通道。

**FP8 反量化**：
- 专家权重（`finegrained_fp8.py` L286–302）：W[n,k] = f8(q[n,k]) · scale_inv[⌊n/128⌋, ⌊k/128⌋]。
- 线上推理用的是激活动态量化（每 token 每 128 维一组）的 W8A8；CPU 参考只做权重反量化，结果是精确值。
- PLE 表（L449–470；SGLang L786）：rows.to(bf16) × weight_scale，乘积以 bf16 精度保存。

## 2. 推荐的拆分方式

我不建议用任务里预设的“一个大 M1”，而是按“读入文件”和“数值计算”两个边界拆开：

- **M1（PR #2）`feat/m1-qwen4-artifact-ingestion`**：负责把上游文件变成带类型、已校验、名字正确的张量。包括配置解析、FP8 dtype、块 scale 描述、只加载文本部分、PLE 128 个 shard 在逻辑上拼成一张表（不复制 19 GiB）、按完整清单逐个绑定张量、分词器的 `\p{M}` 改动、合成的 tiny Qwen4-FP8 夹具、`ignis_cli inspect`。
- **M2（PR #3）`feat/m2-qwen4-cpu-reference`**：负责从张量算出 logits。包括 §1.4 的全部算子、混合状态缓存、`Qwen4Model::forward`、HF golden 对拍。

拆分理由：
1. 每个 PR 职责单一。
2. M1 可以在 H100 上**不用 GPU、不读完整 56 GiB**，只靠 mmap 和分片头核对真实 checkpoint，几秒就能出结果；数值错误和名字/布局错误不会混在一起。
3. M2 的 HF golden 需要单独的 transformers 5.x 环境（M0 的 `requirements-golden.txt` 固定 `<5`），不应拖慢 M1。
4. M2 本身的规模已经和 M0 相当；再把读入部分并进去，审查会变得困难。

## 3. 路线图 M1→M6

| PR | 分支 | 内容 | Ubuntu CPU CI | H100 |
|---|---|---|---|---|
| M1 #2 | feat/m1-qwen4-artifact-ingestion | 见 §5 | tiny 夹具的读写与绑定、FP8 全部编码、PLE 常量、配置正反例、预分词 | 真实 checkpoint 清单与字节数对账；compat 分词器与 tiktoken 的 golden；FP8 与 torch 逐位对比 |
| M2 #3 | feat/m2-qwen4-cpu-reference | CPU 参考算子（双精度累加、一次舍入，沿用 M0 约定）；HybridStateCache；`Qwen4Model`；可选的 W8A8 仿真模式（每 token 128 维一组的 e4m3 量化，供 M4 紧对拍）；`qwen4_golden.py` | tiny 4 层（3 DeltaNet + 1 QSA）与 HF f64 对拍，T=32 覆盖稀疏选择；prefill 与 decode 结果一致；forward 无分配 | 真实模型 CPU 参考与 HF f64（FP8 已反量化）对拍：T=64 和 T=2304（>2051，覆盖稀疏）；top-1 100%；max_abs 初始门槛 5e-3，**首测后再校准** |
| M3 #4 | feat/m3-cuda-qwen4-correctness | CUDA 后端：显存分配器、CUDA arena、权重上卡、cuBLASLt BF16 GEMM、全部算子的朴素版 kernel、端到端 GPU 前向 | CPU 回归加 lint（CI 不装 nvcc） | tiny 与真实模型的 GPU 结果和 M2 参考对拍；显存实测与 §4 预算对账 |
| M4 #5 | perf/m4-hopper-moe-deltanet | SM90 FP8 块缩放 grouped GEMM（参考 DeepGEMM/CUTLASS 3.x 的设计，先核实许可证）；DeltaNet chunk-64 prefill（参考 FLA 算法）；融合 decode；decode 用 CUDA Graph | CPU 回归 | 与 M2 的 W8A8 仿真模式紧对拍；记录 tok/s 和 nsys 基线 |
| M5 #6 | feat/m5-qsa-paged-hybrid | 索引器打分加 top-k kernel、按 index 读取的稀疏 FlashAttention（paged）、分页的混合缓存、continuous batching、chunked prefill | 调度器的 CPU 单测 | T 跨过 2051 时与参考一致；长上下文（256K）显存与吞吐 |
| M6 #7 | feat/m6-serving-ple-offload-mtp | PLE 放到 pinned host 内存、GPU 直接读（参考 SGLang 的 `pinned` 方案）；MTP 推测解码；OpenAI 兼容服务；Modal 上 H100:2/4 的 TP/EP | CPU 回归 | PLE 在卡上与卸载两种方式结果逐位一致；与 SGLang 同机吞吐对比 |

decode 带宽上限（推算，未实测）：batch=1 时每 token 需读约 **5.21 GiB**。其中路由专家 8×3×40 个 = 0.94 GiB，DeltaNet 1.88 GiB，lm_head 0.95 GiB，超连接 0.64 GiB，注意力 0.51 GiB，共享专家 0.24 GiB。按 H100 SXM 标称 3.35 TB/s 计算，约 1.67 ms/token，**上限约 600 tok/s**。BF16 稠密权重占读取量的大头，这是 M4 的优化重点。

## 4. H100 80GB 显存预算

权重字节数是对分片头逐个求和得到的精确值；运行时各项是推算值，M3 时必须实测核对。

| 项目 | 大小 | 说明 |
|---|---|---|
| 路由专家 FP8 | 30.000 GiB（32,212,254,720 B） | 40×256×3×1 MiB |
| 专家 scale_inv F32 | 0.007 GiB | |
| DeltaNet BF16（30 层） | 1.884 GiB | |
| embed_tokens BF16 | 0.947 GiB | 只按 id 取行，也可以放主机 |
| lm_head BF16 | 0.947 GiB | |
| 超连接（81 个 GatedResidual） | 0.639 GiB | |
| QSA 注意力（10 层）+ 索引器 | 0.508 + 0.024 GiB | |
| 共享专家 + router | 0.235 + 0.039 GiB | |
| PLE 投影/norm/conv | 0.039 GiB | |
| **小计：文本权重（不含 PLE 表）** | **35.27 GiB** | |
| PLE n-gram 表 FP8 | 19.074 GiB | 方案 A 放显存 / 方案 B 放 pinned 主机内存 |
| 不加载 | 视觉 0.832 GiB，MTP 0.849 GiB | |
| CUDA 上下文 + cuBLAS 工作区 | 约 1.0 GiB（估） | |
| 临时 arena（8K token prefill 分块） | 约 3 GiB（估） | 4×2048 FP32 残差流每 token 32 KiB，加 MoE 分发缓冲 |
| 每 token 的 KV（BF16） | 21,120 B | 10 层×K、V×2 头×256×2 B = 20,480 B，加压缩索引 key 640 B |
| 每序列固定状态 | 约 63.1 MiB | DeltaNet 递推状态 30×32×128×128×4 B = 60 MiB，conv 状态 2.81 MiB（FP32），PLE conv 状态 0.28 MiB |

- **方案 A（PLE 放显存）**：79.65 GiB（81,559 MiB，需用 `nvidia-smi` 实测确认）− 1 − 54.34 − 3 ≈ **21.3 GiB 可用于 KV 和状态**。
  - 例：64 条序列时状态占 3.9 GiB，剩下的 KV 约 88 万 token。
  - 单条 1M 上下文需要 20.6 GiB KV，勉强能放下。
- **方案 B（PLE 放主机）**：可用空间约 **40.4 GiB**，主机端 pinned 占用 19.07 GiB（2 TB 内存足够）。
  - decode 时每 token 只取 16 行 × 128 B，PCIe 读取量可以忽略。
  - prefill 时的随机读取需要在 M6 实测。

## 5. M1 实现规格（PR #2，交给 GPT-6.2-Sol high）

### 5.1 文件树

```
include/ignis/core/dtype.h                    M  末尾追加 kF8E4M3、f8e4m3_t、编解码
src/core/dtype.cpp                            M  名字 "F8_E4M3"；convert_to/from_f32 支持
include/ignis/models/qwen4_config.h           N
src/models/qwen4/qwen4_config.cpp             N
include/ignis/models/quant.h                  N  BlockFp8Weight / ScaledFp8Table
src/models/quant/block_fp8.cpp                N
include/ignis/models/qwen4_weights.h          N
src/models/qwen4/qwen4_weights.cpp            N
src/models/qwen4/ple_tables.{h,cpp}           N  splitmix64 / 质数 / 偏移（私有头）
include/ignis/models/weight_store.h           M  WeightFilter 重载、num_skipped()
src/models/loader/weight_store.cpp            M
include/ignis/models/synthetic.h              M  TinyQwen4Options / write_tiny_qwen4_model
src/models/synthetic/tiny_qwen4.cpp           N
src/models/tokenizer/unicode.{h,cpp}          M  CharKind::kMark（Mn/Mc/Me）
src/models/tokenizer/pretokenizer.{h,cpp}     M  PretokenizerKind{kQwen2,kLlama3,kQwen4}
src/models/tokenizer/tokenizer_json.cpp       M  识别 kQwen4Pattern
apps/ignis_cli/{args,main}.cpp                M  `inspect --model DIR`（JSON 摘要 + 字节分类）
python/ignis_tools/qwen4_reference.py         N  FP8 全编码 golden / 分词 golden / 清单导出（只读分片头）
python/requirements-qwen4.txt                 N  transformers@cff9901bbfb5（5.26.0.dev0），tiktoken，tokenizers，safetensors；torch 沿用 2.6.0+cu124（setup.py 要求 ≥2.6）
tests/core/test_dtype_f8.cpp                  N
tests/loader/test_qwen4_config.cpp            N
tests/loader/test_block_fp8.cpp               N
tests/loader/test_qwen4_weights.cpp           N
tests/models/test_qwen4_ple_tables.cpp        N
tests/tokenizer/test_pretokenizer_qwen4.cpp   N
tests/golden/test_qwen4_real_manifest.cpp     N  label golden；需要 IGNIS_QWEN4_DIR
tests/golden/test_tokenizer_golden.cpp        M  加入 Qwen4 语料
tests/data/qwen4/{config.json,NOTICE}         N  上游原样复制（Apache-2.0 署名）
docs/m1-spec.md, docs/qwen4/ARCHITECTURE.md   N  ARCHITECTURE.md 收录 §1.4 并标注行号
scripts/run_m1_acceptance.sh, CMakePresets.json   新增 m1-acceptance 预设
```

### 5.2 头文件签名

签名遵守 GCC 11 的约束：不用 `<format>`、`<expected>`、`<ranges>`，不抛异常。

```cpp
// dtype.h（只追加，保持已有枚举值不变）
enum class DType : uint8_t { kF32, kF16, kBF16, kF64, kI8, kU8, kI16, kI32, kI64, kBool, kF8E4M3 };
// dtype_size(kF8E4M3)=1；dtype_is_float 改成显式判断：d<=kF64 || d==kF8E4M3
struct f8e4m3_t { uint8_t bits; };
template <> struct DTypeOf<f8e4m3_t> { static constexpr DType value = DType::kF8E4M3; };
// 解码：e=(b>>3)&15, m=b&7；(b&0x7f)==0x7f → NaN；e==0 → m·2^-9；否则 (1+m/8)·2^(e-7)。最大值 0x7e=448
float f8e4m3_bits_to_f32(uint8_t b) noexcept;
// 编码：逐行移植 PyTorch v2.6 c10/util/Float8_e4m3fn.h::fp8e4m3fn_from_fp32_value（BSD-3，需署名）：
// |x|≥480.0f(0x43F00000) → 0x7f(NaN)；<2^-6 走 fp32 加 2^14 再减的非规格化舍入；否则 RNE；最后 |= sign>>24
uint8_t f32_to_f8e4m3_bits(float f) noexcept;
```

```cpp
// qwen4_config.h
enum class Qwen4LayerKind : uint8_t { kLinearAttention, kIndexedAttention };  // "full_attention"→Indexed（cfg L197-200）
enum class GateActivation : uint8_t { kSigmoid, kSilu };
struct Qwen4QuantConfig {
  bool present = false; std::string quant_method, activation_scheme;  // "fp8" / "dynamic"
  bool weight_per_tensor = false, act_per_tensor = false;
  int32_t block_n = 0, block_k = 0;
  std::vector<std::string> modules_to_not_convert, modules_to_convert;
};
struct Qwen4TextConfig {
  int64_t vocab_size=0, hidden_size=0, num_hidden_layers=0, num_attention_heads=0, num_key_value_heads=0,
          head_dim=0, max_position_embeddings=0;
  double rms_norm_eps=1e-6, rope_theta=0, partial_rotary_factor=0;
  std::array<int32_t,3> mrope_section{}; bool mrope_interleaved=false, attention_bias=false, tie_word_embeddings=false;
  std::vector<Qwen4LayerKind> layer_types;
  int64_t linear_num_key_heads=0, linear_num_value_heads=0, linear_key_head_dim=0, linear_value_head_dim=0,
          linear_conv_kernel_dim=0;
  GateActivation linear_output_gate = GateActivation::kSigmoid;
  int64_t num_experts=0, num_experts_per_tok=0, moe_intermediate_size=0, shared_expert_intermediate_size=0;
  bool norm_topk_prob = true;                        // 缺省 True（cfg L164）
  int64_t hc_count=0, hc_lowrank=0;
  std::vector<int32_t> ple_layer_ids;                // 1 起算，排序去重（cfg L184）
  int64_t ple_embed_dim=0, ple_conv_kernel_size=0, ngram_size=0, heads_per_ngram=0, ngram_vocab_size_base=0,
          make_ngram_vocab_size_divisible_by=0, split_ngram_parts=0;
  uint64_t seed = 1234;                              // 缺省（cfg L156）
  int64_t indexer_n_heads=0, indexer_kv_heads=0, indexer_head_dim=0, indexer_budget=0, indexer_compress_ratio=0;
  int32_t eos_token_id=-1; std::optional<int32_t> bos_token_id;   // 标量，或 list 取 [0]
  int64_t mtp_num_hidden_layers=0; std::optional<DType> declared_dtype;
  int64_t rotary_dim() const noexcept;        // int(head_dim*partial)=64
  int64_t hc_hidden_size() const noexcept;    // 8192
  int64_t linear_key_dim() const noexcept;    // 2048
  int64_t linear_value_dim() const noexcept;  // 4096
  int64_t linear_conv_dim() const noexcept;   // 8192
  int64_t ngram_heads() const noexcept;       // 16
  int64_t ple_head_dim() const noexcept;      // 128
  int64_t ple_conv_dilation() const noexcept; // =ngram_size
  int64_t ple_conv_state_len() const noexcept;// 9
  std::optional<int32_t> ple_index_for_layer(int32_t layer_idx) const noexcept;  // 查 layer_idx+1 的位置
  int32_t count(Qwen4LayerKind k) const noexcept;
  Status validate() const;
};
struct Qwen4Config {
  std::string model_type; Qwen4TextConfig text; Qwen4QuantConfig quant; bool has_vision_config=false;
  static Result<Qwen4Config> from_json_string(std::string_view json);   // 支持多模态外层和纯 text 两种 config
  static Result<Qwen4Config> from_file(const std::filesystem::path& p);
};
```

`validate()` 需检查以下条件，违反时返回 `kInvalidArgument`：
- 维度：所有维度 > 0；`layer_types.size()==num_hidden_layers`，且只允许 linear 和 indexed 两种层；heads % kv == 0；`linear_num_value_heads % linear_num_key_heads == 0`。
- RoPE：`rotary_dim` 为偶数且 ≤ head_dim；`sum(mrope_section) == rotary_dim/2`。
- 超连接与 PLE：`hc_count > 1`；`ple_embed_dim % ngram_heads == 0`；`ple_layer_ids` 都在 [1, L] 内。
- 索引器：`indexer_kv_heads == 1`；`indexer_head_dim ≥ rotary_dim`；`indexer_budget % indexer_compress_ratio == 0`。
- 专家数：`num_experts_per_tok ≤ num_experts`。
- quant：若存在，则 method 必须为 fp8、activation 为 dynamic、两个 per_tensor 都为 false、block 为 2 个正整数。

除 §1.1 列出的三个缺省键外，**其余键缺失一律报错**。

```cpp
// quant.h
struct BlockFp8Weight {                 // HF Linear 布局 [N,K]
  TensorView q;                         // F8E4M3 [N,K]，连续存储
  TensorView scale_inv;                 // F32 [ceil(N/bn), ceil(K/bk)]
  int32_t block_n = 128, block_k = 128;
  int64_t out_features() const noexcept; int64_t in_features() const noexcept;
  double dequant(int64_t n, int64_t k) const;   // 精确：4+24 位有效数字的乘积在 double 下无舍入
};
Status validate_block_fp8(const BlockFp8Weight& w);   // 检查 dtype/形状；scale 必须有限且 >0，否则 kDataLoss
Status dequantize_block_fp8_rows(const BlockFp8Weight& w, int64_t row_begin, int64_t row_end,
                                 const TensorView& out);   // out F32 [rows,K]；只供测试和工具，forward 不用
struct ScaledFp8Table {                 // 语义同 FP8Embedding（finegrained_fp8.py L449-470）
  std::vector<TensorView> shards;       // 按 shard 数字序；每个都是 F8E4M3 [rows_per_shard, dim]
  int64_t rows_per_shard = 0, num_rows = 0, dim = 0; float scale = 1.f;
  Result<const uint8_t*> row_ptr(int64_t row) const;   // 越界返回 kOutOfRange；零拷贝
  // 规范行值：f32_to_bf16(f8(q)*scale)，M2 才使用
};
```

```cpp
// qwen4_weights.h
struct Qwen4GatedResidualWeights { TensorView hc_norm, mix_down, mix_up, inject; };   // 末尾 mixer 的 inject 为空
struct Qwen4DeltaNetWeights { TensorView in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, conv1d, dt_bias, A_log, norm, out_proj; };
struct Qwen4IndexerWeights  { TensorView index_qk_proj, q_layernorm, k_layernorm; };
struct Qwen4AttentionWeights{ TensorView q_proj, k_proj, v_proj, o_proj, q_norm, k_norm; Qwen4IndexerWeights indexer; };
struct Qwen4MoeWeights { TensorView router; std::vector<BlockFp8Weight> gate, up, down;
                         TensorView shared_gate, shared_up, shared_down, shared_expert_gate; };
struct Qwen4PleWeights { ScaledFp8Table table; TensorView layer_multipliers, heads_vocab_sizes, heads_offsets,
                         key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d; };
struct Qwen4LayerWeights { Qwen4LayerKind kind; std::optional<Qwen4DeltaNetWeights> linear;
  std::optional<Qwen4AttentionWeights> attn; Qwen4MoeWeights mlp; Qwen4GatedResidualWeights attn_hc, mlp_hc;
  std::optional<Qwen4PleWeights> ple; };
enum class Qwen4ByteCategory : uint8_t { kRoutedExpertsFp8, kRoutedExpertScales, kDeltaNet, kAttention, kIndexer,
  kSharedExperts, kRouter, kHyperConnection, kEmbed, kLmHead, kPleTable, kPleOther, kCount };
struct Qwen4BindReport { int64_t bound = 0, skipped_vision = 0, skipped_mtp = 0;
  std::array<uint64_t, size_t(Qwen4ByteCategory::kCount)> bytes{}; };
struct Qwen4Weights {
  std::shared_ptr<const WeightStore> store; TensorView embed_tokens, lm_head;
  Qwen4GatedResidualWeights final_mixer; std::vector<Qwen4LayerWeights> layers; Qwen4BindReport report;
  static Result<Qwen4Weights> bind(const Qwen4Config& cfg, std::shared_ptr<const WeightStore> store);
};
// weight_store.h 追加
struct WeightFilter { std::vector<std::string> skip_prefixes; };   // Qwen4 用 {"model.visual.","mtp."}
static Result<std::shared_ptr<const WeightStore>> open_dir(const std::filesystem::path&, const WeightFilter&);
size_t num_skipped() const noexcept;
```

`bind()` 的规则，全部为“不符合就失败”：

1. 每个名字、dtype、形状都与 §1.2 完全一致，否则返回 `kInvalidArgument`，错误信息带上名字和期望值。
2. `model.language_model.*` 下出现清单以外的张量，同样返回 `kInvalidArgument`。
3. FP8 一致性：如果 `<module>.weight` 是 F8，那么它的 module 不能在 `modules_to_not_convert` 里，而且必须有形状为 [ceil(N/bn), ceil(K/bk)] 的 `scale_inv`；反过来，在列表里的必须是 BF16。不一致返回 `kDataLoss`。
4. PLE：
   - shard 数量 == `split_ngram_parts`；
   - 每个 shard 都是 [padded/split, ple_head_dim]；
   - padded = ceil(Σ 质数 / divisor) · divisor；
   - 三个 I64 缓冲区必须与本地复算结果逐元素相等，否则返回 `kDataLoss`。
5. 不复制大张量：FP8 每元素 1 字节，天然对齐。F32 的 scale_inv 如果没对齐，沿用 M0 的对齐复制方式，共 7.5 MiB。

### 5.3 PLE 常量的计算（`ple_tables.cpp`）

照搬 L757–793：
- splitmix64 常数：γ=0x9E3779B97F4A7C15，M1=0xBF58476D1CE4E5B9，M2=0x94D049BB133111EB。
- 乘子：mult_i = 2·(sm(base + γ(i+1)) mod hb) + 1。其中 hb = max(1, ((2⁶³−1)/V)/2)，base = seed + 10007·ple_index。
- 质数：从 base−1 开始用试除法找下一个质数，取第 (ple_index·heads + h + 1) 个。

### 5.4 合成 tiny Qwen4-FP8 夹具

外层 config 与上游结构完全相同，包括 `text_config`、`quantization_config`、tiny 的 `vision_config`。参数：

- 基本：H=64，L=4，layer_types = [lin, lin, lin, full]，heads 4/2，head_dim 32，partial 0.25（旋转维度 8），mrope [2,1,1]，θ=1e7
- DeltaNet：k 头 2、v 头 4，k_dim = v_dim = 16，conv 4，gate sigmoid
- MoE：专家 8，top-2，moe_I 32，shared_I 32
- 超连接：hc 4，lowrank 16
- PLE：`ple_layer_ids [2]`，embed 64，ngram 3，heads_per_ngram 2（4 个头，每头 16 维），base 1000，质数为 1009/1013/1019/1021，divisor 128，填充后 4096 行，split 4（每 shard 1024 行），PLE scale 2⁻⁷
- 索引器：n_heads 2，kv 1，head_dim 16，budget 8，ratio 4（T ≥ 12 时开始稀疏选择）
- 词表：V=320，eos 319
- **`weight_block_size [16,16]`**：这样 gate/up 的 scale 为 [2,4]、down 为 [4,2]，能测到多块索引

权重生成方式：
- 用 splitmix64 生成均匀分布权重，沿用 M0 的取值范围。
- FP8 块的 scale_inv = amax/448，q = f32_to_f8e4m3(w/scale_inv)。

输出文件：
- 写成 3 个分片，PLE 的 shard 分散在不同文件里。
- 另写几个 `model.visual.*` 和 `mtp.*` 张量，用来测跳过逻辑。
- 写 `tokenizer.json`（Qwen4 正则）和 `modules_to_not_convert`，两者都按与上游相同的规则生成。

### 5.5 测试计划

**Ubuntu CPU CI（unit/lint/smoke，ASan/UBSan/LSan）：**
- **f8**：
  - 256 个编码逐个检查：0x38=1、0x7e=448、0x01=2⁻⁹、0x08=2⁻⁶、0x7f/0xff=NaN、0x80=−0。
  - 编码边界：464→448（ties-to-even），480→NaN，最小非规格化数的舍入。
  - 编码后再解码，256 个值都能还原。
- **config**：
  - 解析上游原样 config.json，检查所有派生量（64/8192/2048/4096/16/128/9、30 层 linear、10 层 indexed、ple_index_for_layer(1)==0）。
  - 至少 15 个反例，覆盖 §5.2 的每条校验。
- **ple_tables**：
  - 复算真实值：multipliers == [23703573157769, 20109073645365, 8052911324071]。
  - 16 个质数与 offsets 一致；padded 160,003,584；每 shard 1,250,028 行。
  - tiny 夹具的对应值。
- **block_fp8**：ragged 的 N=200、K=300，block 128 时 scale 形状为 [2,3]；`dequant(199,299)` 使用 scale[1][2]；scale 为非有限值或 0 时返回 `kDataLoss`。
- **weights**：
  - 正常路径：写 tiny 夹具 → 带过滤器打开 → bind；skipped 计数正确；跨 shard 边界的 `row_ptr` 正确。
  - 损坏路径，每种都单独测：缺 scale_inv、scale 形状错、多出未知张量、shard 形状错、I64 篡改、FP8 位置不一致。
- **pretokenizer_qwen4**：期望值按正则手工推导，H100 golden 会再核对。

  | 输入 | Qwen4 分割 | Qwen2（M0 旧行为） |
  |---|---|---|
  | `"a\u0301b"` | `["a\u0301b"]` | `["a","\u0301b"]` |
  | `"x \u0301y"` | `["x"," \u0301y"]` | `["x"," \u0301","y"]` |
  | `"!\u0301a"` | `["!\u0301a"]` | `["!\u0301","a"]` |
  | `"9\u0301"` | `["9","\u0301"]` | 同左 |

  另外 Qwen2 与 Llama 的旧用例必须全部保持不变。

**H100（`linux-cpu-debug-nosan` 加 `linux-cpu-release` 的 m1-acceptance 预设，不用 GPU）：**
- **real_manifest**：对真实 checkpoint 执行 bind 并核对：
  - 计数：bound 张量数；skipped_vision = 333、skipped_mtp = MTP 张量总数；30 层 DeltaNet、10 层 QSA、10,240×3 个 FP8 专家投影。
  - 字节数：与 §4 表格**逐类精确相等**，例如 RoutedExpertsFp8 == 32,212,254,720，PleTable == 20,480,458,752。
  - 预期只花几秒，内存只有 mmap 页缓存。
- **FP8 golden**：用 torch 2.6 对 256 个解码值和 65,536 个 f32 采样做 `.to(float8_e4m3fn)`，结果与本实现逐位一致。
- **分词 golden**：同一语料（含组合标记：天城文、泰文、阿拉伯文和希伯来文的变音符号、越南文、分解形式的 é）上，ignis 加载 compat `tokenizer.json`、HF `tokenizers` 和 tiktoken（`tiktoken.model` + `pat_str`）三者 id 完全一致。README 里的示例 id（如 24342 'Reason'）也要对上。**如果 compat 与 tiktoken 有差异，如实报告，不要强行修到一致。**
- **`ignis_cli inspect`**：输出 JSON，并把结果贴进 PR。
- **注意**：下载前先在 H100 上查找有没有现成的副本（共 33 个分片，56.0 GiB），下载需要单独授权。

### 5.6 审查清单（8 条）

1. **常量都能对上上游**：§1 的每个数字和名字在 `docs/qwen4/ARCHITECTURE.md` 里都标了来源（提交号加行号）；代码里没有凭记忆写的常量；三个缺省键都注明了出处。
2. **ABI 和枚举安全**：`kF8E4M3` 加在枚举末尾；所有对 DType 的 `switch` 都已更新（`-Wswitch` 下 0 警告）；`dtype_is_float` 已改成显式判断。
3. **FP8 位级正确**：编解码逐行对应 PyTorch v2.6 源码，并带 BSD-3 署名；H100 golden 逐位 100% 一致。
4. **严格校验**：清单之外的张量、形状或 dtype 不符、FP8 位置与 `modules_to_not_convert` 冲突、PLE 的 I64 缓冲区与复算不一致，**都会失败**并带清晰的错误信息；每种都有负向测试。
5. **不复制大数据**：PLE 的 19 GiB 和专家的 30 GiB 都只用 mmap 视图（检查 `num_aligned_copies` 里没有 FP8 张量）；shard 按数字序拼接，并有跨 shard 边界的测试。
6. **分词器改动最小**：只增加 `kMark` 和 `kQwen4Pattern`；Qwen2 和 Llama 的旧 golden 全部通过；新正则只靠精确字符串识别，其他正则仍返回 `kUnimplemented`。
7. **不违反 M0 约束**：GCC 11.2.1、glibc 2.17、GLIBCXX ≤ 3.4.19；`include/` 和 `src/` 里没有 `throw`；JSON 异常在边界处转换成 Status；`core/` 里没有 CUDA 头；`check_forbidden_features.sh` 通过。
8. **证据完整**：CI 的 sanitizer 全绿；H100 上 Debug 0 警告，m1-acceptance 无 SKIP；PR 中记录 revision、预设、命令、`inspect` 输出，以及逐类字节与 §4 表格的对账。

## 6. 还没确认的地方

- **HF golden 能否在 CPU 上跑**：HF 能否在 CPU 上以 f64 加载 FP8 checkpoint（`dequantize=True` 时 FP8Embedding 走哪条路径），以及能否加载 tiny 多模态外层 config，都要在 M2 实测；M1 不依赖这两点。
- **推算值**：H100 可用显存 81,559 MiB、上下文和临时 arena 大小、600 tok/s 带宽上限，都是推算，要在 M3 实测。
- **精度门槛**：M2 真实模型的 5e-3 是初始值，首测后再校准。
- **SGLang 行号**：引用的是 `436aaf0`（2026-12-06）。SGLang 更新很快，引用时请固定这个提交。
