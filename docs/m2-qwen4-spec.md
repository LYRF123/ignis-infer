# Milestone M2 规格：Qwen4-35B-A3B-FP8 CPU 参考前向、混合状态、端到端生成与 HF Golden 对拍

| 项目 | 值 |
|---|---|
| 分支 / PR | `feat/m2-qwen4-cpu-ref` → PR #3（基于 `main@4bfcad0`） |
| 上游基准 | `huggingface/transformers@cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9`（2026-12-04，`5.26.0.dev0`）；checkpoint `Qwen/Qwen4-35B-A3B-FP8@4d35041` |
| 角色 | 架构：Claude Opus 5.5；实现：GPT-6.2-Sol（Coder）；审查：GPT-6.2-Sol（独立 Reviewer） |
| 状态 | 实现规格（implementation-ready）。§2 的每条公式都已对照上游源码逐行核对，并在本地用独立实现与 HF 对拍（附录 A）。H100 上的项目尚未执行 |

**引用记号**（行号都指 `cff9901` 版本）：
- **M** = `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
- **C** = `configuration_qwen4_moe.py`
- **K** = `cache_utils.py`
- **MU** = `masking_utils.py`
- **F8** = `integrations/finegrained_fp8.py`
- **Q8** = `quantizers/quantizer_finegrained_fp8.py`
- **HK** = `integrations/hub_kernels.py`
- **MOE** = `integrations/moe.py`
- **cfg.json** = `tests/data/qwen4/config.json`（M1 原样复制的上游文件）

**结论标注**：`[实测]` 表示本次在本地实际运行过；`[源码]` 表示逐行读了上游源码；`[推算]` 表示由公式或字节数算出，还没有实测。

---

## 0. 核对方法与要先看的结论

### 0.1 核对方法

1. 克隆 `ignis-infer@4bfcad0`，读完：
   - M0/M1 文档；
   - `backend.h`、`causal_lm.h`、`paged_kv_cache.h`、`attention_metadata.h`、`arena.h`、`generator.{h,cpp}`；
   - `llama_family.cpp`、`qwen4_{config,weights}.h`、`quant.h`、`tiny_qwen4.cpp`、CPU ref 内核、CLI、CI 和 M1 验收脚本。
2. 浅克隆 `transformers@cff9901`，逐行读 M、C、K、MU、F8、Q8、HK 中所有相关代码。
3. **本地实测**：在临时 venv（torch 2.15.0+cpu，transformers 以 editable 方式装在 `cff9901`）里搭了一个与 ignis tiny 夹具同维度的 FP64 随机权重 `Qwen4MoeForCausalLM`，测得：
   - HF 原生“FP64”和真正 FP64 之间差 **2.7e-5**。原因是上游有 7 处强制 FP32 的“孤岛”，见 §2.10。
   - 把孤岛改成 FP64 后，HF 自己的 chunked prefill、逐 token decode 和整段 prefill 的差在 **≤2.8e-14**。
   - **我按本规格方程独立写的逐 token 参考实现**，与上述 FP64 HF 的差在 **≤1.9e-14**。
     - 覆盖：EOS 出现在第 0 位、连续 EOS 和 PLE 窗口内的 EOS；稠密到稀疏 QSA 的过渡（T=40，从 p=11 起进入稀疏区）；DeltaNet 的 GQA；超连接；PLE 空洞卷积。
   - **`torch.topk` 遇到并列分数时的取舍**，会让 tiny 模型的 logits 差到 **2.06**。
   - **稀疏区里当前 token 可能不在自己的注意集合中**：T=64 时，53 个稀疏 query 里有 9 个是这种情况。

   复现脚本在 `/tmp/m2exp/`，记录见附录 A。

### 0.2 与任务预设不一致或需要补充的地方（请先看）

| # | 任务预设 | 实际情况 | 依据 |
|---|---|---|---|
| D1 | 读 `include/ignis/models/model.h` | `main@4bfcad0` 中**没有这个文件**。模型接口在 `include/ignis/models/causal_lm.h`（`CausalLM`、`ForwardBatch`、`RuntimeLimits`）。M2 新增 `model_factory.h`，见 §3.9 | 仓库文件树 |
| D2 | PLE 状态要有 “EOS-seen history flags” | **不需要**。上游的移位规则只看前两个位置内有没有 EOS，因此状态只需“最近 2 个**原始** token id，初始为 EOS”。证明见 §2.4.1，跨 chunk 的情况已实测 | M L830–852、L861–885 `[源码][实测]` |
| D3 | 用 HF FP32/FP64 跑出参考 | HF 在 `dtype=float64` 下仍有 **7 处 FP32 孤岛**：RMSNorm、GatedRMSNorm、DeltaNet 内核、`A_log`、router softmax、索引器打分、eager softmax。RoPE 角度也是 FP32 计算。golden 工具必须使用 §4.3 的 “exact64” 补丁集 | M L92/95、L113/118、L286、L411、L561、L719、L1345、L1356、L1391、L1076/1084 `[实测 2.7e-5]` |
| D4 | “当前 token 总在注意集合里” | **稀疏区不成立**：p≡3 (mod 4) 时，当前 token 所在的组刚好完整，tail 为空；只有这个组被 top-k 选中，当前 token 才会被注意到 | M L1218、L1235–1237 `[实测]` |
| D5 | top-k 并列“随意”处理即可 | ReLU 会产生大量**完全相同的 0 分**，`torch.topk` 遇到并列时的选择没有定义。golden 必须把 `select_topk_indices` 改成 `deterministic=True`（稳定降序，组号小的优先），ignis 采用同一规则 | M L1104–1113、L1225 `[实测：差 2.06]` |
| D6 | “FP32 router logits” | 上游 router logits 用模型 dtype 计算（真实部署是 BF16），softmax 用 FP32，路由权重最后再**转回模型 dtype**。ignis 的 logits 用 F32（double 累加），softmax 和归一化用 double | M L718–723 |
| D7 | LM head “BF16×F32→F32” | 上游 `lm_head` 是普通 `nn.Linear`，BF16 部署下 **logits 是 BF16**。ignis 输出 F32；golden 由 FP64 hidden 加 FP64 权重算出 | M L2494、L2550 |
| D8 | DeltaNet 卷积状态 3 步 | HF 缓存 **4 步**（`conv_kernel_size`），最旧的一步不参与计算，数学上等价于 3 步。ignis 存 K−1=3 步 | M L219–227、K L1454–1496 |
| D9 | PLE 可放在任意层 | 上游配置校验要求 **PLE 层必须是 linear_attention 层**；真实模型的第 1 层满足 | C L265–272 |
| D10 | 真实模型 CPU 参考“几分钟” | 每 token 约 **3.32 GMAC**，T=2304 的 prefill 约 **6.7 TMAC**，单线程估计要 1 小时以上。M2 必须做**确定性多线程**（按输出切分，逐位与单线程一致）。见 §3.8 `[推算]` | §3.8 |
| D11 | “说明 FP8 动态激活量化的误差预算” | HF 的 W8A8 激活量化内核（Triton / DeepGEMM）从 HF kernel hub 加载，**不在 `cff9901` 源码里**，无法按行核实。M2 只做精确的权重反量化；W8A8 仿真推迟到 M4，并以我们自己的 CUDA 内核为准。解析估计见 §2.11 | F8 L179–282 |
| D12 | tiny 需要配置 `indexer_budget=8, compress_ratio=4` | M1 夹具**已经是这个配置**（`tiny_qwen4.cpp`）。p ≤ 10 为稠密，p ≥ 11（T ≥ 12）进入稀疏 | `tiny_qwen4.cpp` |
| D13 | HF 的 experts 在 FP64 下可直接运行 | 默认 `grouped_mm` 只支持 F32/BF16/F16，用 FP64 会报 `RuntimeError`。必须设置 `config._experts_implementation="eager"` | MOE L415、L662 `[实测]` |
| D14 | 在 CPU 上用 `from_pretrained` 跑 FP64 golden | 没有 GPU 时 Q8 会**自动反量化到 BF16**（L38–44），而且 tiny 的多模态外层配置与 M1 夹具中的假 visual 张量会让严格加载变复杂。golden 改用 §4.3 的**手写严格加载器**，模型直接从 `Qwen4MoeForCausalLM(text_config)` 构造 | Q8 L31–77 |

---

## 1. 范围、非目标与文件清单

### 1.1 范围（M2 必须交付）

1. **Qwen4 文本主干的 CPU 参考前向**，作为 M3 CUDA 的对照基准：
   - 超连接、PLE（第 1 层）、30 层 Gated DeltaNet、10 层 QSA（含索引器）、256 个专家的 FP8 MoE 加共享专家、final mixer 和 LM head；
   - 支持 prefill、chunked prefill、decode，以及多序列混合 batch。
2. **混合序列状态** `Qwen4StateStore`，包含：
   - DeltaNet 递推状态和卷积环形缓冲；
   - PLE 的上下文 id 和空洞卷积环形缓冲；
   - 索引器 tail；
   - 分页 KV，外加每个完整 4-token 组的压缩索引 key（扩展 `PagedKvCache`）。
3. 新的 **`Qwen4Model : CausalLM`**，带零分配前向和 arena 计划；新的 `Qwen4Ops` 后端扩展接口及其 CPU 实现；确定性线程池。
4. **端到端生成**：
   - `ignis_cli --synthetic qwen4 --prompt ...`
   - `ignis_cli --model /workdir/models/Qwen4-35B-A3B-FP8 --prompt ... --threads 12`

   支持贪心和采样（采样沿用 M0 的 `Backend::sample`）。
5. **HF golden**：
   - `python/ignis_tools/qwen4_m2_golden.py` 和 `qwen4_hf_exact.py`；
   - tiny golden 文件随仓库提交，CI 可直接校验；
   - 真实 checkpoint 在 H100 上生成 golden；
   - `scripts/run_m2_acceptance.sh` 和 `m2-acceptance` 预设。
6. **不破坏 M0/M1**：
   - Llama、Qwen2.5、Qwen3 的数值逐位不变；
   - M1 的绑定、字节对账和分词器结果不变；
   - `make_cpu_ref_backend()` 默认单线程，行为与 M0 一致。

### 1.2 非目标

| 不做 | 去向 |
|---|---|
| CUDA 内核、显存分配、cuBLASLt | M3 |
| W8A8 动态激活量化仿真；DeltaNet chunk-64 算法；FP8 grouped GEMM | M4 |
| continuous batching、调度器、长上下文显存、索引器 top-k kernel | M5 |
| MTP 推测解码、cache 回滚（`crop`）、PLE 卸载到主机、TP/EP | M6（TP/EP 在 M5/M6） |
| 视觉塔、多模态 3D position id | 不在路线图内 |
| padding 和 packed 序列（`seq_idx`、`conv_mask`） | 不做：ignis 的 batch 是 varlen，没有 padding |
| BF16/F16 KV cache | M3 |

### 1.3 文件清单（N=新增，M=修改）

```
docs/m2-qwen4-spec.md                                  N  本文
docs/qwen4/ARCHITECTURE.md                             M  加入 §2.10 数值孤岛表、§2.6 的陷阱 T4/T5、§3.5 状态布局
include/ignis/backend/backend.h                        M  + Fp8BlockWeightView, Fp8RowTableView, gemm_block_fp8(), qwen4_ops()
include/ignis/backend/qwen4_ops.h                      N  Qwen4Ops 抽象接口（§3.3）
include/ignis/backend/cpu_ref_backend.h                M  CpuRefOptions{num_threads}; make_cpu_ref_backend(const CpuRefOptions& = {})
include/ignis/backend/paged_kv_cache.h                 M  KvCacheConfig.index_dim/index_group；index_k(layer)；friend Qwen4Model
include/ignis/backend/attention_metadata.h             M  PrevalidatedKvWrites 增加 friend Qwen4Model
include/ignis/models/causal_lm.h                       M  SequenceStateStore；ForwardBatch.state/state_slots；
                                                          virtual kv_cache_config/kv_block_multiple/create_state_store
include/ignis/models/model_config.h                    M  ModelArch 末尾追加 kQwen4（只用作适配视图）
include/ignis/models/llama_family.h                    M  kv_cache_config 改为 override
include/ignis/models/rope.h                            M  + build_partial_rope_tables(theta, rotary_dim, max_seq_len, alloc)
include/ignis/models/qwen4_model.h                     N
include/ignis/models/qwen4_state.h                     N
include/ignis/models/model_factory.h                   N  load_causal_lm(dir, backend, limits)
include/ignis/runtime/generator.h                      M  持有 SequenceStateStore
src/backend/paged_kv_cache.cpp                         M  索引 key 区域追加在 K/V 区域之后，M0 布局不变
src/backend/cpu_ref/cpu_ref_backend.cpp                M  构造线程池；qwen4_ops()
src/backend/cpu_ref/thread_pool.{h,cpp}                N  确定性 parallel_for，派发时不分配内存
src/backend/cpu_ref/gemm.cpp                           M  多线程加多累加器，结果与 M0 逐位一致
src/backend/cpu_ref/gemm_block_fp8.cpp                 N
src/backend/cpu_ref/qwen4/qwen4_ops_cpu.{h,cpp}        N  CpuRefQwen4Ops 与 workspace 计算
src/backend/cpu_ref/qwen4/hyper_connection.cpp         N
src/backend/cpu_ref/qwen4/ple.cpp                      N
src/backend/cpu_ref/qwen4/causal_conv.cpp              N  DeltaNet（d=1）和 PLE（d=3）共用
src/backend/cpu_ref/qwen4/gated_delta.cpp              N  递推与 gated RMSNorm
src/backend/cpu_ref/qwen4/qsa.cpp                      N  prepare、indexer_prepare、indexer_select、indexed_attention
src/backend/cpu_ref/qwen4/moe.cpp                      N  路由与按专家顺序的 FP8 专家计算
src/backend/cpu_ref/validate.{h,cpp}                   M  共用校验函数
src/models/qwen4/qwen4_model.cpp                       N
src/models/qwen4/forward_plan.{h,cpp}                  N
src/models/qwen4/qwen4_state.cpp                       N
src/models/llama_family/{llama_family.cpp,rope.cpp}    M  拒绝 batch.state；新增 partial-RoPE 表（复用 M0 的 float 公式）
src/models/loader/model_config.cpp                     M  validate() 接受 kQwen4 视图；from_json 仍只识别 llama/qwen2/qwen3
src/models/model_factory.cpp                           N
src/runtime/generator.cpp                              M
apps/ignis_cli/{args.h,args.cpp,main.cpp}              M  --synthetic qwen4 用于生成、--threads、按 model_type 分派
python/ignis_tools/qwen4_hf_exact.py                   N  exact64 补丁、严格加载器、LazyFp8Experts、ShardedFp8Rows
python/ignis_tools/qwen4_spec_ref.py                   N  按规格独立实现的逐 token 参考（用作自检的第三个参照）
python/ignis_tools/qwen4_m2_golden.py                  N  子命令 selftest / tiny / real / real-stock
python/requirements-m2-golden.txt                      N
scripts/setup_m2_golden_env.sh                         N  建立独立 venv，需要显式授权后执行
scripts/run_m2_acceptance.sh                           N
CMakePresets.json, tests/CMakeLists.txt                M  m2-acceptance 预设和测试标签
tests/support/qwen4_reference_ops.{h,cpp}              N  独立的朴素 double 参考（不调用生产代码）
tests/support/tiny_fixtures.{h,cpp}                    M  Qwen4 batch 和状态辅助函数
tests/backend/test_thread_pool.cpp                     N
tests/backend/test_cpu_gemm_block_fp8.cpp              N
tests/backend/test_qwen4_{hc,ple,causal_conv,gated_delta,qsa,moe}.cpp   N
tests/backend/test_paged_kv_cache.cpp                  M  索引区域
tests/models/test_qwen4_state.cpp                      N
tests/models/test_qwen4_tiny.cpp                       N  不变量
tests/models/test_forward_noalloc.cpp                  M  + qwen4（1 和 4 线程）
tests/golden/test_qwen4_tiny_hf_golden.cpp             N  读取仓库内 golden（标签 unit，CI 跑）
tests/golden/test_qwen4_real_golden.cpp                N  H100（标签 golden）
tests/runtime/test_generator.cpp                       M
tests/apps/test_cli_qwen4_generate.py                  N
tests/data/qwen4/tiny_hf_golden.safetensors            N  ≤512 KiB；附 tiny_hf_golden.json 记录来源
```

---

## 2. 前向数学（逐行对照 `cff9901`）

### 2.0 记号与 ignis 数值约定

**真实模型记号**：
- H=2048，n=`hc_count`=4，R=`hc_lowrank`=256，ε=1e-6（cfg.json L15–16、L20、L106）。
- DeltaNet：H_k=16，H_v=32，D_k=D_v=128。
- QSA：H_q=16，H_kv=2，D=256，r=64（`int(256·0.25)`）。
- 索引器：n_i=4，D_i=128，B=2048，G=4。
- MoE：E=256，k=8，I=512。
- V=248320，EOS_ple=248044。

**ignis M2 数值约定**（沿用 M0：double 累加，每个输出只舍入一次）：
- **N1**：激活和缓存都用 F32 存储。所有归约（点积、平方和、softmax 分母、专家加权求和）都在 double 中按固定顺序进行，最后舍入一次到 float。
- **N2**：权重一律读成精确值：BF16→F32 无损；FP8 的 `f8(q)·scale_inv` 在 double 中算，4 位有效数字乘 24 位只需 28 位，无损。乘以 F32 激活时 double 乘积也无损（≤52 位），所以**每个乘积项都没有舍入**。
- **N3**：保持 `-ffp-contract=off`，不开 fast-math。SIMD 只能用在**彼此独立的输出**之间（多行或多 token 各自累加），不能把同一个和拆开重排。
- **N4**：除非另有说明，各 op 的输出值就是 “double 中计算的精确表达式，最后 `float()` 一次”。§2 中出现的 `float(...)` 都是规定的舍入点，必须照做，因为它们决定 prefill/decode 是否逐位一致。

### 2.1 两种 RMSNorm

| 名称 | 公式 | 用在哪里 | 依据 |
|---|---|---|---|
| **RMSNorm1p**（可分组） | `y = x·rsqrt(mean_G(x²)+ε)·(1+w)`，每 G 个元素一组 | hc_norm（G=H）、PLE 的三个 norm（G=H）、q_norm/k_norm（每头 256）、索引器 `q_layernorm`/`k_layernorm`（每头 128） | M L76–96：分组 L85–89，FP32 L92，(1+w) L95；权重以 0 为中心初始化 L1019–1021 |
| **GatedRMSNorm**（普通 w） | `y = (w·norm(o))·act(z)`，act 为 sigmoid | 只有 DeltaNet 输出用 | M L104–120：w 初始化为 1（L107），`self.weight * h.to(input_dtype)` 在 L117，门在 L118；act 取 `output_gate_type="sigmoid"`（M L496，cfg.json L97） |

**陷阱 T1**：
- 索引器的 `q_layernorm` / `k_layernorm` 虽然名字里有 “layernorm”，实际是 **RMSNorm1p**（M L1308–1309），不是 LayerNorm，也不是普通 RMSNorm。
- DeltaNet 的 `norm` 是**普通 w**（真实权重约为 0.9）。其余所有 norm 都是 **1+w**。

ignis 中两种 norm 的计算方式：

```
RMSNorm1p: inv = 1/sqrt(mean_double(x²) + ε)
           y = float( double(float(double(x)·inv)) · (1 + double(w)) )
GatedRMSNorm: n = float(double(o)·inv)
              y = float( double(n)·double(w)·σ(double(z)) )
```

### 2.2 Embedding 与超连接初始化

- `e_t = embed_tokens[id_t]`，**没有缩放**（M L1619–1620）。
- `X_t = [e_t, e_t, e_t, e_t] ∈ ℝ^{nH}`，即 `repeat(1,1,n)` 平铺（M L1662）。

### 2.3 超连接 GatedResidual（M L1491–1519，调用处 L1552–1571）

```
Xn  = RMSNorm1p_{G=H}(X; hc_norm)                     ∈ ℝ^{nH}        L1509
a   = silu( (W_down·Xn) / n )                         ∈ ℝ^R           L1510   ← /n 作用在 down 投影的输出上
m   = σ( W_up·a )                                     ∈ ℝ^{nH}        L1511
x_in = (1/n)·Σ_{s<n} m_s ⊙ Xn_s                      ∈ ℝ^H           L1512–1515（对流求 mean）
inj = 2·σ( (W_inj·Xn) / n )                           ∈ ℝ^n           L1518   （final mixer 没有这一项）
子层输出 f = Block(x_in);  X'_s = X_s + inj_s·f       （每条流 s）     L1564–1565 / L1570–1571
```

- 残差加在**未归一化**的 X 上（L1519 返回的 `hyper_input` 就是输入本身）。
- ignis 中 `hc_post` 的计算：`X[t,sH+i] = float(double(X)+double(inj_s)·double(f_i))`。`inj` 和 `f` 都以 F32 存储。

### 2.4 PLE（只在第 1 层；`ple_layer_ids=[2]` 从 1 起数，C L184，M L1531）

PLE 在注意力超连接**之前**执行：`X ← X + PLE(X, ids)`（M L1547–1550）。

#### 2.4.1 n-gram 窗口与 EOS 规则（M L830–852、L855–885）

在 `history = [ctx(2 个原始 id) | 本次 chunk 的 id]` 上，对位置 i 做移位 s∈{1,2}：
- `segment_start(i)` = i **之前**（不含 i）最后一个 EOS 的位置 + 1（L837–840）；
- 有效条件是 `i−s ≥ segment_start(i)`（L851），否则用 EOS 代替（L852）。

**这等价于：位置 [i−s, i−1] 内没有 EOS**。所以：

```
t0 = h[i]                                   （当前 token 即使是 EOS 也保留，此时其前驱照常取）
t1 = h[i−1]                                 （h[i−1] 本身是 EOS 时，结果仍是 EOS）
t2 = (h[i−1] == EOS) ? EOS : h[i−2]
```

- 序列开头左侧用 EOS 补齐：L866 用 EOS 填充 `previous_context`；L873–876 在 chunk 很短时也补 EOS。
- 缓存中保存的是**原始** id（L869–879），每次调用都重新做屏蔽。

**结论（D2）**：PLE 的上下文状态就是 `ctx[2]`（原始 id 的环形缓冲，reset 时设为 EOS_ple），**不需要额外的 EOS 标志**。

已实测的跨 chunk 情况：切分 `[1,1,38]`、`[3,5,1,7,13,11]`、`[12,1×28]`、全部逐 token；EOS 位于 0、5、6、17、30。全部 ≤2.8e-14。

`EOS_ple` 取 `text_config.eos_token_id`（如果是 list 取第 0 个，M L809）= 248044。它**不是**生成时用的 EOS 列表 [248046, 248044]。

#### 2.4.2 哈希（M L887–902）与陷阱 T2：取模的符号与溢出

```
mix₂ = (t0·m0) ⊕ (t1·m1)                    head h ∈ [0,8)：  row_h = (mix₂ mod P_h) + O_h
mix₃ = (t0·m0) ⊕ (t1·m1) ⊕ (t2·m2)         head h ∈ [8,16)： row_h = (mix₃ mod P_h) + O_h
```

- m 取自 checkpoint 的 `layer_multipliers` I64[3]，P 是 `ngram_heads_vocab_sizes`，O 是它们的前缀和 `ngram_heads_offsets`（M L811–825）。
- 上游用 int64 乘法加 `torch.remainder`（L899）。`torch.remainder` 与 Python `%` 一样是 floor-mod，结果符号跟除数一致；C++ 的 `%` 向零截断，结果符号跟被除数一致。两者**只在被除数为负时不同**。
- **证明被除数恒非负**：
  1. `m_j ≤ 2·⌊⌊(2⁶³−1)/V⌋/2⌋+1 ≤ ⌊(2⁶³−1)/V⌋`（M L765–772）；
  2. `0 ≤ t < V`，所以 `t·m_j ≤ (V−1)·⌊(2⁶³−1)/V⌋ < 2⁶³`；
  3. 真实模型的最大乘积为 2⁶³ 的 0.638 倍，用 63 位 `[实测]`；
  4. 非负 int64 做 XOR 后最高位仍为 0。
- **ignis 规定**：
  - 全部用 `uint64_t` 运算（避免有符号溢出的未定义行为）；
  - `load()` 时校验 `0 < m_j ≤ (2⁶³−1)/V`，并要求 `P_h > 0`；
  - forward 时校验 `0 ≤ id < V`（已有）。
  - 有了这些校验，`uint64 %` 与 `torch.remainder` 逐位一致。
  - 违反时返回 `kDataLoss`，并为此写负向测试。
- 填充行（160003086…160003583）永远不会被访问到。

#### 2.4.3 查表与反量化（M L908；F8 L449–470）

- `e_t = concat_{h=0..15} row_value(row_h)`，共 16×128 = 2048 维，按 head 顺序排列（L902、L908 的 `flatten(-2)`）。
- `row_value = bf16_round( f8(q)·scale )`，scale 为 0.005126953125（BF16）。
  - 规定与 BF16 部署一致：PyTorch 的 BF16 乘法先在 FP32 中算出精确乘积（4×8 位），再舍入一次到 BF16，与 SGLang L786 相同。
  - ignis 用 F32 存储 BF16 值；HF golden 加载器做同样的舍入（§4.3）。
- 读表使用 M1 的 `ScaledFp8Table`：零拷贝，分片按数字序排列。

#### 2.4.4 门控与空洞卷积（M L969–990、L945–966）

```
key  = RMSNorm1p_{G=H}( W_key·e ; norm_key ).reshape(n,H)            L978   W_key ∈ ℝ^{nH×2048}
val  = W_val·e                                                         L979   ∈ ℝ^H
q    = RMSNorm1p_{G=H}( X ; norm_query ).reshape(n,H)                  L980   X 是加 PLE 之前的残差
γ_s  = ⟨key_s, q_s⟩ / √H                                              L981   ← √2048（每条流的宽度），不是 √8192
γ'_s = sign(γ_s)·√max(|γ_s|, 1e-6)                                    L982   （sign(0)=0 → γ'=0 → σ=0.5）
gv_s = σ(γ'_s)·val                                                    L983   ∈ ℝ^{nH}
gvn  = RMSNorm1p_{G=H}( gv ; norm_conv )                              L984
c_t[ch] = Σ_{k=0..3} w[ch,k]·gvn_{t−9+3k}[ch]   （τ<0 时 gvn_τ=0）     L959–960 + M L165–174（padding=(K−1)·d=9，dilation d=ngram_size=3）
PLE_t = gv_t + silu(c_t)                                              L989
```

**陷阱 T3（运算顺序）**：
1. `norm_conv` 在卷积**之前**；
2. SiLU 在卷积**之后**；
3. 残差加的是**未归一化**的 gv；
4. 卷积状态保存的是**归一化后**的 gvn（卷积的输入），深度 (K−1)·d = 9（M L930），共 8192 个通道；
5. 当前 token 对应 `w[:,3]`。

### 2.5 Gated DeltaNet（30 层；M L461–648，内核 L385–449）

```
u    = W_qkv·x                       ∈ ℝ^{8192}（卷积前、激活前；这就是卷积状态保存的值）  L526
y    = silu( Σ_{k=0..3} w_conv[c,k]·u_{t−3+k}[c] )      （无 bias，L479–486；τ<0 时 u=0）   L535–542, M L136–177
q̃,k̃,ṽ = split(y, [2048, 2048, 4096]) → [16,128], [16,128], [32,128]                    L545–557
β    = σ(W_b·x)                                          ∈ ℝ^{32}                          L559
g    = −exp(A_log)·softplus(W_a·x + dt_bias)             ∈ ℝ^{32}                          L561
       softplus(x) = (x > 20) ? x : log1p(exp(x))   ← torch 默认 β=1、threshold=20
z    = W_z·x → [32,128]（按 head 主序）                                                    L529–530
q    = l2(q̃)/√128,  k = l2(k̃),  l2(v)=v·rsqrt(Σv² + 1e-6)   ← ε 固定为 1e-6，不是 rms_norm_eps   L236–239, L415–420, L572
value head h 使用 key head ⌊h/2⌋（repeat_interleave，连续两个 value head 共用一个 key head）   L404–407, L279–282
对每个 value head h，状态 S_h ∈ ℝ^{D_k×D_v}（S[i][j]，i 是 key 维，j 是 value 维；F32，初始为 0）   L424–428
  S ← exp(g_h)·S                                          L435–436
  kv[j] = Σ_i S[i][j]·k[i]          （即 Sᵀk）              L439
  δ[j]  = β_h·(v[j] − kv[j])                              L440
  S[i][j] ← S[i][j] + k[i]·δ[j]     （即 S + k δᵀ）         L441
  o[j]  = Σ_i S[i][j]·q[i]          （即 Sᵀq，使用更新后的 S）  L443
out  = W_out · flatten( GatedRMSNorm(o_h; w_norm 普通 w) ⊙ σ(z_h) )                       L642–647
```

**ignis 的递推方式**：
- prefill 和 decode **都用逐 token 递推**，不实现 chunk 算法。上游的 chunk 算法与递推在数学上等价（附录 A：两者在 f64 下差 1e-14），chunk-64 留给 M4。
- 每个 token、每个 head 的计算：
  1. `Sd = double(S)·exp(g)`，不舍入；
  2. `kv[j] = Σ_i Sd[i][j]·k[i]`，在 double 中按 i 升序累加；
  3. `S'[i][j] = float(Sd[i][j] + k[i]·δ[j])`，舍入一次；
  4. `o[j] = float(Σ_i double(S'[i][j])·q[i])`。
- `exp(g)`、softplus、σ 都在 double 中计算。`q`、`k` 的 l2 结果和 β、g 存为 F32。
- 状态布局为 `[slot][H_v][D_k][D_v]`，与 HF 的 (B,H_v,D_k,D_v) 一致；j 维连续，方便向量化 `kv` 和 `o` 的计算。

### 2.6 QSA 索引注意力（第 3、7、…、39 层；M L1399–1488，索引器 L1292–1359）

**投影与 RoPE**：

```
qg   = (W_q·x).view(16, 512)；q̃_h = qg[h, 0:256]，gate_h = qg[h, 256:512]（按 head 交错存放，不是前后两半）  L1439–1442
q_h  = RoPE_p( RMSNorm1p(q̃_h; q_norm) )；k_g = RoPE_p( RMSNorm1p((W_k·x)_g; k_norm) )；v_g = (W_v·x)_g      L1444–1449
```

RoPE 的规则（M L1076、L1084、L1101、L1247–1289）：
- 只旋转前 r=64 维，后 192 维保持不变；
- 对 i<32，c_i=cos(p·inv_i)，s_i=sin(p·inv_i)：
  - `y_i = x_i·c_i − x_{i+32}·s_i`
  - `y_{i+32} = x_{i+32}·c_i + x_i·s_i`
- `inv_i = fp32( 1 / fp32(pow(1e7, fp32(2i/64))) )`，角度为 `fp32(float(p)·inv_i)`。**角度计算属于模型定义的一部分，用 FP32**，与 M0 的 `rope_frequency.h` 公式相同，宽度取 `rotary_dim`=64，**不是 head_dim**。
- 纯文本时三组 mRoPE position id 相同，L1096–1100 的交错重组不改变任何值，所以 `mrope_section`/`interleaved` 对文本没有影响。

**注意力**（M L1362–1396、L1486–1487）：
- query head h 使用 KV head `⌊h/8⌋`（`repeat_kv`），scale = 256^−0.5 = 1/16（L1408）；
- 在集合 Sel(p) 上做 softmax；
- `out = W_o·(concat_h o_h ⊙ σ(gate))`。

**索引器**（L1326–1357）：

```
[ĩq(4×128) | ĩk(128)] = W_iqk·x                                                L1326–1329
iq_h = RoPE_p( RMSNorm1p(ĩq_h; q_layernorm) )        （只旋转前 64 维）          L1331–1332
第 j 组 = token 4j..4j+3；K_j = RoPE_{4j}( RMSNorm1p( mean_{τ∈组j} ĩk_τ ; k_layernorm ) )   L1333–1348
       （对未归一化的 k 求平均；用组内第一个 token 的 cos/sin，即位置 4j）
C_p  = ⌊(p+1)/4⌋（已完整的组数，包括 p 自己刚好补满的那一组）                        L1218（MU 的计数：q_count=p+1）
score(p,j) = Σ_{h<4} relu(iq_h · K_j) / √128,   j < C_p                       L1356–1357
Top(p) = 按 (score 降序, j 升序) 取前 min(B/G=512, C_p) 个组                      L1224–1225 + 稳定排序规则
Sel(p) = ⋃_{j∈Top(p)} {4j..4j+3}  ∪  {4C_p, …, p}（tail，最多 3 个，不计入预算）     L1228–1237
```

**陷阱 T4（D4）**：
- p ≡ 3 (mod 4) 时 tail 为空，p 属于组 C_p−1。在稀疏区（C_p > 512），只有这个组被选中，p 才会被注意到。
- 不能人为把 p 加入 Sel(p)，也不能在打分前把当前组排除在外。

**稠密区与稀疏区的分界**：
- C_p ≤ 512 ⟺ p ≤ 2050（tiny：C_p ≤ 2 ⟺ p ≤ 10）时，选中全部组，结果是标准的因果稠密注意力；
- p ≥ 2051（tiny：p ≥ 11）进入稀疏区。

**陷阱 T5（D5）**：
- 上游使用 `scores.topk`（L1111），并列时的取舍没有定义。ReLU 会产生大量精确的 0 分，所以边界上的并列很常见（tiny 中 192 次边界检查有 3 次是并列 `[实测]`）。
- ignis 规定按 “分数降序、组号升序” 排序（等价于 `select_topk_indices(deterministic=True)` 的稳定排序，L1107–1109）；golden 工具做同样的补丁。

**打分精度**：
- 上游即使在 f64 下也用 `.float()` 打分（L1356），组平均也是 `.float().mean()`（L1345）。
- ignis 的计算：每个 head 的点积在 double 中累加后舍入为 float；ReLU 和对 head 求和用 float，按 h 升序；最后 `/ float(√128)`。排序基于这个 float 分数。

**缓存**：
- 每层保存全部 token 的 K/V，以及每个完整组的压缩 key K_j。
- 组 j 在 token 4j+3 写入时计算，完成后再也不改（K L346–399）。
- 未完整组的原始 ĩk 放在序列状态的 tail 中。

### 2.7 MoE（M L707–747、L668–704；FP8 F8 L823–863）

```
ℓ    = W_r·x                    （ignis 用 F32；上游用模型 dtype）          L718
π    = softmax(ℓ)               （ignis 用 double；上游用 FP32）            L719
Top  = 按 (ℓ 降序, e 升序) 取前 8 个  （softmax 单调，按 ℓ 排序与按 π 排序等价，还避免了概率舍入造成的并列）   L720
w_e  = π_e / Σ_{e'∈Top} π_e'    （norm_topk_prob 缺省为 True，C L164）       L721–722
E_e(x) = W_down,e · ( silu(W_gate,e·x) ⊙ (W_up,e·x) )    gate 在前、up 在后（L698 的 chunk 顺序）
         W_·,e[n,k] = f8(q[n,k])·scale_inv[⌊n/128⌋][⌊k/128⌋]（精确值，N2）
shared = W_sd · ( silu(W_sg·x) ⊙ (W_su·x) )                                L651–664, L739
y    = float( Σ_{e∈Top, 按 e 升序} double(w_e)·double(E_e(x))  +  double(σ(w_sgate·x))·double(shared) )   L692–702, L743–745
```

- 中间结果 gate/up/act/down 每步都存为 F32（N4）。
- 求和顺序是**专家 id 升序**，与上游 `expert_hit` 循环加 `index_add_` 的顺序一致，再在最后加上共享专家。
- prefill 采用专家优先的批处理：对每个专家，收集路由到它的 token，一次算完。按 token 看，累加顺序与 decode 相同，因此**逐位一致**。

### 2.8 Final mixer 与 LM head

- `h = GatedResidual_{无 inject}(X)`（M L1592、L1675）。**没有 final norm**。
- `logits = float(Σ_k double(h_k)·double(W_lm[v,k]))`（M L2550）。只对 `logits_indices` 指定的行计算。

### 2.9 每层执行顺序（M L1537–1572、L1600–1675）

```
X = repeat_n(embed(ids))
for i in 0..39:
    if i == 1:  X += PLE(X, ids)                                   # 用加 PLE 之前的 X 计算 query
    x_in, inj = HC_attn(X);  f = DeltaNet(x_in) 或 QSA(x_in);  X += inj ⊗ f
    x_in, inj = HC_mlp(X);   f = MoE(x_in);                     X += inj ⊗ f
h = Mixer(X);  logits = W_lm·h
```

### 2.10 上游实际使用的计算精度（决定 golden 怎么做）

| 位置 | 上游 BF16 部署 | 上游 `dtype=float64` | exact64 补丁（§4.3） | ignis M2 |
|---|---|---|---|---|
| RMSNorm1p（M L92、L95） | FP32 计算，结果转回 BF16 | **FP32** | f64 | double 统计量，F32 输出 |
| GatedRMSNorm（M L113、L118） | FP32，`w` 乘在 BF16 上 | **FP32** | f64 | double |
| DeltaNet 内核（M L286、L411） | FP32 | **FP32** | f64 | double 计算，F32 状态 |
| `A_log.float()`（M L561） | FP32 | **FP32** | f64 | double |
| router softmax（M L719） | FP32，权重转回 BF16 | **FP32** | f64 | double |
| 索引器打分与组平均（M L1345、L1356） | FP32 | **FP32** | f64 | 每 head 点积用 double，排序用 float |
| eager softmax（M L1391） | FP32 | **FP32** | f64 | double |
| RoPE 角度（M L1076、L1084–1090） | FP32 角度，cos/sin 转 BF16 | FP32 | **保持 FP32**（属于模型定义） | FP32 表 |
| PLE 行 | bf16(f8·s) | f64(f8·s) | **bf16(f8·s)**（加载器负责） | bf16(f8·s) |
| 专家权重 | W8A8 动态量化（hub 内核） | — | f64 精确反量化 | double 精确反量化 |
| logits | **BF16** | f64 | f64 | F32 |

`[实测]` 在 tiny 维度上，“原生 f64”与 exact64 的 logits 最大差为 2.71e-5（logits 量级约 5）。

### 2.11 FP8 误差预算 `[推算]`

- **权重**：
  - ignis 精确反量化，误差为 0。
  - HF 的 `Fp8Dequantize` 是 `(q_f32·s_f32).to(dtype)`（F8 L1184–1188），FP32 乘积会有 ≤2⁻²⁴ 的相对舍入；golden 工具改用 f64 精确计算。
  - 反量化到 BF16 时，每个元素还有 ≤2⁻⁹ 的相对误差。
- **W8A8 动态激活量化**（部署路径，M4 再仿真）：
  - E4M3 只有 3 位尾数，就近舍入的单元素相对误差 ≤2⁻⁴，均方根约 2–3%。
  - 每 128 维一个 scale；离群值会压缩小值的有效精度。
  - 对 K=2048 的点积，误差不相干，相对误差大致等于单元素均方根，即每个专家输出约 **2–3%**。
  - 叠加到 logits 上预计在 **0.1–1** 的量级。
  - 所以 M2 的精确参考**不能**在紧阈值下验证 W8A8 内核。M4 需要先固定内核的 act-quant 规则（scale 是否取整到 UE8M0、amax 的下限等），再加入仿真模式。

---

## 3. 架构与 C++ 接口

### 3.1 分层

```
runtime/Generator ──> CausalLM（接口） <── LlamaFamilyModel（M0，数值不变）
                               ^
                               └──── Qwen4Model（M2）── Qwen4Weights（M1）、Qwen4StateStore、PagedKvCache
Backend（M0 的 op + gemm_block_fp8 + qwen4_ops()） ──> Qwen4Ops（扩展接口）
CpuRefBackend ──> CpuRefQwen4Ops（M2）        M3：CudaBackend ──> CudaQwen4Ops
```

- 模型代码**从不直接读写状态、KV 或激活的内容**，只负责校验、调度 op 和记账。
- 所有数值计算都在 `Backend`/`Qwen4Ops` 里完成。M3 只需替换后端。

### 3.2 `causal_lm.h` 的修改（只增不改，M0 调用方无需改动）

```cpp
// 每个序列固定大小的状态（不随 token 数增长）。由后端无关的 Buffer 承载，簿记放在主机侧。
class SequenceStateStore {
 public:
  virtual ~SequenceStateStore() = default;
  virtual int32_t num_slots() const noexcept = 0;
  virtual size_t bytes() const noexcept = 0;
  virtual Result<int32_t> acquire() = 0;            // LIFO 空闲表；返回的 slot 已重置为 0 token；没有空闲时返回 kResourceExhausted
  virtual Status release(int32_t slot) = 0;         // 未 acquire 或重复释放 → kInvalidArgument；IGNIS_DEBUG_POISON 时填 NaN
  virtual Status reset(int32_t slot) = 0;           // 已 acquire 的 slot 回到 0 token，并清除 poisoned 标记
  virtual int64_t tokens(int32_t slot) const noexcept = 0;   // 已吸收的 token 数；未 acquire 时为 -1
  virtual bool poisoned(int32_t slot) const noexcept = 0;
  virtual const void* owner() const noexcept = 0;   // 创建者（模型）的身份；forward 拒绝其他模型的 store
};

struct ForwardBatch {
  TensorView token_ids;          // I32 [T]
  AttentionMetadata attn;
  TensorView logits_indices;     // I32 [L]
  SequenceStateStore* state = nullptr;   // M2：混合模型必填；无状态模型必须为 nullptr
  TensorView state_slots;                // I32 [B]，与 attn 中的序列一一对应
};

class CausalLM {
 public:
  // ……M0 原有成员不变……
  virtual KvCacheConfig kv_cache_config(int32_t num_blocks, int32_t block_size) const noexcept;  // 默认实现同 M0
  virtual int32_t kv_block_multiple() const noexcept { return 1; }   // Qwen4 返回 indexer_compress_ratio（4）
  virtual Result<std::unique_ptr<SequenceStateStore>> create_state_store(int32_t num_slots,
                                                                          Allocator& alloc) const {
    return std::unique_ptr<SequenceStateStore>{};   // 无状态模型
  }
};
```

- `LlamaFamilyModel::kv_cache_config` 改成 `override`，签名不变。
- `LlamaFamilyModel` 遇到 `batch.state != nullptr` 时返回 `kInvalidArgument`。
- `ModelArch::kQwen4` 追加在枚举末尾。`LlamaFamilyModel::load` 遇到它返回 `kInvalidArgument`。
- Qwen4 的 `config()` 返回一个**适配视图**：
  - `vocab/hidden/num_layers/heads/kv/head_dim/max_pos/eps/theta` 取自 text config；
  - `intermediate_size` 用 `moe_intermediate_size`，以通过 M0 的 `validate()`；
  - `qk_norm=true`，`tie=false`；
  - `eos_token_ids` 来自 `generation_config.json` 的 `eos_token_id`（int 或 list），没有这个文件时用 text config 的 EOS。

### 3.3 `backend.h` 的增量与 `qwen4_ops.h`

backend 头文件**不依赖** `models/` 下的头文件，所以使用 POD 视图类型：

```cpp
// backend.h（新增内容）
struct Fp8BlockWeightView { TensorView q; TensorView scale_inv; int32_t block_n = 128, block_k = 128; };
struct Fp8RowTableView { std::span<const TensorView> shards; int64_t rows_per_shard = 0, num_rows = 0, dim = 0;
                         float scale = 1.f; };      // 行值 = bf16_round(f8(q)·scale)
class Qwen4Ops;
// a F32 [M,K] 行跨步；w.q F8E4M3 [N,K] 连续；scale_inv F32 [ceil(N/bn), ceil(K/bk)]；out F32 [M,N]。
// out[m,n] = float( Σ_{k 升序} double(a[m,k]) · (double(f8(q[n,k])) · double(scale_inv[n/bn][k/bk])) )
virtual Status gemm_block_fp8(const TensorView& a, const Fp8BlockWeightView& w, const TensorView& out) = 0;
virtual Qwen4Ops* qwen4_ops() noexcept { return nullptr; }
```

```cpp
// include/ignis/backend/qwen4_ops.h
namespace ignis {
enum class Qwen4GateAct : uint8_t { kSigmoid, kSilu };

// 有状态 op 统一的约定：
// - meta 中的 query_start_loc、seq_lens 给出 ctx_b = seq_lens[b] − q_len_b；slots 为 I32 [B]。
// - 状态张量的第 0 维都是 slot。
// - 环形缓冲中，绝对时刻 τ 存在 τ mod depth 处：先读出全部所需历史，再写入本 batch 最后 min(depth, q_len) 个值。
// - op 只修改 slots 中列出的行。
class Qwen4Ops {
 public:
  virtual ~Qwen4Ops() = default;
  virtual size_t workspace_bytes(int32_t max_tokens, int32_t max_seq_len) const noexcept = 0;  // 包含每个线程的部分

  // 超连接 §2.3 ---------------------------------------------------------------
  virtual Status hc_expand(const TensorView& e /*F32[T,H]*/, const TensorView& X /*F32[T,nH]*/) = 0;
  // inject 为 !defined() 表示 final mixer，此时 inj 也必须为 !defined()。work: F32 [T, nH + R + nH]
  virtual Status hc_pre(const TensorView& X, const TensorView& hc_norm, const TensorView& down,
                        const TensorView& up, const TensorView& inject, float eps, const TensorView& work,
                        const TensorView& x_in /*F32[T,H]*/, const TensorView& inj /*F32[T,n]*/) = 0;
  virtual Status hc_post(const TensorView& f /*F32[T,H]*/, const TensorView& inj, const TensorView& X) = 0;

  // PLE §2.4 ------------------------------------------------------------------
  // 读写 ctx_state I32 [S, ngram−1]（reset 时为 EOS）；输出 rows I64 [T,16] 和 emb F32 [T,2048]
  virtual Status ple_embed(const TensorView& ids, const AttentionMetadata& meta, const TensorView& slots,
                           const TensorView& ctx_state, int32_t eos, const TensorView& multipliers,
                           const TensorView& head_sizes, const TensorView& head_offsets,
                           const Fp8RowTableView& table, const TensorView& rows, const TensorView& emb) = 0;
  // key_raw = W_key·e [T,nH]，val [T,H]；把 PLE 结果原地加到 X 上；conv_state F32 [S, 9, nH]（环形）
  virtual Status ple_gate_conv_add(const TensorView& key_raw, const TensorView& val, const TensorView& norm_key,
                                   const TensorView& norm_query, const TensorView& norm_conv,
                                   const TensorView& conv_w, int32_t dilation, float eps,
                                   const AttentionMetadata& meta, const TensorView& slots,
                                   const TensorView& conv_state, const TensorView& work, const TensorView& X) = 0;

  // 通用的因果深度卷积加 SiLU（DeltaNet：d=1，depth=3）--------------------------------
  // x F32 [T,C]（卷积前）；w {BF16,F32} [C,1,K]；state F32 [S, (K−1)·d, C]；out F32 [T,C] = silu(conv)
  virtual Status causal_conv_silu(const TensorView& x, const TensorView& w, int32_t dilation,
                                  const AttentionMetadata& meta, const TensorView& slots,
                                  const TensorView& state, const TensorView& out) = 0;

  // DeltaNet §2.5 -------------------------------------------------------------
  // q,k 为 [T,Hk,Dk] 的跨步视图（l2 归一化之前）；v [T,Hv,Dv]；b,a F32 [T,Hv]；S F32 [S,Hv,Dk,Dv]；o F32 [T,Hv,Dv]
  virtual Status gated_delta_rule(const TensorView& q, const TensorView& k, const TensorView& v,
                                  const TensorView& b, const TensorView& a, const TensorView& A_log,
                                  const TensorView& dt_bias, const AttentionMetadata& meta,
                                  const TensorView& slots, const TensorView& S, const TensorView& o) = 0;
  virtual Status gated_rmsnorm(const TensorView& o, const TensorView& z, const TensorView& w, float eps,
                               Qwen4GateAct act, const TensorView& y) = 0;

  // QSA §2.6 ------------------------------------------------------------------
  // qg F32 [T, Hq·2D]（按 head 交错）；k_raw/v F32 [T, Hkv·D]；cos/sin F32 [max_pos, r/2]；
  // 把归一化并旋转后的 k 和原始 v 写到 slot_mapping 指定位置；q_out F32 [T,Hq,D]
  virtual Status qsa_prepare(const TensorView& qg, const TensorView& k_raw, const TensorView& v,
                             const TensorView& q_norm, const TensorView& k_norm, float eps,
                             const TensorView& cos, const TensorView& sin, const AttentionMetadata& meta,
                             const TensorView& q_out, const TensorView& k_cache, const TensorView& v_cache) = 0;
  // iqk F32 [T,(ni+1)·Di]；输出 iq F32 [T,ni,Di]；tail F32 [S, G, Di]（环形）；
  // idx_cache F32 [NB, BS/G, Di]：本 batch 内完整的每个组 j 写入一次
  virtual Status indexer_prepare(const TensorView& iqk, const TensorView& q_ln, const TensorView& k_ln,
                                 float eps, const TensorView& cos, const TensorView& sin,
                                 const AttentionMetadata& meta, const TensorView& slots,
                                 const TensorView& tail, const TensorView& iq, const TensorView& idx_cache) = 0;
  // sel I32 [T, B + G − 1]（token 位置升序，不足补 −1）；count I32 [T]
  virtual Status indexer_select(const TensorView& iq, const TensorView& idx_cache, const AttentionMetadata& meta,
                                int32_t budget, int32_t group, const TensorView& work,
                                const TensorView& sel, const TensorView& count) = 0;
  // out F32 [T, Hq·D] = (Σ_{p∈sel} softmax_double(q·k_p·scale)·v_p) ⊙ σ(gate)；gate 是 qg 的跨步视图
  virtual Status indexed_attention(const TensorView& q, const TensorView& k_cache, const TensorView& v_cache,
                                   const AttentionMetadata& meta, const TensorView& sel, const TensorView& count,
                                   float scale, const TensorView& gate, const TensorView& work,
                                   const TensorView& out) = 0;

  // MoE §2.7 ------------------------------------------------------------------
  virtual Status moe_route(const TensorView& logits /*F32[T,E]*/, int32_t top_k, bool renormalize,
                           const TensorView& ids /*I32[T,k]*/, const TensorView& weights /*F32[T,k]*/) = 0;
  virtual Status moe_experts_fp8(const TensorView& x, const TensorView& ids, const TensorView& weights,
                                 std::span<const Fp8BlockWeightView> gate, std::span<const Fp8BlockWeightView> up,
                                 std::span<const Fp8BlockWeightView> down, const TensorView& shared_out,
                                 const TensorView& shared_gate_logit, const TensorView& work,
                                 const TensorView& y) = 0;
};
}  // namespace ignis
```

所有 op 都遵循 M0 的规则：
- 校验 device、dtype、shape、步长和别名，非法时返回 `kInvalidArgument`；
- 不分配内存；
- 输出不能与输入重叠，除非接口明确说明可以原地操作（`hc_post`、`ple_gate_conv_add` 原地更新 X）。

### 3.4 `PagedKvCache` 扩展

```cpp
struct KvCacheConfig {
  int32_t num_layers = 0, num_blocks = 0, block_size = 16, num_kv_heads = 0, head_dim = 0;
  DType dtype = DType::kF32;
  int32_t index_dim = 0, index_group = 0;   // M2：两者同时为 0（M0），或同时 > 0 且 block_size % index_group == 0
};
TensorView index_k(int32_t layer) const;    // F32 [NB, BS/index_group, index_dim]
```

- 存储布局：先放 M0 原有的 `[L][2][NB][BS][Hkv][D]`，再**追加** `[L][NB][BS/G][Di]`。M0 的布局和 `bytes()` 在 index_dim=0 时不变。
- Qwen4 的配置：`num_layers=10`（第 i 层 QSA 对应 KV 第 ⌊i/4⌋ 层），Hkv=2，D=256，index_dim=128，index_group=4。
- 组 j 存在 token 4j 所在的块中：`block_tables[b][4j/BS]`，组内槽位为 `(4j mod BS)/4`。
- **组的有效性规则**：组 j 有效当且仅当 token 4j+3 的 slot 有效。这样复用 M0 的 `slot_state_`，不需要额外标志。

### 3.5 `Qwen4StateStore`：布局、字节数与不变量

```cpp
class Qwen4StateStore final : public SequenceStateStore {
 public:
  static Result<std::unique_ptr<Qwen4StateStore>> create(const Qwen4TextConfig&, int32_t num_slots,
                                                         const void* owner, Allocator&);
  TensorView delta_S(int32_t linear_ordinal) const;     // F32 [S, Hv, Dk, Dv]
  TensorView delta_conv(int32_t linear_ordinal) const;  // F32 [S, K−1, conv_dim]  环形，τ mod 3
  TensorView ple_ctx(int32_t ple_ordinal) const;        // I32 [S, ngram−1]         环形，τ mod 2，reset 为 EOS
  TensorView ple_conv(int32_t ple_ordinal) const;       // F32 [S, (K−1)·d, nH]     环形，τ mod 9
  TensorView index_tail(int32_t qsa_ordinal) const;     // F32 [S, G, Di]           环形，τ mod 4
  // 簿记在主机侧：tokens_[S]、acquired_[S]、poisoned_[S]、free list（全部在 create 时分配）
};
```

- 一个 Buffer 按 `[状态类别][层序号][slot]` 排列，同一层所有 slot 的数据连续存放，方便 M3 合并访问。
- 环形缓冲以 ctx_b 为基准，ctx_b 来自 AttentionMetadata，主机侧已知，所以模型不需要读设备数据。

**真实模型每序列的固定状态（M2 CPU，F32）** `[推算，公式精确]`：

| 项目 | 字节数 |
|---|---:|
| DeltaNet S：30×32×128×128×4 | 62,914,560 |
| DeltaNet 卷积：30×3×8192×4 | 2,949,120 |
| PLE 卷积：9×8192×4 | 294,912 |
| 索引器 tail：10×4×128×4 | 20,480 |
| PLE ctx：2×4 | 8 |
| **合计** | **66,179,080（≈63.11 MiB）** |

**每 token 的增长**：
- KV：10 层 × K、V 两份 × 2 头 × 256 × 4 B = 40,960 B；
- 压缩索引 key：10 × 128 × 4 / 4 = 1,280 B；
- **合计 42,240 B/token**。max_seq_len=4096 时约为 165 MiB。

**M3 预估（BF16 KV）**：21,120 B/token；S 仍用 F32；卷积状态改 BF16 后合计约 61.6 MiB/序列。

**不变量**（各对应 §4 中的测试）：
- **I1**：forward 的前置条件：batch 中的 slot 互不相同、在范围内、已 acquire、未 poisoned，并且 `tokens(slot) == ctx_b`。否则返回 `kFailedPrecondition`（slot 状态问题）或 `kInvalidArgument`（重复或越界）。
- **I2**：所有校验都在第一次修改状态之前完成。校验失败时状态和 KV 完全不变（逐位比对）。
- **I3**：成功时 `tokens += q_len_b`，所有层的状态恰好反映 token `[0, tokens)`。
- **I4**：第一次修改之后如果出错，batch 中所有 slot 标记为 poisoned，之后的 forward 返回 `kFailedPrecondition`，直到 `reset()`。KV 部分沿用 M0 PendingWrites 的 `started` 语义。
- **I5**：`release` 后再 `acquire`（即 recycle），或 `reset`，得到的 slot 与新建 store 的 slot 逐位相同。
- **I6**：压缩组的有效性按 §3.4 的规则判断。
- **I7**：隔离性：forward 只修改 batch 中 slot 对应的行；其它 slot 中预先写入的标记数据（canary）逐位不变。

### 3.6 `Qwen4Model::forward` 流程

```cpp
class Qwen4Model final : public CausalLM {
 public:
  static Result<std::unique_ptr<Qwen4Model>> load(const Qwen4Config&, std::shared_ptr<const WeightStore>,
      Backend&, const RuntimeLimits&, std::vector<int32_t> generation_eos = {},
      Allocator& = CpuAllocator::global());
  static Result<std::unique_ptr<Qwen4Model>> load_from_dir(const std::filesystem::path&, Backend&,
                                                           const RuntimeLimits&);   // 使用 kQwen4WeightFilter
  const Qwen4Config& qwen4_config() const noexcept;
  // CausalLM 的接口 + kv_cache_config / kv_block_multiple / create_state_store 的 override + prefill_kv
};
```

**load 阶段**：
- 要求 `backend.qwen4_ops() != nullptr`。
- 绑定 M1 的 `Qwen4Weights`。
- 校验 PLE 的 I64 缓冲（§2.4.2）。
- 构建 r=64 的 partial RoPE 表。
- 计算 `Qwen4ForwardPlan`，得到 `arena_bytes`。
- 预先算好每层的 `Fp8BlockWeightView[256]` 数组，在 load 时分配。

**forward 阶段**（结构与 M0 的 `forward_impl` 相同）：
1. **校验**：
   - M0 的全部检查；
   - KV 配置必须等于 `kv_cache_config(...)`，且 `block_size % 4 == 0`；
   - state 必须非空且 owner 为本模型；
   - `state_slots` 为 I32 [B]，满足 I1；
   - batch 与 KV、状态之间没有别名。
2. **建立 PendingWrites**：KV slot 标记方式同 M0；同时用 `StateTxn` 守卫在析构时处理 I3/I4。
3. 执行 §2.9 的序列。KV 第 q 层对应模型第 4q+3 层。
4. **logits**：用 `backend.embedding` 按 `logits_indices` 收集 X 的行，做 `hc_pre`（无 inject），再做 `gemm(lm_head)`。`prefill_kv` 跳过这一步。
5. **提交**：KV slot 标记为有效，`tokens += q_len`。

### 3.7 Arena 计划（`src/models/qwen4/forward_plan.{h,cpp}`）

按子层复用 scratch。每 token 需要的 F32 宽度（真实模型）：

| 用途 | 宽度 |
|---|---|
| X | 8192 |
| x_in | 2048 |
| f | 2048 |
| hc work（Xn、a、m、inj） | 8192 + 256 + 8192 + 4 |
| 子层 scratch | max(DeltaNet 28,736；QSA 18,048 + sel 2051；MoE ≈13.6K（含 double 累加器）；PLE 36,864) |

- 合计约 **65,796 个 float/token，约 257 KiB/token**；T=512 时约 128.5 MiB `[推算]`。
- 另加 `Qwen4Ops::workspace_bytes`：每线程的打分和排序缓冲 `(max_seq_len/4)·8 B`，注意力缓冲 `(B+3)·8 B`；MoE 的 token 列表 `[T·k]` I32 和专家计数 `[E]`。
- 再加 logits 行收集所需的 `[L, nH]` 和 `[L, H]`。
- 要求：
  - `arena_bytes() == plan.total_bytes`；
  - 测试断言最坏情况（T=max_num_tokens，L=T）下 `arena.high_water() == plan.total_bytes`；
  - 每次返回时恢复 arena mark（`ArenaScope`）。
- 调用方自行准备 logits 缓冲：真实模型 L=512 时为 508 MiB，golden 测试应按需分批。

### 3.8 CPU 性能：线程、GEMM、FP8 与真实模型预算

**线程池**（`thread_pool.{h,cpp}`）：
- 工作线程在 `CpuRefBackend` 构造时创建，主调线程算作第 0 号 worker。
- `parallel_for(n, FunctionRef<void(int64_t,int64_t)>)` 采用静态均分。
- 同步用 `std::mutex` 加 `std::condition_variable` 加代数计数器，派发时**不分配内存**。`FunctionRef` 是两个指针的非拥有引用，不用 `std::function`。
- **检查 GLIBCXX**：`std::thread` 的构造符号是 `GLIBCXX_3.4.22`。必须在 H100 上用 `objdump -T` 确认 devtoolset 已静态并入（M1 的符号检查会覆盖）；如果不行，改用 `pthread_create`。

**确定性**：
- 每个输出元素由一个线程按固定顺序完成，所以**任何线程数下结果都逐位相同**。
- 切分维度：
  - GEMM 按 N 切；
  - DeltaNet 按 (序列, head) 切，token 在 head 内顺序处理；
  - QSA 按 (token, head) 切；
  - MoE 按专家切，并把每个 token 的累加改成“按专家 id 升序的两阶段”：先并行写入每个 (token, 第几个路由) 的结果，再由单线程按 e 升序合并；
  - PLE 按通道切。

**BF16/F32 GEMM**：
- 单 token 时使用 4–8 行的多累加器；prefill 时用 4 token × 8 行的小块，每个累加器都是独立的 double 顺序和。

**FP8 GEMM/GEMV**：
- 对每个 (n 块, k 块)，先用 256 项的 double LUT 乘以 scale，把 128 个权重解码到栈上的 double 缓冲，再供当前块内所有 token 复用。
- MoE 的专家路径按专家分组，每个专家处理 n_e 个 token。

**真实模型预算** `[推算，需在 PR 中实测替换]`：
- 每 token 计算量 3.32 GMAC：HC 0.34，DeltaNet 1.01，QSA 0.29，MoE 1.15，PLE 0.02，LM head 0.51。
- 假设 12 线程合计约 12–15 GMAC/s：
  - T=64 的 prefill：1.81e11 MAC，约 15 s；
  - T=2304 的 prefill：6.7e12 MAC，约 8–10 min；
  - decode：受带宽限制，每 token 读约 5.2 GiB，约 0.4–0.6 s/token。
- **主机内存**：
  - 权重通过 mmap 映射，长 prompt 会把大部分专家页调入，约 36 GiB 页缓存（可回收）；
  - 匿名内存：KV ≈ 97 MB（2304 token）+ 状态 63 MiB + arena 约 130 MiB + 分词器；
  - **峰值 < 40 GiB**，低于容器的 96 GiB。
  - 运行前用 `/sys/fs/cgroup/memory.max` 读取实际限制。HF golden 进程与 ignis 测试**必须依次运行，不能同时运行**。

### 3.9 Generator、模型工厂与 CLI

**Generator**：
- `Generator::create` 改为调用 `model.kv_cache_config(blocks, bs)`，并检查 `bs % model.kv_block_multiple() == 0`。
- 创建 `state_ = model.create_state_store(1, alloc)`。
- `generate()` 开始时 `acquire()`，Cleanup 中 `release()`。ForwardBatch 中填入 state 和 slot。
- 对无状态模型（M0），行为逐字节不变。

**模型工厂**：
- `model_factory.h` 提供 `load_causal_lm(dir, backend, limits)`，读取 `config.json` 的 `model_type`：
  - `qwen4_moe` 或 `qwen4_moe_text` → `Qwen4Model`；
  - 其它 → `LlamaFamilyModel`。

**CLI**：
- `--synthetic qwen4` 现在也用于生成：调用 `write_tiny_qwen4_model`，max_seq_len 上限 256。
- 新增 `--threads N`（默认取 `sched_getaffinity` 的 CPU 数，上限 16）。
- `--model` 经工厂分派。
- usage 文案同步更新。

### 3.10 M3 可移植性

- 状态和 KV 只通过 `Allocator` 与 TensorView 访问，所有环形索引和 ctx 都在主机侧计算。
- `Qwen4Ops` 的每个方法对应 M3 的一个或一组 kernel。
- M3 用 M2 作为参考，并在 tiny 和真实模型上对拍，阈值由 M3 自定。

---

## 4. 测试、golden 与验收

### 4.1 Ubuntu 24.04 CI（ASan/UBSan/LSan，`-L '^(unit|lint|smoke)$'`，不下载任何东西）

每个组件都对照 `tests/support/qwen4_reference_ops.cpp`（独立手写的朴素 double 循环，不调用生产代码）测试，另外加上专门的边界用例：

| 测试 | 关键用例 |
|---|---|
| `ThreadPool.*` | 1/2/4/7 线程；空区间；递归派发时报错；派发不分配内存 |
| `CpuGemmBlockFp8.*` | 不整齐的 N=200、K=300、bn=bk=128（使用 scale[1][2]）；tiny 的 16×16 块；与 `dequantize_block_fp8_rows` 加 M0 gemm 逐位一致；1 与 4 线程逐位一致 |
| `Qwen4Hc.*` | n=4，H=64，R=16；final mixer 无 inject；/n 的位置；`hc_post` 原地更新 |
| `Qwen4Ple.*` | EOS 规则真值表：EOS 在 t0、t1、t2，连续 EOS，序列开头；**跨 chunk 的 ctx 环**；哈希 uint64 的边界（构造 t=V−1 配最大 m）；负向测试（篡改 m 导致溢出 → `kDataLoss`）；空洞卷积 d=3、深度 9；sign(0)；运算顺序 T3 |
| `Qwen4CausalConv.*` | 深度 3 和 9 的环形索引；q_len < depth、= depth、> depth；与“一次处理全部 token”逐位一致 |
| `Qwen4GatedDelta.*` | value head 到 key head 的映射 ⌊h/2⌋（与 h%Hk 的反例对比）；Sᵀk 与 Sᵀq 的转置；softplus 阈值 20；GatedRMSNorm 用普通 w；逐 token 递推与一次处理逐位一致 |
| `Qwen4Qsa.*` | 按 head 交错的 q/gate；r=8 的 RoPE（tiny）只转前 r 维；GQA ⌊h/2⌋；**稠密区 p≤10 时 Sel(p)={0..p}**；**p=11 是第一个稀疏 query**；**T4：构造 p≡3 (mod 4) 时 p∉Sel(p)**；**T5：分数全为 0 时选组号最小的组**；组 key 用 RoPE_{4j} 和平均后的 RMSNorm1p；组跨 chunk 完成 |
| `Qwen4Moe.*` | 专家 id 升序的累加；归一化；分数并列时选 id 小的；共享专家门；gate/up 的先后顺序 |
| `PagedKvCache.IndexRegion*` | M0 布局逐位不变；index 视图的形状；`bs % G` 的校验 |
| `Qwen4State.*` | I1–I7 的每一条；IGNIS_DEBUG_POISON |
| `Qwen4Tiny.Invariants*` | 见 §4.2 |
| `Qwen4TinyHfGolden.*` | 读取仓库内的 `tiny_hf_golden.safetensors`（§4.3） |
| `ForwardNoAlloc.Qwen4PrefillChunkDecode` | 1 和 4 线程；prefill 13 个 token（跨过稀疏边界）、chunk 3、decode 1；分配次数为 0 |
| `Generator.*` | Qwen4 的贪心和采样；无状态模型行为不变 |
| `smoke.cli_synthetic_qwen4` | `finish=(eos|length)`；`test_cli_qwen4_generate.py`：`--threads 1` 与 `--threads 4` 输出的 id 相同 |

### 4.2 tiny Qwen4 的不变量（全部要求**逐位一致**，比较 logits 和完整状态 Buffer 的 memcmp）

1. 整段 prefill(T=40)、chunked 切分 {[1]×40, [3,5,1,7,13,11], [1,1,38], [12,1×28], [11,1,1,27]}、逐 token decode 三者逐位一致。覆盖 EOS 位于 0/5/6/17/30，以及从稠密到稀疏的过渡。
2. 线程数 1、2、4 逐位一致。
3. 多序列：两条序列交错组成混合 batch（prefill 与 decode 混合）的结果，与各自单独运行逐位一致。I7 的 canary 不变。
4. `reset` 或 recycle 之后重新运行，结果逐位一致（I5）。
5. 校验失败的 batch（slot 重复、ctx 不对、owner 不对）不修改任何状态（I2）。

### 4.3 HF golden 工具（`qwen4_hf_exact.py`、`qwen4_m2_golden.py`）

#### 环境

- 独立 venv：`py310 -m venv --system-site-packages /workdir/venvs/ignis-m2-golden`。torch 2.6.0+cu124 从 py310 继承；py310 本身不被修改。
- `requirements-m2-golden.txt`：

  ```
  transformers @ git+https://github.com/huggingface/transformers.git@cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9
  huggingface-hub>=2.4.0,<3.0
  tokenizers>=0.23.1,<0.24.0
  safetensors>=0.8.0
  regex>=2025.10.22
  accelerate>=1.1.0     # 只有 real-stock 需要
  ```

  **不要**安装 `transformers[torch]`（它会带上 `kernels`）。
- 工具启动时检查：
  - `transformers` 的 direct_url 指向的 commit 等于 cff9901；
  - torch 的版本被记录下来；
  - **`fla`、`causal_conv1d`、`kernels` 都不可 import**。否则 HK L566–576 的优先级会先选外部内核。

#### exact64 补丁集（`apply_exact64()`，基于 AST 改写对应函数的源码，在 M 的命名空间中执行）

1. M L92、L95：RMSNorm 的 `.float()` 改为 f64。
2. M L113、L118：GatedRMSNorm 改为 f64。
3. M L286、L411：两个 delta-rule 内核中的 `torch.float32` 改为 f64。
4. M L561：`A_log.float()`、`a.float()` 改为 f64。
5. M L719：router softmax 的 dtype 改为 f64。
6. M L1345、L1356：索引器的组平均和打分改为 f64。
7. M L1391：eager softmax 改为 f64。
8. M L1104：`select_topk_indices` 固定 `deterministic=True`（T5）。

**RoPE 不打补丁**（见 §2.10）。另外设置 `config._attn_implementation="eager"` 和 `config._experts_implementation="eager"`（D13）。

#### 严格加载器（tiny 与真实模型共用）

- 构造：在 meta 设备上构造 `Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**config["text_config"]))`。
- 名字映射：`model.language_model.X` → `model.X`，`lm_head.weight` 保持不变。
- 每个 checkpoint 文本张量必须**恰好被使用一次**，每个参数和 buffer 必须**恰好被填充一次**，`visual.`、`mtp.` 跳过；否则报错。
- 三个 I64 buffer 必须与 HF 自己算出的值相等。
- BF16 权重转 f64。
- `mlp.experts` 换成 **`LazyFp8Experts`**：
  - 保存 F8 字节加 F32 scale；
  - 每次调用某个专家时，把它的权重用 f64 精确反量化；
  - 其余逻辑逐行复制 M L680–704，只替换取权重的那一行。
- `ngram_embedding` 换成 **`ShardedFp8Rows`**：
  - 用 `np.memmap` 映射各分片的数据区，按行 id 读取；
  - 返回 `bf16(f8·scale)` 后转 f64。

#### 自检（`selftest`，每次生成 golden 之前必须通过）

| 编号 | 内容 | 要求 |
|---|---|---|
| S1 | `LazyFp8Experts` 与使用同一组 f64 反量化权重的原版 `Qwen4MoeTextExperts` | 逐位一致 |
| S2 | tiny 上 chunked、逐 token 与整段 prefill | ≤1e-12 |
| S3 | `qwen4_spec_ref.py`（按本规格独立实现，含 FP32 RoPE）与 exact64 | ≤1e-12；本地实测 1.9e-14 |
| S4 | 原版 f64（只打 T5 补丁）与 exact64 | 记录数值（本地实测 2.7e-5） |

#### 子命令

**`tiny`**（CPU，f64）：
- 先运行 `ignis_cli inspect --synthetic qwen4 --synthetic-dir DIR` 写出夹具。
- 输出 `tests/data/qwen4/tiny_hf_golden.safetensors`（≤512 KiB）和 `.json`。json 记录：transformers commit、torch 版本、夹具每个分片的 sha256、补丁清单的哈希、prompt id。
- 用例：
  - A：T=40，EOS 位于 0/5/6/17/30，保存全部位置的 exact64 logits，以及原版 f64 的 logits；
  - B：T=200，保存最后 16 个位置；
  - C：贪心续写 16 个 token（通过 HF cache），保存每步的 id、logits 和 top1−top2 间隔；
  - 逐层 X（embedding 加 4 层，[5,40,256]）；
  - 每层每 token 的 router top-k；
  - 第 3 层每个 query 的 Sel(p)。
- H100 上重新生成后，与仓库内的文件比对，要求 ≤1e-10，用来发现上游行为漂移。

**`real`**（R1，主 golden；GPU f64，模型全部常驻）：
- **显存** `[推算]`：
  - 稠密 f64：5,650,704,922 B（BF16）× 4 = **21.05 GiB**；
  - 专家 FP8：**30.0 GiB**；
  - 激活（T=2304 的 eager 注意力，f64）约 1–2 GiB；
  - **峰值约 53 GiB，要求空闲显存 ≥ 60 GiB**。
- 主机端：PLE 通过 memmap 访问，checkpoint 页缓存约 36 GiB。
- `--device cpu` 可作为后备，耗时估计 10–30 min。
- 设置 `torch.use_deterministic_algorithms(True)` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。
- prompt：用 `tokenizer-compat/tokenizer.json` 编码（M1 已验证与 ignis 一致），id 写入 json。

  | 编号 | 内容 |
  |---|---|
  | P1 | 英文短句（约 16 token） |
  | P2 | 推理题，由 checkpoint 自带的 jinja 模板直接渲染（不执行远程代码），记录渲染后的文本 |
  | P3 | 中文 |
  | P4 | 组合字符：天城文、越南文、分解形式的 é |
  | P5 | 代码 |
  | P6 | 文本中间直接插入 id 248044（PLE 的 EOS），以及 248046 |
  | P7 | 长度**恰好为 2304** 的确定性程序生成文本（编号句子）。其中 p=2051..2303 共 253 个稀疏 query，最多丢弃 64 个组 |

- 输出：
  - P1–P6：全部位置的 f32 logits；32 步贪心（HF cache）的 id、逐步 logits 和间隔；
  - P1：逐层 X，[41,T,8192] f32；
  - P7：位置 {0..3, 511, 1023, 2047..2051, 最后 64 个} 的完整 logits；全部位置 f64 的 top-20；
  - P7：10 层 × 253 个稀疏 query 的 Sel，以及第 512/513 名之间的分差；
  - 所有 prompt：router 的第 8/9 名 logit 之差。
- 输出目录为 `/workdir/ignis-qwen4-m2-golden.XXXX`（临时目录，结束后由 trap 清理）。

**`real-stock`**（R2，**只报告，不作为门槛**）：
- 使用 `Qwen4MoeForConditionalGeneration.from_pretrained(dtype=bf16, device_map="cuda", quantization_config=FineGrainedFP8Config(dequantize=True))`。
- 专家反量化成 BF16 后约 60 GiB，总显存约 66–68 GiB，要等 R1 进程退出后才能运行。
- 用途：给出 BF16 部署级误差的参考，供 M3/M4 校准阈值。
- 内存行为未实测（§5）。

### 4.4 精度门槛（初始值；第一次 H100 运行后校准，**放宽超过上限需架构签字**）

| 对象 | 门槛 | 上限 |
|---|---|---|
| ignis 内部：prefill、chunked、decode，线程数，batch 与单序列 | **逐位一致** | — |
| tiny：ignis 与 exact64 | logits 最大绝对差 ≤ **5e-5**；逐层 X 相对 L2 ≤ 1e-6；Sel 与 router 集合完全一致 | 1e-4（M0 的值） |
| tiny：ignis 与原版 f64 | ≤ 1.5e-4 | 2e-4 |
| tiny 贪心续写 | id 完全一致（golden 中所有步的间隔都 > 1e-3，否则在该步截断） | — |
| real G1：logits 最大绝对差（R1，每个保存的位置） | ≤ **5e-3** | 1e-2 |
| real G2：logits 余弦 | ≥ 0.99999 | 0.9999 |
| real G3：top-1 / top-5 一致 | 在 HF 间隔 ≥ 1e-2 的位置 100% 一致 | — |
| real G4：P1 逐层 X 的相对 L2 | ≤ 1e-4；报告第一个偏离的层 | 1e-3 |
| real G5：router top-8 集合 | 除第 8/9 名间隔 < 1e-5 的情况外完全一致；这种例外 ≤ 0.1% 的 (层, token) | — |
| real G6：QSA Sel（P7） | 除第 512/513 名分差 < 1e-5·max 的情况外完全一致；报告例外数 | — |
| real G7：32 步贪心 | 在 HF 第一个间隔 < 0.05 的步之前完全一致 | — |
| teacher-forced decode（喂入 HF 的 token） | 每步满足 G1–G3 | — |
| R2（BF16 原版） | 只报告：余弦、top-1 一致率、KL。预期余弦 ≥0.999，top-1 ≥95% `[推算]` | — |

### 4.5 `scripts/run_m2_acceptance.sh`

**用途**：M2 验收。

**资源** `[推算]`：
- CPU：12 线程约 25–40 min；
- 主机内存峰值 < 45 GiB；
- GPU：R1 阶段约 53 GiB，占用 5–10 min；R2 可选，约 68 GiB；
- 磁盘：golden 约 1 GiB，放在临时目录。

**停止方式**：Ctrl-C。trap 会清理临时目录；GPU 显存在 Python 进程退出时释放。不启动任何后台服务。

步骤：

1. **前置检查**，任何一项不满足就退出（非 0 状态码），**不会结束任何进程**：
   - 打印 `git rev-parse HEAD`、`git status --short`、hostname、`nproc`、cgroup 的 `memory.max` 与 `cpu.max`、`free -g`；
   - 要求 `memory.max ≥ 64 GiB`；
   - `nvidia-smi --query-gpu=name,memory.used,memory.total` 与 `--query-compute-apps`：如果有其它进程占用超过 2 GiB，或空闲显存 < 60 GiB，打印占用者并退出。
2. **定位 checkpoint**：按 M1 的方式查找 `IGNIS_QWEN4_DIR`。默认是 `/workdir/models/Qwen4-35B-A3B-FP8`，不下载。
3. **检查 golden 环境**：`IGNIS_M2_PY` 默认 `/workdir/venvs/ignis-m2-golden/bin/python`，检查 commit、版本和被禁止的包。venv 不存在时提示运行 `scripts/setup_m2_golden_env.sh`（需单独授权），不会自动创建。
4. **编译和单测**：
   - `cmake --preset linux-cpu-debug-nosan && build && ctest`；
   - `linux-cpu-release` 预设。
5. **生成 golden**：
   - 用 release 版 CLI 写出 tiny 夹具；
   - `python -m ignis_tools.qwen4_m2_golden selftest && tiny --check-committed && real --device cuda`；
   - 设置 `IGNIS_M2_STOCK=1` 时再跑 `real-stock`。
6. **运行验收**：
   - `ctest --preset m2-acceptance --output-junit build/linux-cpu-release/m2-acceptance.xml`；
   - 用 M1 的 `check_junit` 检查 0 失败、0 跳过，并且必须包含以下测试：
     - `Qwen4TinyHfGolden.ExactAndStock`
     - `Qwen4TinyHfGolden.GreedyContinuation`
     - `Qwen4RealGolden.PrefillLogitsP1toP6`
     - `Qwen4RealGolden.LayerwiseP1`
     - `Qwen4RealGolden.SparseLongP7`
     - `Qwen4RealGolden.TeacherForcedDecode`
     - `Qwen4RealGolden.GreedyContinuation`
     - `Qwen4RealGolden.ChunkedEqualsPrefillP1`
     - `ForwardNoAlloc.Qwen4PrefillChunkDecode`
     - `smoke.cli_generate_qwen4_real`
7. **CLI 冒烟**：`ignis_cli --model $IGNIS_QWEN4_DIR --prompt "The capital of France is" --max-new-tokens 16 --threads 12 --print-ids`。记录 prefill_ms 和 decode tok/s，并用 Python `resource.getrusage` 记录峰值 RSS。
8. **回归**：重跑 M0 验收（`m0-acceptance`）和 M1 验收中的测试子集；检查 GLIBC/GLIBCXX 符号（M1 的逻辑，包含线程池引入的符号）。
9. **报告**：写出 `build/linux-cpu-release/m2-report.json`，包括退出码、已运行阶段的实测值和耗时、峰值内存与显存、R2 的数值（如果运行了）。用例失败时也记录已产出的指标和首个偏离的层。

### 4.6 独立审查清单（8 条）

1. **与上游一致**：
   - §2 的每条公式都引用了 `cff9901` 的行号，代码里没有凭记忆写的常量；
   - 陷阱 T1–T5 和 D2/D4/D5/D6/D8 都有对应的专门测试；
   - `ARCHITECTURE.md` 已同步更新。
2. **数值约定**：
   - 舍入点与 N1–N4 一致；
   - `-ffp-contract=off`，没有 fast-math；SIMD 只在独立输出之间使用；
   - RoPE 角度用 FP32，宽度为 r；
   - PLE 行用 bf16 舍入；
   - 哈希用 uint64，并有加载时的范围校验和负向测试。
3. **状态正确**：
   - I1–I7 逐条有测试；
   - 环形缓冲以 ctx 为基准，先读后写；
   - 压缩组的有效性按 §3.4 推导；
   - poison 和 reset 的语义正确；
   - 多序列 canary 不变。
4. **逐位不变量**：prefill、chunked、decode 逐位一致；1、2、4 线程逐位一致；batch 与单序列一致；包括 tiny 和真实 P1 的 chunked 用例。
5. **零分配与 arena**：
   - `ForwardNoAlloc` 覆盖 Qwen4 的 1 线程和 4 线程；
   - `high_water` 等于计划值；
   - forward 中没有 `std::function`、`std::vector` 的增长、`Result<std::string>` 之类的分配；
   - 线程池派发不分配内存。
6. **M0/M1 不回退，ABI 安全**：
   - M0 的 golden 和验收全部通过，Llama 路径数值逐位不变；
   - 枚举只在末尾追加；接口只增加；
   - M2 扩展了 `ForwardBatch`、`KvCacheConfig`、`PagedKvCache` 和 `CpuRefBackend` 的布局。用 M0/M1 头文件编译的调用方需要用 M2 头文件重新编译；
   - include/src 中没有 `throw`，`core/` 中没有 CUDA 头文件；
   - GLIBC ≤ 2.17、GLIBCXX ≤ 3.4.19（包括 `std::thread`）；
   - `check_forbidden_features.sh` 通过。
7. **golden 工具可信**：
   - venv 隔离，py310 未被改动；
   - commit 已校验，被禁止的包不存在；
   - 打了 T5 的确定性补丁；
   - 加载器的严格计数通过；
   - S1–S4 通过；
   - 来源 JSON 完整，仓库内的 tiny golden 能在 H100 上复现（≤1e-10）。
8. **证据完整**：
   - CI 中 ASan/UBSan/LSan 全绿；
   - H100 上 Debug 编译 0 警告（`-Werror`），`m2-acceptance` 0 跳过；
   - `m2-report.json` 包含实测门槛值、耗时、峰值 RSS 和显存；
   - 记录首个偏离的层；
   - PR 中写明 revision、主机、预设和命令；
   - 所有 `[推算]` 都已用实测值替换或明确标注。

---

## 5. 未确认事项与风险

- **H100 上的组合未实测**：torch 2.6.0+cu124 配合 `cff9901` 运行 qwen4_moe 的建模代码，本地只在 torch 2.15.0+cpu 上验证过。M1 在 H100 上只用到 transformers 的 FP8 和分词部分。`selftest` 会在第一时间暴露问题。
- **R2 的加载行为**：`from_pretrained` 对 `_no_placement_params`（PLE 表）的处理方式（M L1005–1008），以及 BF16 专家约 60 GiB 时的显存峰值，都没有实测。R2 只作报告，失败不影响验收。
- **所有性能、内存、显存数字都是 `[推算]`**，必须在 PR 中替换为实测值。如果 12 线程的实际吞吐低于 6 GMAC/s，P7 改为只跑 prefill 加 4 步 decode，并在报告中说明。
- 真实模型上 router 和 QSA 边界的**近似并列**频率未知，由 G5/G6 统计后再定。
- `std::thread` 的 GLIBCXX 符号是否满足要求，要以 H100 上的 `objdump -T` 结果为准。
- M1 §6 遗留问题的回应：
  - “能否在 CPU 上用 f64 加载 FP8 checkpoint”：在 HF 的 `from_pretrained` 路径上**不可行**（Q8 会自动反量化到 BF16，并且有 FP32 孤岛），改用 §4.3 的手写加载器加 exact64，已在本地验证；
  - 推算值仍要在 M3 实测；
  - 5e-3 的初始门槛已经纳入 §4.4 的校准机制；
  - M2 不依赖 SGLang。

---

## 附录 A：本次本地验证记录 `[实测]`

**环境**：
- 4 CPU，cgroup 内存 6 GiB；
- 临时 venv：torch 2.15.0+cpu，numpy，safetensors；
- `pip install -e transformers@cff9901`（5.26.0.dev0），huggingface_hub 2.6.0，tokenizers 0.23.3。

**模型**：与 ignis tiny 夹具同维度（H=64，4 层 [lin,lin,lin,full]，PLE 在第 1 层，索引器 B=8、G=4，V=320，EOS=319）。参数为 `randn` 乘以 0.3（矩阵）或 0.1（向量），`A_log` 保持 HF 初始化。

脚本在 `/tmp/m2exp/`：`tiny_hf.py`、`exact64.py`、`spec_ref.py`、`check1.py`–`check5.py`。

| 检查 | 结果 |
|---|---|
| HF 原版“f64”：chunked/decode 与整段 prefill | 2.0e-5 至 4.1e-5（FP32 孤岛导致） |
| exact64：chunked 或 decode 与整段 prefill（5 种切分） | ≤ 2.3e-14 |
| 原版 f64 与 exact64 | 2.71e-5（max\|logit\| ≈ 4.8） |
| 按规格独立实现（FP32 RoPE）与 exact64，两组随机种子 | 1.47e-14、1.94e-14 |
| 稀疏区不注意到自身（T=64，53 个稀疏 query） | p ∈ {19, 31, 35, 39, 43, 47, 51, 59, 63} |
| 确定性 top-k 与 `torch.topk`（3 个种子） | 1.03、0、2.06；边界并列 3/192 |
| 真实 PLE 乘子的上界 | 最大乘积为 2⁶³ 的 0.638 倍（63 位）；全部 ≤ 2·hb+1 |
| `grouped_mm` 在 f64 下 | `RuntimeError: Expected mat_a to be Float32, BFloat16 or Float16` |

## 附录 B：上游文件

- [modeling_qwen4_moe.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
- [configuration_qwen4_moe.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py)
- [cache_utils.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/cache_utils.py)
- [masking_utils.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/masking_utils.py)
- [finegrained_fp8.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/integrations/finegrained_fp8.py)
- [quantizer_finegrained_fp8.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/quantizers/quantizer_finegrained_fp8.py)
- [hub_kernels.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/integrations/hub_kernels.py)
- [integrations/moe.py](https://github.com/huggingface/transformers/blob/cff9901bbfb566efe5ff4aee9953f4ae8ce5e8a9/src/transformers/integrations/moe.py)
