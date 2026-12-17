# MoE 分层运行时：`moe-tiering-exclusive` 相对 `origin/main` 的变更总结

本文档面向没有上下文的接手者，说明本分支相对 `origin/main` 改了哪些文件、每个改动做什么、为什么。

- **范围**：`git diff origin/main..HEAD`，共 41 条 commit、19 个文件、+5501 / -703 行。
- **文件性质**：19 个文件全部是**修改**，本分支没有新增源文件（本文档除外）。
- **口径**：只写从代码 diff 与 commit message 里能读出来的事实。源码注释里记录了不少实测数字，本文档**不引用**任何性能结论，因为这些数字不是本次整理时实测的。
- `llama.cpp/build` 是编译产物目录，不在范围内。

---

## 1. 架构变化一句话

存储模型从「三层（显存 banks / 锁页主机内存 / SSD ngram）」改为**四级**：

| 级别 | 物理位置 | 说明 |
|---|---|---|
| L1 | 显存（`auto_resident`，旧名 banks） | 排他式下是这些专家的**唯一副本** |
| L2 | 主机内存，锁页（`cudaMallocHost`） | 写回（DMA D2H）只能落锁页 |
| L3 | 主机内存，可换页（普通 `malloc`） | 没有 device address，换入要走 box 路径 |
| L4 | GGUF 模型文件 | 不占内存，按需读入 |

核心语义变化：

1. **排他式（exclusive）**：一个专家在 L1 / L2 / L3 里只存一份。淘汰 L1 的专家必须先把它 DMA 写回 L2 的空位。
2. **所有层的专家都走 host 按热度分层**，「整层常驻显存」的机制被删除（MTP / draft 层是唯一例外，见下）。
3. **prefill 不再释放 L1**：L1 里的专家由 staging ring 做 device-to-device 拷贝，只有 miss 才走 PCIe。
4. **MTP（draft）层的专家常驻显存**，不进 host 分层，也不抢主模型的 L1 slot。
5. 加载期就按 L1 预算把一部分专家**留在 L4**（不读进内存），运行时由 `prefill_l1` / `l4_upload` / box worker 按需读入。

---

## 2. 逐文件说明

### 2.1 `README.md`

- 开头概述从「三层存放」改为「四级存放（L1 显存 banks / L2 锁页 / L3 可换页 / L4 GGUF 文件）」。
- 设计原则第 5 条改写为「一个专家只存一份，L1 是唯一副本，淘汰必须先 DMA 写回 L2 预留空位；内存装不下的冷专家留在 L4」。
- 硬件要求段落区分 L2（硬约束、不可换页）、L3（普通可换页内存）、L4（不占内存）。
- 「三个关键改动」改写：L2 必须真锁页且 L3 有意保持 pageable（register 会和 `cudaMallocHost` 抢驱动锁页配额）；L1 是唯一副本、淘汰走 DMA 引擎。

### 2.2 `llama.cpp/common/arg.cpp`（命令行参数）

- `-ncmoe / --n-cpu-moe` **废弃**：不再设置 `tensor_buft_overrides`，只打 WARN（按层决定 placement 的机制已删除）。
- 新增 `--moe-vram-mib`（L1 硬上限），旧名 `--moe-cache-mib` / `--moe-cache-mib-max` 保留为 deprecated alias 并打 WARN。
- `--moe-cache-mib-margin` 改名 `--moe-vram-mib-margin`，旧名保留为 deprecated alias。
- 新增 `--moe-pin-ram-mib`（L2 锁页预算，每层均分，前 N 个专家进 arena、其余进 pageable 段），旧名 `--moe-pin-mib` 为 deprecated alias。
- 新增 `--moe-pageable-ram-mib`（L3 预算，按需增长、超预算淘汰最早降级的专家），默认 0 = L3 禁用。
- 四个参数各自带 `set_env`（`LLAMA_ARG_MOE_VRAM_MIB`、`LLAMA_ARG_MOE_PIN_RAM_MIB` 等）。

### 2.3 `llama.cpp/common/common.h` / `common.cpp`

- `common_params` 新增 `moe_pin_size`、`moe_pageable_size`；`moe_cache_size` / `moe_cache_margin` 的注释改为「常驻显存的 MoE 专家（auto_resident，L1）」语义。
- `common_model_params_to_llama()` 把这四个字段透传给 `llama_model_params`（加载期必须已知）。

### 2.4 `llama.cpp/include/llama.h`

- `llama_model_params` 新增 `moe_pin_size`、`moe_cache_size`、`moe_pageable_size`、`moe_cache_margin` 四个字段，注释说明加载期为什么需要它们（loader 靠它们决定哪些专家不进 host、L1 预排要扣 margin）。
- `llama_context_params` 里两个既有字段的注释改为 auto_resident / L1 语义。

### 2.5 `llama.cpp/src/llama-cparams.h`

- 仅注释更新：`moe_cache_size` / `moe_cache_margin` 从「banks」改为「auto_resident（L1）」。

### 2.6 `llama.cpp/ggml/include/ggml.h`

- `ggml_moe_fetch_state_size()` 每行 state 增加 6 个 I32，用来放 box 路径参数（box 的 device 地址、staging 地址表、容量 / flags、层号）。原因写在注释里：`op_params` 只有 16 个 I32 且已被 CPU help 占用，装不下 64 位地址。

### 2.7 `llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu`

- `cudaMallocHost` 失败时的 abort 文案更新：给出两条保持模型完整的出路（`--moe-pageable-ram-mib`、`--moe-vram-mib`）。
- `ggml_backend_cuda_get_tensor_async` 在拷贝前先 `ggml_cuda_set_device`：写回由 scheduler 的 copy 回调线程发起，不设 device 会 `invalid argument`。
- 新增 `ggml_backend_cuda_device_event_query`（非阻塞 event 查询，`cudaErrorNotReady` → false），经 proc address `"ggml_backend_event_query"` 暴露。
- 新增 `ggml_backend_cuda_shares_context`（判断两个 backend 是否共享同一个 cuda context，沿 `shared_ctx` 走到根比较），经 `"ggml_backend_shares_context"` 暴露。

### 2.8 `llama.cpp/ggml/src/ggml-cuda/moe-fetch.cu`

- **box 路径**：plan kernel 查该层的 per-expert device 地址表（`desc[14]`）。表项为 0 的专家（L3 pageable / L4）不能被 copy kernel 零拷贝读，必须交给 CPU worker 搬进 staging，GPU 自旋等 ack。miss 条目用负索引 `-(1 + box_j)` 表示 staging slot。
- box 参数（box 地址、staging 地址表、容量 | force_box、层号）放在 state row 尾部，由 `moe_fetch_boxp()` 定位；`dev_jobs` 与 CPU help 共用，两条路径互斥。
- 新增 device 全局计数器 `g_box_seq` 作为 bell 序号：per-layer 的 `dev_jobs[1]` 从 0 开始，会和上一层留下的 ack 撞号。
- 原来的独立 `k_moe_box_wait` kernel **并入** `k_moe_fetch_copy`（每层少一次 launch），保留 2 秒 TDR 保护与 `__nanosleep` 退避。
- copy kernel 的源地址从 `base + e*size` 算术改为查表（`moe_fetch_src`：非负索引查 per-expert 表，负索引查 staging 静态表），因为 host 侧专家不再连续。
- 新增 GPU 侧计时累加器（单个 fetch op、整层 MoE），用 `%globaltimer` 采集以支持 CUDA graph；`GGML_MOE_FETCH_GPUPROF` 开启。导出 `ggml_cuda_moe_fetch_gpu_stats()` 供 host 在 capture 之外读取。
- `getenv` 全部提到 `static`（每层每 token 都走，遍历环境变量有固定开销）；新增 `GGML_MOE_FETCH_PROF` 打印 CPU 侧平均耗时。

### 2.9 `llama.cpp/src/llama-graph.cpp` / `llama-graph.h`

- 新增 `llama_moe_backend_in_sched()`：在本 scheduler 里找同 device 的 backend 实例（MTP draft 的 sched 是另一批 backend 实例，按指针传会 assert）。
- `build_lora_mm_id()` 增加 `il` 参数。排他式下（`host_layout_identity(il)` 为假）把这条 MoE op **显式钉在 GPU backend**；钉不住或没有 GPU backend 支持就 `GGML_ABORT`。原因：scheduler 不会拦住这件事，小 batch 不触发 CUDA offload，整层会被丢给 CPU 用 `src0->data + e*nb[2]` 读 host 张量，而排他式下这个算术既读错专家也越界。
- `build_moe_cache_slots()`：专家不在 host 的层（MTP / draft / 常驻层）与 ident 层早退，交给 `ggml_mul_mat_id` 直接读张量；slot map 的 backend 在本 sched 找不到同 device 实例时 fail loud（不再把 `nullptr` 交给 scheduler 猜）。
- `LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK` 的读取提为文件级函数 `llama_moe_slotmap_max_tok()`，`build_moe_cache_slots` 与 `build_moe_ffn`（判断是否算 prefill）共用同一个阈值。

### 2.10 `llama.cpp/src/llama-model-loader.cpp` / `.h`

- 删除 `LLAMA_MOE_PRIVATE_EXPERTS` 的功能，改为检测到就 WARN（它和 `-ncmoe` 是「按层决定 placement」的同一个毛病的两个实例）。
- `llama_moe_expert_tensor()` 改为 `llama_moe_expert_layer()`（返回层号，-1 = 非专家张量）。
- 新增 `llama_moe_mtp_experts_in_vram()`：MTP 层专家常驻显存（零 PCIe）；`LLAMA_MOE_RESIDENT_LAYERS=N` 让前 N 个 MoE 层常驻；`LLAMA_MOE_MTP_HOST=1` 恢复 host 零拷贝（仅 A/B 对照）。
- `ctx_key` 增加 `moe_shard`（层号），专家张量每层独占一个 context；比较器先比 buft 名再比层号，预算 = 0 时遍历顺序与改动前一致。
- `create_tensor()`：专家张量改走 `llama_moe_expert_host_buffer_type()`；MTP / 常驻层的专家保持 `moe_shard = -1` 落普通 buft，并把字节数累计到 `moe_mtp_vram_bytes`（要从 L1 预算里扣）。
- `load_all_data()`：**无论**该层有没有分配 host slot 都登记 GGUF 文件偏移（排他式的 L4 读入与对账需要）；有 slot 的张量按专家逐个读进各自 slot，slot 指针为 `nullptr` 的专家不读进内存（留在 L4）。
- loader 新增成员：`moe_pin_bytes`、`moe_cache_bytes`、`moe_mtp_vram_bytes`、`moe_cache_margin`。

### 2.11 `llama.cpp/src/llama-model.cpp`

- `load_tensors()` 开头扫描 `ctx_map`：统计 host 专家层数、host 专家总字节、单专家最大字节、每层（层号, 专家数, 单专家字节）。
- 判定排他式：`moe_cache_bytes > 0` 且 `LLAMA_MOE_EXCL` 未设为 0。L1 预排预算 = `moe_cache_bytes` − MTP 常驻显存 − margin；预算被吃光时直接抛异常，不静默退化成包含式。
- 调用 `llama_moe_expert_slots_plan()` 做加载期分级；专家 context 走 `llama_moe_expert_slots_alloc_layer()`（每层一块锁页 arena buffer + 一块 pageable buffer，绕开「一个 context 一个连续 buffer」的前提）。
- 加载完成时调用 `llama_moe_expert_host_log_stats()` 打印锁页 / pageable 分布与预算值。
- `llama_model_default_params()` 初始化四个新字段（margin 默认 1536 MiB）。

### 2.12 `llama.cpp/src/llama-moe-cache.h`

- 新增一整套**全局 slot 分配 API**：`llama_moe_expert_host_buffer_type`、`_set_budget`、`_set_pageable_budget`、`_pageable_budget`、`_add_pinned`、`llama_moe_expert_slots_plan` / `_alloc_layer` / `_of` / `_n_arena` / `_arena_of` / `_exclusive` / `_set_src` / `_reset`、`llama_moe_expert_host_log_stats`；以及 `LLAMA_MOE_MAX_SEGS`（`host_segments` 一次最多返回的段数）。
- cache 类接口：删除 resident 层 API（`is_resident` / `has_resident` / `resident_configured` / `resident_released`）；`resize` 去掉 `resident` 参数；`release_banks` 改名 `release_auto_resident`。
- 新增 `host_layout_identity()`、`device_backend()`、`host_expert()`、`host_segments()`、`exclusive()`、`l4_upload()` / `l4_upload_at()` / `l4_read()`、`heat_prefill_*()`。
- 新增外层成员（放在 `pimpl` 之前，保证 impl 先析构）：`host_ptr` / `host_arena` / `host_ptr_epoch`、slot 复用表（`slot_ptr` / `slot_pin` / `slot_owner` / `slot_seq` / `slot_busy` / `key_slot` / 每层空闲栈）、`wb_state`、加载期快照（`l4_src` / `plan_*` / `host_pin_budget` / `host_pin_used`）、late 区 buffer、L4 reader 与互斥锁、`gpu_backend`。

### 2.13 `llama.cpp/src/llama-moe-cache.cpp`（本分支最大改动）

- **slot 表与分级计划**：`g_moe_slots`（张量 → 每专家 host 指针 + arena 标记）、`g_moe_expert_src`（张量 → GGUF 路径 / 偏移）、`moe_tier_plan`（每层 L1 预排数 `n1` 与专家顺序）。
- `llama_moe_expert_slots_plan()`：按「平均单专家字节 + transient slots + 5% 预留」估 L1 实际可装 slot 数，再受锁页 + L3 容量上界与 `LLAMA_MOE_N1_MAX` 约束；`n1 < 1` 直接抛异常（拒绝退化为「host 装全集」的包含式）。`LLAMA_MOE_PAGEABLE_AUTO` 在未显式给 L3 预算时自动分配。
- **`MoE_Expert_Host` buffer type**：预算内走 `cudaMallocHost`，预算用尽走 CPU private 内存（不 register，避免和 `cudaMallocHost` 抢驱动锁页配额）。
- **`moe_box_worker`**：box 路径的 CPU worker，握手协议与 `moe_cpu_worker` 相同但只做 memcpy；优先读 host 内存，不在 host 才 `l4_read` 读 GGUF，读不到就 abort；用 in-flight 引用防止与主线程改 `host_ptr` / 释放 slot 竞争。
- **`heat_stats`**：host-side / GPU-side / prefill 三种口径的专家热度计数、覆盖率与分层打印、可选落盘（magic `MOEHEAT1`）。
- **`wb_state`**：排他式级联写回。DMA D2H 写回锁页 slot（目标必须锁页），锁页不够时由后台线程把最冷的锁页专家 memcpy 到 pageable slot，都满了才丢 L4；pending / quarantine 的事务语义（写回 = 在 L2 建副本 + L1 标记可覆盖）；非阻塞 event 查询；统计与诊断日志。
- **impl**：box buffer / staging / worker 搭建；per-expert device 地址表改为按 `addr_dirty` + `host_ptr_epoch` **增量更新**（稳态不重填整张表）；slot_map 不一致诊断；`begin_forward` 分段计时。
- **外层实现**：`init_host_ptr`、`init_slots`（host arena slot 复用，专家进 L1 后其 slot 可被写回复用）、`host_expert`、`host_segments`（按地址连续性切段）、`l4_reader` / `l4_read` / `l4_upload` / `l4_upload_at`、`excl_reconcile`（L1 实际 slot 比预排少时，把多出来的专家补读进 late host 区，预算内优先锁页）、`prefill_l1`（把 plan 里不进 host 的专家从 L4 读进 L1）、`host_layout_identity`、`init_wb`、`wb_abort_all`、`release_auto_resident`、`heat_prefill_*`。
- 废弃 `LLAMA_MOE_RESIDENT` / `LLAMA_MOE_RESIDENT_MIB` / `LLAMA_MOE_RESIDENT_RELEASE`：检测到只打一次 WARN。

### 2.14 `llama.cpp/src/llama-context.h` / `.cpp`

- `moe_cache_resize()` 去掉 `resident` 参数；`moe_cache_fit_to_free()` 去掉「释放 prefill-only resident 层」的逻辑；相关日志文案 banks → auto_resident。
- 新增 `ctx_peer`（MTP draft 对主 context 的引用，**刻意不写进 `cparams.ctx_other`**，否则 draft 会被判定为与 target 共享 KV、catch-up 整块被跳过）与 `moe_cache_shared` / `moe_cache_ref()`（draft 借用主 context 的 cache）。
- 新增 `llama_model_has_host_experts()`：只要模型有 host 专家就必须建 cache 对象（size 传 0 = 不建 auto_resident），否则 prefill 的 staging ring 会退回「整张量在 host 连续」的算术而越界。
- 构造期：MTP draft 的 GPU backend 用 `ggml_backend_init_upload` 共享主 context 的 cuda context（跨 context 读 device 指针会静默产生垃圾）；draft 直接引用主 context 的 MoE cache；启动期不建 auto_resident（warmup 会把空闲显存吃成常驻 VRAM）。
- `decode()`：**prefill 不再释放 auto_resident**（命中的专家由 `copy_experts` 做 D2D 拷进 staging ring）；`LLAMA_MOE_CACHE_PREFILL_RELEASE=1` 恢复旧行为；`LLAMA_MOE_CACHE_PREFILL_KEEP` 改为只打 WARN。logits 读回前补一次 `ggml_backend_synchronize`（pageable 段走驱动 bounce buffer，最后一个 split 可能仍在飞）。
- `graph_compute()`：`heat_prefill_reset()` / `heat_prefill_flush()`；`LLAMA_MOE_VERIFY_STAGING` 在 forward 后遍历图，校验排他式层的 MoE op 是否真的落在 GPU backend，否则 abort。
- `sched_copy_experts()`：专家的 host 地址改查 per-expert 表（`host_expert`），上传按 `host_segments` 切段；排他式下不在 host 的专家由 `l4_upload` 从 GGUF 读入；padding 改为从最后一个专家的开头再读一次（不越过段末尾）；prefill 热度统计的读回点选在这里；`moe_cache_ref()` 让 draft 也能走同一条路径。

### 2.15 `llama.cpp/src/llama.cpp`

- 在创建 loader 之后立即设置 `moe_pin_bytes`（并调用 `llama_moe_expert_host_set_budget`，它同时清零计数器与 slot 表，避免 `-fit` 预演污染真实加载）、pageable 预算、`moe_cache_bytes`、`moe_cache_margin`；新增 `#include "llama-moe-cache.h"`。

---

## 3. 命令行参数对照

| 参数 | 状态 | 作用 |
|---|---|---|
| `--moe-vram-mib` | 新名 | L1（常驻显存的专家）硬上限，0 = 禁用 |
| `--moe-cache-mib` / `--moe-cache-mib-max` | deprecated alias | 同上，设置时打 WARN |
| `--moe-vram-mib-margin` | 新名 | L1 生长时保留的空闲显存，默认 1536 MiB |
| `--moe-cache-mib-margin` | deprecated alias | 同上，设置时打 WARN |
| `--moe-pin-ram-mib` | 新增 | L2 锁页预算，每层均分；0 = 不限 |
| `--moe-pin-mib` | deprecated alias | 同上，设置时打 WARN |
| `--moe-pageable-ram-mib` | 新增 | L3 pageable 预算；默认 0 = L3 禁用 |
| `-ncmoe` / `--n-cpu-moe` | 废弃 | 不再生效，只打 WARN |

---

## 4. 环境变量开关

下表只列**本分支新增**的 `getenv` 开关。标注「存在即开启」的变量只要被设置（任意值）就生效。

| 变量 | 作用 | 默认值 |
|---|---|---|
| `LLAMA_MOE_EXCL` | `=0` 关闭排他式，退回包含式（需 `moe_cache_bytes > 0` 才有意义） | 开启排他式 |
| `LLAMA_MOE_N1_MAX` | 给每层预排进 L1 的专家数封顶；小于 1 按 1 算 | `-1`（不封顶） |
| `LLAMA_MOE_PAGEABLE_AUTO` | 存在即开启：未显式给 `--moe-pageable-ram-mib` 时，把锁页装不下的部分自动给 L3 | 关闭 |
| `LLAMA_MOE_RESIDENT_LAYERS` | 前 N 个 MoE 层的专家常驻显存（既不进 L1 也不进 host） | `0`（只有 MTP 层常驻） |
| `LLAMA_MOE_MTP_HOST` | `=1` 让 MTP 层专家回到 host 零拷贝，仅用于 A/B 对照 | 关闭（MTP 常驻显存） |
| `LLAMA_MOE_BOX` | `=0` 关掉 box 路径（仅对照：L3 / L4 专家会读地址 0 的垃圾） | 跟随 fetch 开启 |
| `LLAMA_MOE_BOX_JOBS` | box 的 staging 容量（专家个数） | `24`（= `f_trans`） |
| `LLAMA_MOE_FORCE_BOX` | 存在即开启：所有 miss 都走 box，不管地址表有没有值（测试开关） | 关闭 |
| `LLAMA_MOE_WB` | `=0` 关闭写回；排他式下被忽略并打 WARN（host 不装全集，淘汰必须写回） | 开启 |
| `LLAMA_MOE_WB_R1` | L1 free slot 目标水位 / 每轮写回量上限 | `64` |
| `LLAMA_MOE_WB_LOG` | 每 N 轮打印一次写回统计（诊断） | `0`（关闭） |
| `LLAMA_MOE_WB_PROF` | 每 N 轮打印一次写回量（专家数 / MiB D2H） | `0`（关闭） |
| `LLAMA_MOE_FWD_PROF` | 每 N 轮打印 `begin_forward` 分段耗时与写回段耗时 | `0`（关闭） |
| `LLAMA_MOE_LRU_CHECK` | 存在即开启：`plan()` 后校验 `free_slots` / `cold` 不变量，违反就 abort | 关闭 |
| `LLAMA_MOE_MISMATCH_LOG` | 存在即开启：打印 GPU 与 host 的 slot_map 不一致细节 | 关闭 |
| `LLAMA_MOE_VERIFY_STAGING` | 存在即开启：forward 后校验排他式层的 MoE op 落在 GPU backend，否则 abort | 关闭 |
| `LLAMA_MOE_CACHE_PREFILL_RELEASE` | `=1` 恢复旧行为：prefill 前把 auto_resident 缩到 0 | 关闭（prefill 保留 L1） |
| `LLAMA_MOE_HEAT_STATS` | `=1` 开启专家热度统计（host / GPU / prefill 三口径） | 关闭 |
| `LLAMA_MOE_HEAT_STATS_FILE` | 热度原始频次落盘路径（magic `MOEHEAT1`） | 不落盘 |
| `LLAMA_MOE_HEAT_STATS_DUMP` | 每 N 个 prefill forward 打印一次完整统计（否则只在进程退出时打印） | `0` |
| `GGML_MOE_FETCH_PROF` | 每 N 次 fetch op 打印 CPU 侧平均耗时 | `0`（关闭） |
| `GGML_MOE_FETCH_GPUPROF` | 存在即开启：GPU 侧 `%globaltimer` 计时（fetch op 与整层 MoE） | 关闭 |

### 4.1 本分支改动但不再生效的既有变量

| 变量 | 现状 |
|---|---|
| `LLAMA_MOE_PRIVATE_EXPERTS` | 功能删除，检测到打 WARN |
| `LLAMA_MOE_RESIDENT` | 功能删除（「整层常驻 VRAM」），检测到打 WARN |
| `LLAMA_MOE_RESIDENT_MIB` | 同上 |
| `LLAMA_MOE_RESIDENT_RELEASE` | 同上 |
| `LLAMA_MOE_CACHE_PREFILL_KEEP` | 不再改变行为（prefill 默认就保留 L1），检测到打 WARN 并提示改用 `LLAMA_MOE_CACHE_PREFILL_RELEASE=1` |
| `LLAMA_MOE_SLOT_SPREAD` | 本分支中途引入的临时探针，已在 commit `468628e` 移除，当前 `HEAD` 上不存在 |

---

## 5. 读完代码后值得注意的行为约定

- **fail loud 是刻意选择**：L1 预算被 MTP 常驻显存与 margin 吃光、每层预排不足 1 个专家、MoE op 钉不住 GPU backend、box worker 读不到 GGUF、slot map 的 backend 不在本 scheduler 等情况一律 abort，不做静默降级。
- **旧脚本不会静默失效**：`-ncmoe`、`--moe-cache-mib*`、`--moe-pin-mib`、被删除的 resident 系列 env 都会打 WARN。
- **`host_ptr` 为 `nullptr` 的含义**：该专家不在 host（L1 计划内或 L4），调用方**不能**退回 `data + e*nb[2]` 算术。
- **两类 staging 不要混淆**：prefill 的 staging ring（一整层）与 decode 换入用的 box staging（`box_jobs` 个专家）是两个机制。
- **写回目标是锁页 slot**：D2H 到 pageable 会退化成同步拷贝；锁页不够时先做 L2 → L3 的后台 memcpy，都满了才丢 L4。
- **draft 与主模型共享 cache**：draft 不建自己的 auto_resident / slot map / wb_state，只引用主 context 的；它的 MoE 层按设计直接读显存里的张量。

---

## 6. 现状：性能与已知差距

第 1~5 节只描述代码改了什么。这一节记录**实测到的性能现状和没解决的问题**，供接手者判断这个分支处在什么位置。

### 6.1 实测数据

测试条件：`rewrite4-flash-v18-Q4_K_M.gguf`（40 层 × 256 专家，单专家 1.82 MiB，host 专家总量 18.16 GiB），16376 MiB 显卡，Windows 11 + MSVC 14.44。

| 配置 | decode t/s |
|---|---|
| 排他式 + MTP，`--moe-vram-mib 13000 --moe-pin-mib 8192 --moe-pageable-ram-mib 10240`，n1 = 20/层 | **107.60** |
| 包含式 + MTP（`LLAMA_MOE_EXCL=0`，其余同上） | 112.40 |
| origin `0cfdef4`（9 层常驻 + 8192 dynamic，spec=none） | 108.76 |
| 排他式，spec=none，`--moe-pin-mib 14336`，n1 = 72/层 | 99.83 |

上表是统一截断长度（`--npred 2000`）下的单样本数字。bench 脚本用 `temperature: 0.90`，单样本有 ±10% 的随机性；不同截断长度之间不可直接比较（8192 截断与自然结束相差可达 34%）。

自然结束的全量 bench（12 条样本跑完 7 条，`--npred 8192`，排他式 + MTP，参数同上）：

| 样本 | prefill | decode t/s | draft acceptance |
|---|---|---|---|
| 1（冷态） | 1535 tok / 16.2 s | 97.28 | 0.743 |
| 2 | 1770 tok / **295.9 s** | 108.22 | 0.756 |
| 3 | 1887 tok / **84.0 s** | 110.63 | 0.791 |
| 4 | 1976 tok / 2.79 s | 118.19 | 0.806 |
| 5 | 965 tok / 1.86 s | 116.62 | 0.755 |
| 6 | 1187 tok / 1.95 s | 116.55 | 0.756 |
| 7 | 1457 tok / 2.02 s | 119.17 | 0.770 |

稳态（第 2~7 条）decode 均值 114.90，中位 116.59。

### 6.2 没解决的问题

1. **排他式比包含式慢约 6.9%**（107.60 vs 112.40，同 spec、同 pin）。根因未查清。已排除：读盘（box worker 0 次 L4 请求）、淘汰（`evicted 0`）、host 侧 CPU（`LLAMA_MOE_FWD_PROF` 的 body 段两边一致）、写回阻塞（`LLAMA_MOE_WB_R1` 扫描）、换入开销（全 transient 更慢）。剩余嫌疑是换入时 `clear_home`（`wait_inflight` 自旋）+ slot_map 更新 + host 副本作废的固定开销，没有量到。
2. **prefill 尖峰**：全量 bench 里一次 1770 token 的 prefill 用了 296 秒（5.98 t/s），另一次 1887 token 用了 84 秒。L1 要等第一次 prompt 之后才建（`llama-context.cpp` 里 `moe_cache_size` 默认传 0，`moe_cache_fit_to_free` 要等 `!warmup && sched_had_prefill`），prefill 期间 `pimpl == nullptr`，`copy_experts` 直接返回 0，全部读盘。
3. **n1 = 20 时写回 BLOCKED 频繁**：日志里反复出现 partition 的 `free L1 slots 0, live 2896 of 2952`。`LLAMA_MOE_WB_R1` 水位扫描（64 → 256 → 512）是在 n1 = 148 下做的，「BLOCKED 不是瓶颈」这个结论在 n1 = 20 下没有重测。
4. **6 GB / 8 GB 显存档位从未测过**。目前所有数据都是 `--moe-vram-mib 13000`（16376 MiB 的卡），而这个分支的目标是让 8 GB 甚至 6 GB 显存的机器跑起来。
5. **GPU 侧 kernel 时间拿不到**：CUDA Graph 捕获之后 `cudaMemcpyFromSymbol` 不执行，`--no-cuda-graph` 参数不存在。

### 6.3 不要当作可用方案的三处

这几处代码存在、默认关闭，但已经被明确判定为不可接受：

- `LLAMA_MOE_RESIDENT_LAYERS`（`llama-model-loader.cpp`）：让前 N 个 MoE 层的专家常驻显存来追平基线。用常驻显存把性能「追平基线」是作弊，本分支的目标是不重复储存专家。唯一例外是 MTP 层。
- box worker 一律从 GGUF 读（commit `c58e41b`）：已用 in-flight 引用修掉（`8371067`），现在的实现优先读 host 内存。不要退回「一律读盘」的做法，那是 hack。
- 把某层的 256 个专家全放进 L1 bank（静态映射 slot e = 专家 e）：与「常驻显存」同性质，禁止。

「host 装全集」这条退路（`n1` 降到 0 时布局退化成包含式）已在 commit `acdda4b` 删除：L1 预算被 MTP 常驻显存与 margin 吃光、或每层预排不足 1 个专家时直接抛异常。

### 6.4 已验证失败的尝试

接手前先看这一节，避免重复。

- init 时调 `moe_cache_fit_to_free()` 建 L1：13000 / 8000 MiB 被系统 OOM kill，4000 MiB 在 `excl_reconcile` abort（prompt phase 的 compute buffer 与 L1 在 16 GiB 上无法共存）。
- `LLAMA_MOE_WB_R1` 调大：256 → 86.97、512 → 86.43，比默认 64 的 88.50 更慢（BLOCKED 消掉但 L1 少装热专家）。
- 全 transient（`LLAMA_MOE_NO_ADMIT=1`，开关已删）：n1 = 20 → 28.00 t/s（hit 7.4%），n1 = 148 → 47.20 t/s（hit 55.4%）。
- 按 prefill 热度降序预填 L1：89.38 t/s，与按专家编号的 88.50~89.25 持平（prefill 热度对 decode 没有预测力）。
- n1 方向修正 `min` → `max`（L1 先装满）：n1 = 148 → 89.25，比 n1 = 72 的 99.83 慢。
- plan kernel 只初始化涉及的专家（256 → 8 项）：慢 7%。
- plan + copy 合并成 1 个 kernel：慢 13.5%。
- copy kernel 降到 1 block：慢 12.5%。
- `f_host` / `f_pool_host` 改锁页内存：decode 无变化。
- 按热度预排（`LLAMA_MOE_HEAT_FILE`）：`heat->gpu` −6.7%、`heat->prefill` −4.9%。
- 混合模式（部分层 host 装全集 + 不进 L1）：60.58 vs 102.64 t/s。
- CUDA event 在 CUDA Graph capture 里：`operation not permitted on an event last recorded in a capturing stream`。
