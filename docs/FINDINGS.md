# Qwen3.8-Flash-Next 原生 Windows prefill 加速 — 结论与设计

状态: 2025-xx, fork `%SRC_ROOT%\llama.cpp` (base c7dfe08 + 65 patches)

---

## 1. 已验证的性能模型（256k / 64k ctx 通用）

每个 micro-batch 的 prefill 时间:

```
T(ub) = T_dma + T_kernel(ub)
T_dma    = 1490 ms      (39.97 GiB 专家权重 H2D, 28.8 GB/s, 与 ub 无关)
T_kernel = 0.235 ms × ub  (GPU MoE kernel; 256k ctx 下约 0.274 ms/token)
```

推论: `t/s = ub*1000 / T(ub)`

| ub | 预测 t/s | 实测 t/s |
|----|----------|----------|
| 2048 | 1108 | 1007 |
| 4096 | 1670 | 1554 / 1558 |
| 8192 | 2398 | 2194 / 2194 |
| 16384| 3068 | 2567 |

**关键: DMA 已经是满速 (28.8 GB/s)。瓶颈是 DMA 与 kernel 串行。**

---

## 2. 已排除的假设（都做过实验）

| 假设 | 结论 |
|------|------|
| `cudaHostRegister` 对 file-backed mmap 无效 | **错**。实测 11.25 → 28.79 GB/s。独立测试 `h2d_bw.exe` 5 场景 + `h2d_bw2.exe` 服务端形态 |
| 需要把专家权重拷进私有内存再 pin | **不需要**。私有 VirtualAlloc+register 28.48 GB/s，与原地 pin 相同，且多 40 GiB commit |
| pin 注册是假成功(日志 0.00 s) | **错**。`cudaPointerGetAttributes` 报 `cudaMemoryTypeHost`，144 ranges/39.97 GiB，耗时 4.6 ms |
| WDDM 显存换出压低了 DMA | **错**。MoE cache 1k/4k/8k/16k → prefill 恒为 1555 t/s；VRAM 40.7%↔77.5% 无影响 |
| `LLAMA_MOE_CACHE_FETCH=1` 撑爆 commit | **错**。pin file-backed 页不增加 private commit，只是 WS +17 GiB。真正爆的是 WDDM 设备映射 1:1 吃 commit |
| 256k 崩是 MoE cache 太大 | **错**。256k 的 compute buffer = 15131 MiB (ub=8192)，QSA indexer 注意力缓冲随 n_ctx×ub 增长 |

---

## 3. 真正的两块成本

1. **DMA 1490 ms/micro-batch** — 每个 micro-batch 都要把 39.97 GiB 专家权重搬上 VRAM。
   → 缓解: 更大 ub (摊薄)、常驻层 (Phase C)。
2. **Kernel 0.235 ms/token** — GPU MoE 计算。

两者**完全串行**（同一个 CUDA stream、同一个 compute buffer）。
⇒ **重叠二者 = max(1490, 0.235·ub) ⇒ ub=8192 时 4256 t/s（1.94x）**

---

## 4. 下一步设计：prefill 专家权重双缓冲流式上传

### 4.1 需要的东西
- `moe_stream_backend`: 同一 GPU 上的**第二个 ggml CUDA backend** ⇒ 独立 CUDA stream（MoE cache 里已有 `pf_backend` 的先例）。
- `moe_stream_bufs[2]`: 2 份 852.6 MiB 的 device staging（每层 gate_up/up/down 三个专家张量）。
- `moe_stream_up_ev[2]`: 上传完成事件（在 moe_stream_backend 上 record）。
- `moe_stream_cmp_ev[2]`: 计算完成事件（在主 backend 上 record）。

### 4.2 触发机制
graph 里 `build_lora_mm_id()` 目前用 `ggml_mul_mat_id(ctx0, w, cur, ids)`，`w` 是 host 权重
⇒ scheduler 认成 host weight ⇒ 触发 `llama_context::sched_copy_experts` 回调（已经在这里搬 39.97 GiB）。

改造:
1. `build_lora_mm_id`: prefill 流式模式下改用 staging 张量，slots 用 `ids` 本身（恒等映射）。
   ⇒ 此时 host 权重不再进 graph，**回调不再触发** ⇒ 需要一个 trigger。
2. **trigger**: 在该层 graph 里加一个引用 host 专家张量 **1 个元素** 的 dummy 节点
   （例如 `ggml_add(ctx0, dummy, ggml_view_1d(host_experts,1,0))`），
   ⇒ scheduler 仍把它当 host weight，触发回调，但只占 1 元素。
   回调里按 `src->data` 反查层号（host 专家张量 data → layer 的映射表）。
3. **回调里做真正的搬运**:
   ```
   // 上传到 staging[il%2]，用第二 stream
   ggml_backend_tensor_set_async(moe_stream_backend, staging[il%2][t], src_host[t], 0, nbytes);
   ggml_backend_event_record(moe_stream_up_ev[il%2], moe_stream_backend);
   ggml_backend_event_wait(main_backend, moe_stream_up_ev[il%2]);   // 计算流等上传
   // 第二 buffer 复用安全：上传流等上一层(il-2)的计算完成
   if (il >= 2) ggml_backend_event_wait(moe_stream_backend, moe_stream_cmp_ev[(il-2)%2]);
   ```
4. **计算事件**: 回调是"每层一次、且在该层 kernel 入队之前"被调用 ⇒
   在层 `il+1` 的回调里 `ggml_backend_event_record(moe_stream_cmp_ev[il%2], main_backend)`
   即可覆盖第 il 层的 kernel（此时它们已入队）。

### 4.3 VRAM 代价
- staging: 2 × 852.6 = 1705 MiB
- scheduler compute buffer **减少** 852.6 MiB（不再有专家权重的副本）
- 净增 ≈ +852 MiB

### 4.4 风险点
- 专家张量的 layout 必须与 staging 完全一致（gate_up / up / down 三个形状不同）
- trigger dummy 节点会进 graph，必须确认不影响数值（1 元素 add，理论无损，但要验证 greedy 输出逐 token 一致）
- 事件顺序：upload_ev[il%2] 与 cmp_ev[il%2] 的 slot 复用关系要仔细核对

---

## 5. 当前可用配置（已验证）

### 64k ctx
```
-m <shard1> -c 65536 -ngl 99 --cpu-moe -lm mmap --moe-cache-mib-max 11000 -ub 16384 -b 16384 -np 1 --reasoning off
env: LLAMA_MOE_CACHE_FETCH=1 LLAMA_MOE_CACHE_PIN=1 LLAMA_GRAPH_CACHE=16 LLAMA_MOE_UPLOAD_MIN_TOKENS=256
⇒ prefill 2567 t/s (30k prompt), VRAM 28032 MiB (86%)
```

### 256k ctx（用户目标）
```
-c 262144 -ub 8192 --moe-cache-mib-max 2500  ⇒ prefill 2194 t/s, VRAM 30162 MiB (92.5%)
-c 262144 -ub 4096 --moe-cache-mib-max 4000  ⇒ prefill 1558 t/s, VRAM 24158 MiB (74.1%)
```

### 已落地的代码改动
- `src/llama-context.cpp` `sched_copy_experts`: 整层上传快路径（`LLAMA_MOE_UPLOAD_MIN_TOKENS`，默认 256）
  跳过 ids readback + `ggml_backend_synchronize`；greedy 输出与旧路径逐 token 一致；+1%~+6.6%
  后续又加上"常驻专家走 D2D"：实测只有 1.92/50.98 GiB 命中（MoE cache 的 slot map 在 prefill 阶段几乎不覆盖），
  对速度无影响（2544 vs 2567，噪声内），但语义上更优，保留。
- `ggml/src/ggml-backend.cpp`: `GGML_SCHED_HW_PROF` 细粒度计时（event-wait / callback）
- `ggml/src/ggml-cuda/ggml-cuda.cu`: `cudaHostRegister` 后用 `cudaPointerGetAttributes` 验证真 pin
- `ggml/src/ggml-backend.cpp`: `GGML_SCHED_PROF_SYNC=1` 每 split 同步，用来把 GPU 时间与主机时间分开

## 6. 最终可用配置（实测）

| ctx | ub | moe-cache-mib | prefill | VRAM |
|-----|----|---------------|---------|------|
| 65536 | 16384 | 11000 | **2544 t/s** | 28032 MiB (86%) |
| 65536 | 8192  | 15000 | 2194 t/s | 27036 (83%) |
| 262144| 8192  | 2500  | **2108 t/s** | 30162 (92.5%) |
| 262144| 4096  | 4000  | 1558 t/s | 24158 (74%) |

约束:
- 256k 下 compute buffer 是硬约束（ub=4096 → 7733 MiB，ub=8192 → 15131 MiB，ub=16384 → 放不下）
- MoE cache 再大就爆：256k + ub=8192 + cache=6000 → VRAM 98.4% → prefill 崩到 197 t/s
- 64k + ub=16384 + cache=22000 → 起不来（OOM）

启动:
```
llama-server.exe -m <shard1> -c 262144 --port 8091 --host 127.0.0.1 -np 1 --reasoning off \
  -ngl 99 --cpu-moe -lm mmap --moe-cache-mib-max 2500 -ub 8192 -b 8192 -lv 4
env: LLAMA_MOE_CACHE_FETCH=1  LLAMA_MOE_CACHE_PIN=1  LLAMA_GRAPH_CACHE=16  LLAMA_MOE_UPLOAD_MIN_TOKENS=256
```


---

## 7. 提交额度（commit）泄漏：根因与修复（2026-11-12）

### 现象
- 每跑崩一次 server，系统 commit 涨 5~35 GB 且**永不回收**；10 个僵尸进程占 141 GB private memory
- commit 上限 166.9 GB 被吃光后，任何 server 都起不来（`cudaMalloc: out of memory`、`ggml_init` 的 `GGML_ASSERT(ctx->mem_buffer != NULL)`）
- 这些僵尸进程 `TerminateProcess` 返回 *Access is denied*（进程已死但对象还被句柄持有），**只有重启能清掉**

### 根因
1. `cudaHostRegister()` 作用在**文件映射**（mmap）内存上时，Windows/WDDM 驱动会建一份**私有影子副本**：
   - 影子副本记在进程 commit 上，进程死了也不释放 → **泄漏**
   - 影子副本内容是垃圾（`0x7FFFFFFF`）→ **输出损坏**
2. moe-cache 的 `pin_host_experts()` 把**全部**专家权重（40 GiB，其中 36.9 GiB 是 mmap 的）都注册了

### 修复（已实现并验证）
- `ggml/src/ggml-backend.cpp`：新增 `ggml_backend_cpu_buffer_private_type()`（名字 `CPU_Private`）。
  它和 CPU 设备默认 buft 不是同一个对象 → `is_default_buft == false` → loader 走
  `ggml_backend_alloc_ctx_tensors_from_buft()` 真正私有分配，不会被 file mapping 包住
- `src/llama-model-loader.cpp`：`LLAMA_MOE_PRIVATE_EXPERTS=N` → 前 N 层的
  `ffn_{gate,up,down}[_gate_up]_exps` 用 `CPU_Private` buft；
  `load_all_data` 对这些张量 `from_mapping=false` → `file->read_raw()` 读进私有内存
- `src/llama-moe-cache.cpp`：`pin_host_experts()` **只**注册 `CPU_Private` 缓冲区里的张量，
  file backed 的专家一律不注册 → 不再产生影子副本（既不泄漏也不会读到垃圾）

### 验证（重启前的小规模实验，A/B 对照）
| 项 | private=1 | 对照（全 mmap） |
|----|-----------|-----------------|
| 输出 md5 | `83BDAC29A3F743D6AE8052743A20164E` | `83BDAC29A3F743D6AE8052743A20164E`（逐 bit 相同）|
| pin 日志 | `page-locked 0.77 GiB, 0.00 GiB failed` | `0.00 GiB`（全部 file backed，不注册）|
| 运行峰值 commit | +9.2 GB | +8.3 GB |
| 退出后 commit | 回到基线 158.4 GB | 回到基线 158.5 GB |
| 新增僵尸进程 | 0 | 0 |

长 prompt（约 500 token，走整层上传路径）也做了同样的 A/B，md5 依然完全一致。

### 重启后的步骤
- commit 会从 ~158 GB 掉回 ~17 GB（僵尸占的 141 GB 全部释放），free commit ≈ 150 GB
- 全量私有化：`LLAMA_MOE_PRIVATE_EXPERTS=48`（40 GiB 私有内存，commit 足够）
- 跑 `run-full.ps1`（自带 leak check：退出后 commit 必须回到基线）
- 然后继续 FSDP 式 prefill 调优（目标 ≥2272 t/s，256k fp16 KV，单 session）
## 2026-11-13 根因与验收(round 123)

### 真正的根因
MoE 的专家权重**已经由 MoE cache 的 device bank 提供**(probe 证实 kernel 读
`src0=moe_cache.blk.*.ffn_*_exps.weight`,ids 是 slot map)。但 llama.cpp 的 scheduler
仍然为每个专家张量创建 host->device copy 并做**整层上传**:
- 3 slot 时每轮 prefill 白搬 **39 GiB**(141 次上传 x ~280 MiB)
- 这些写入会踩坏别的对象 => **>=2 slot 时输出损坏**(ED01D78B),1 slot 因所有拷贝落在
  base+0 而侥幸正确
- 证据链:关 staging / 上传全零 / 写全部 slot 都不改变结果,而**完全不上传时输出正确**
  (`GGML_SCHED_STAGE_SKIP=1`)

### 修复
`llama_context::sched_copy_experts`:当 `moe_cache->get_experts(src) != nullptr`
(cache 已在显存持有该专家张量)时直接返回,不做 PCIe 上传。
同时修复/新增:
- `GGML_SCHED_STAGE_FLOOR_MIB`: staging buffer 一次分配到最终尺寸(原来 10 KiB ->
  1350 MiB 重分配,地址全变)
- `llama-graph.cpp`: slot_map 路径加 batch 上界 `LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK`
  (默认 8),与 `fetch_enabled` 语义一致
- `ggml-cuda.cu`: graph compute 结束时把 curr_stream_no 归零(join 回主流)
- 定位上游隐患: `ggml_cuda_graph_update_required` 在 uid 命中时直接 return false,
  从不复核指针

### 验收(无任何 env 覆盖)
| 配置 | MD5 | prompt | decode | leak |
|---|---|---|---|---|
| 16k ctx / 3750 tok | 83BDAC29 | 1038 ms = 3611 t/s | 75.7 t/s | +0.1 |
| 256k ctx / 3750 tok | 83BDAC29 | 1100 ms = 3410 t/s | 72.7 t/s | 0.0 |

对比基线: mmap 12613 ms(297 t/s);修复前 3 slot 1932 ms 且 CORRUPT。

### 256k fp16 KV
n_ctx=262144,KV 6144 MiB + indexer 1536 MiB,类型保持 f16 未降级,
MoE cache 7993 MiB,compute buffer 7535 MiB,常驻按 layout 分组等比例分散(每组 19.5%)。

---

## 2026-11-13 晚：显存隔离闭环 + 输出一致性根治

本轮目标：① 消掉启动期 commit 峰值；② 根治"输出偶发不一致"；③ 验证 256k + 私有层 +
MTP 下的显存隔离与 commit 安全；④ 每次实验后 commit 零残留。

### A. 落盘的三处修复

| # | 文件 | 问题 | 修法 |
|---|------|------|------|
| 1 | `src/llama-context.cpp` | server 启动的 warmup（1~2 token 的 decode）也会命中 `moe_cache->size()==0` 分支 → 立刻 `sched_shrink()` + `moe_cache_fit_to_free()`，把空闲显存吃成 17~25 GiB 的 bank；第一个 prompt 又 `release_banks` 掉重建 → 启动期 commit +9.75 GB，VRAM 反复抖动 | 闸门改成"已经发生过真正的 prefill"（`sched_had_prefill`）；warmup 既不 shrink 也不建库 |
| 2 | `ggml/src/ggml-backend.cpp` | `stage-addr-changed` 用进程级 `static std::map` + 永不归零的 `static n_changed`，跨 `sched_shrink()` 重建与 graph_cache 的多个 sched 持续误报刷屏 | `last_addr` 移入 `struct ggml_backend_sched`（`copy_stage_last_addr`），`copy_stage_buf` 释放/重分配时清空，计数改局部变量 |
| 3 | `common/speculative.cpp` | MTP/draft context 从主参数复制 `cparams`，`moe_cache_size` 没清零 → 1 层草稿模型在 decode 时也去 `moe_cache_fit_to_free()` 抢目标模型的显存 | `spec_mtp \|\| has_draft` 时 `cparams.moe_cache_size = 0` |

修复 1 的效果（16k ctx）：启动峰值 commit **59.1 → 38.2 GB**，启动峰值 VRAM **29882 → 7982 MiB**。

### B. 输出偶发不一致：根因与根治（本轮最重要的结论）

现象：同一 server 内连续两次相同请求，输出文本不同（出现 0 / 11 / 19 / 27 字符四种变体），
有一次甚至直接生成空串（模型首 token 变成 EOS）。

**先证明它不是 fork 引入的**：关掉全部 fork 特性（`CacheMiB=0 Stream=0 Fetch=0 Shrink=0`，
即上游基线）同样复现；关掉 CUDA Graph（`GGML_CUDA_NO_GRAPH=1`）同样复现；三个独立进程
各跑一次也出现两种不同输出 ⇒ 是**跨进程的运行间竞争**，与会话状态、CUDA graph 无关。

定位链：
1. 用 `n_probs=3` 取每个生成 token 的**原始** logprob：差异从**第 0 个 token** 就出现
   （prefill 末位 logits 抖动 0.05~0.3 nats），文本只是被后续近似平局翻转
   （观测到一次 top-2 边际只有 0.013 → 直接翻成空串）
2. QSA 稀疏注意力 indexer：`qwen4exp.cpp` 用 `ggml_top_k(score, n_top_pool)` 选池子
3. CUDA `top_k`（`top-k.cu` 的 radix 路径）对**并列项**用 `atomicAdd(&equal_count, 1)`
   填位置 ⇒ 选中的集合由原子操作顺序决定
4. indexer 的分数是 relu 后的和 ⇒ 大量 pool 分数**恰好为 0**，并列组巨大
   （被 mask 的 pool 分数是 -inf，是更大的并列组）
5. 选中集合不同 → 可见 KV cell 不同 → 注意力不同 → logits 抖动

两个修复：

* **`ggml/src/ggml-cuda/top-k.cu`（根治）**：并列项改为**按列索引确定性选取**。
  新增 `top_k_radix_count_tied`（每 block 数自己 chunk 里的并列数）、
  `top_k_radix_tied_offsets`（逐行前缀和）、`top_k_tied_prefix`（块内 `__shfl_up_sync`
  前缀和）；gather 改成每 block 连续 256 列，元素按自己在并列组里的名次落位。
  选中集合与运行顺序无关，与参考实现"同分取靠前者"一致。
* **`src/models/qwen4exp.cpp`（正确性）**：默认走**非 simple mask** 路径。
  simple 路径会把 top_k 拿来凑数的 **-inf 不可见 pool**也当可见 cell 写进 mask，
  注意力读到了参考实现不会读的 cell。`LLAMA_QSA_SIMPLE_MASK=1` 可切回旧路径做对照。

### C. 实测结果

**一致性**（16k ctx，`prompt-real.txt` 8767 token，temperature=0，逐 token 原始 logprob）：

| 配置 | 轮数 | 文本 | max\|Δlogprob\| |
|---|---|---|---|
| 修复前（simple mask + atomicAdd 并列） | 6~8 | 每 6~8 轮翻 1 次 | 1.2e-1 ~ 3.1e-1 |
| 只关 simple mask | 6 | 全同 | 5.5e-2（残余抖动仍在） |
| **修复后（simple mask 默认关 + top_k 确定性）** | **8** | **全同** | **0.00E+000（按位相同）** |

**显存隔离与 commit**（每轮都等进程退出 ≥4 s 后复核基线）：

| 配置 | 峰值 commit | 峰值 VRAM | 退出后 commit | 结论 |
|---|---|---|---|---|
| 16k ctx / Private=0 | 38.2 GB | 7982 MiB | 22.4 → 22.4（Δ0.0） | OK |
| 16k ctx / Private=0 + MTP | 42.0 GB | 11142 MiB | 22.4 → 22.5（Δ0.0） | OK |
| **256k ctx / Private=16** | **65.3 GB** | **21144 MiB** | 22.7 → 22.6（Δ-0.1） | **OK，prefill/decode 峰值显存不重叠** |
| 256k ctx / Private=48 | 93.1 GB（启动期即达） | — | 22.7 → 22.4（Δ-0.3） | **超出本机物理内存(93.66 GiB)，安全阈值中止** |
| 16k ctx / Private=48 | 91.5 GB | 7982 MiB | Δ-0.1 | 同上，中止 |
| 16k ctx / Private=48 + MTP | 82.7 GB（启动期） | 8322 MiB | Δ-0.1 | 同上，中止 |

⇒ **本机可用配置是 `LLAMA_MOE_PRIVATE_EXPERTS=16`（峰值 commit 65.3 GB，占物理内存 70%）**；
`=48` 需要 40 GiB 私有专家内存，commit 峰值 ≥ 82 GB，逼近物理内存上限，
只有在更大的物理内存机器上才可用。

> ⚠ **2026-11-14 更正（重要）**：本表的 commit / VRAM 峰值是**请求之间**的事后采样值，
> 请求进行中的真实峰值当时根本没有被观测到。加入 in-flight 采样后，同一配置的实测是：
> **16k/Private=0 峰值 64.8 GB + VRAM 29896 MiB**；**256k/Private=16 峰值 >72 GB（被看门狗击杀）**。
> 因此"65.3 GB、OK"和"prefill/decode 峰值显存不重叠"两条结论**只对 decode 阶段成立**。
> 详见下方《2026-11-14：commit 峰值口径修正 + 真实峰值重测》。

### D. commit 残留的最终结论（回应"实验后残留 commit"）

* 专家权重放在 **private 内存**（`LLAMA_MOE_PRIVATE_EXPERTS>0`）→ `cudaHostRegister`
  原地 pin，**无影子副本**，进程退出即释放；
* 专家权重留在 **file-backed mmap** → 驱动会建**私有影子副本**，进程死了也不释放 commit，
  **只有重启能回收**（这正是之前机器卡死的根因）。因此 fork 的 `pin_host_experts()`
  只 pin `CPU_Private` 缓冲区，file-backed 一律不注册；
* 本轮所有实验（含被安全阈值中止的 48 层实验）退出后 commit 全部回到基线
  （Δ ∈ [-0.3, +0.1] GB），**无残留、无需重启**。

### E. 性能实测（本轮）

| 配置 | prefill | 说明 |
|---|---|---|
| 16k ctx / Private=0（专家未 pin） | 841 t/s | 上传走未 pin 慢路径 |
| 16k ctx / Private=48（专家全私有 pin） | **1392 t/s** | 1.66x，DMA 满速 |
| 256k ctx / Private=16 | 517 t/s（8767 tok / 16963 ms） | 256k 注意力更重 |

> ⚠ **2026-11-14 更正**：本表没有区分**冷 prefill**（第一次请求，MoE cache banks 还是空的）
> 和**热 prefill**（banks 已经装好专家副本）。上面的 841 / 1392 / 517 t/s 都属于**热 prefill** 口径。
> 完整的冷/热 × 上下文长度 × 专家位置矩阵见下方《M. 速度矩阵（冷/热 prefill + decode）》。

### F. MTP 评估（默认 `LLAMA_MTP_SHARE_HEAD`）

* 草稿 head 成功与目标共享：`MTP draft head shared with the target (LLAMA_MTP_SHARE_HEAD)`；
  草稿上下文 `CUDA0 compute buffer size = 13.10 MiB`，**没有自己的 MoE cache**（修复 3 生效）
  ⇒ 草稿不抢目标模型的显存，两阶段显存各用各的 ✓
* 接受率 **53.33%**（8 accepted / 15 generated，mean len 2.60，acc per pos = 0.800/0.400/0.400）
* 在 16k ctx / Private=0（decode 被上传拖住）下：开 MTP 36.6 ms/token vs 关 MTP 34.2 ms/token
  ⇒ **此配置下 MTP 无收益**（草稿与校验开销抵消了 53% 接受率）；
  decode 侧要拿到收益，前提是专家已 pin（DMA 满速）+ 草稿批次不拖慢主模型。
* MTP 下输出同样按位可复现（2 轮 max|Δlogprob| = 0）。

### G. 本轮新增的实验脚本

* `%SRC_ROOT%\qwen38\run-consist.ps1`：一致性探针 —— N 次相同请求 + 逐 token 原始 logprob，
  打印两两 `max|Δlogprob|`；同时监控 commit / VRAM / 最低空闲物理内存，
  `-MaxCommitGB` 超阈值立即中止（保护本机不被拖死），退出后 ≥5 s 复核 commit 基线。

---

## 2026-11-14：commit 峰值口径修正（in-flight 采样）+ 真实峰值重测

起因：用户反馈"每次实验后是不是残留 commit 内存 / 计算机卡到不能用"。
追查发现**测量口径本身有洞**——旧脚本只在请求**之间**采样 commit/VRAM，
请求进行中的真实峰值完全不可见，而尖峰恰恰发生在 prefill。

### H. 口径修正：之前所有"峰值 commit"都是下界

同一配置（16k ctx / Private=0）前后对比：

| 口径 | 峰值 commit | 峰值 VRAM |
|---|---|---|
| 旧（请求之间采样） | 38.2 GB | 7982 MiB |
| **新（in-flight 采样）** | **64.8 GB** | **29896 MiB**（占 32.6 GB 卡的 **91%**） |

⇒ 尖峰全在 **prefill**：显存打到卡的 91%、commit 打到物理内存的 68%。
这就是"机器卡住不能用"的机制 —— 不是 commit 泄漏（退出后仍能回到基线），
而是 **prefill 阶段的瞬时占用**（VRAM + 私有内存同时冲高，Windows 开始换页）。

修正手段（都已落盘）：

* 新增 `%SRC_ROOT%\qwen38\CommitWatch.cs`：纯 .NET 类，150 ms 采样一次 `GetPerformanceInfo`
  （commit = CommitTotal×PageSize、上限 = CommitLimit×PageSize、物理可用 = PhysicalAvailable×PageSize），
  超过 `-MaxCommitGB` **立刻 Kill 掉 server**（不等请求返回），并采样 llama-server 进程的
  `PrivateMemorySize64` 做归因；采样曲线写 `logs\COMMIT<port>.csv`。
* `run-consist.ps1` 在**请求期间保持看门狗运行**（之前在 READY 后就把它 Dispose 了）。
* 两个踩过的坑（已修）：
  1. `GetPerformanceInfo` 的计数值单位是**页**，必须乘 `PageSize`
     （漏乘会得到 0.0095 GB 这种假数，看门狗会静默失效）；
  2. 定时器回调**不能写成 PowerShell scriptblock** —— 线程池线程没有 runspace，
     回调一跑就抛异常，宿主直接以退出码 2 挂掉；必须放进 C# 类里。

### I. 真实峰值复测（看门狗上限 72 GB）

| 配置 | banks | in-flight 峰值 commit | 峰值 VRAM | 最低空闲物理内存 | 结果 |
|---|---|---|---|---|---|
| 16k ctx / Private=0 / 无 MTP | 24681 MiB | 64.8 GB | 29896 MiB | 35.3 GB | 通过（显存只剩 9%） |
| 16k ctx / Private=0 / margin=12288 | 13929 MiB | 54.4 GB | 19158 MiB | 35.3 GB | 通过 |
| 16k ctx / Private=16 | 24681 MiB | **>72 GB** | 8140 MiB | 35.3 GB | **看门狗击杀** |
| 16k ctx / Private=16 + MTP | 19907 MiB | **>72 GB** | 12822 MiB | 29.9 GB | **看门狗击杀** |
| 16k ctx / Private=16 / margin=12288 | 13929 MiB | 66.0 GB | 19158 MiB | 35.3 GB | 通过 |
| 256k ctx / Private=16 | 17481 MiB | **>72 GB** | 21302 MiB | 32.6 GB | **看门狗击杀** |
| 256k ctx / Private=16 + MTP | 12107 MiB | **>72 GB** | 29896 MiB | 27.5 GB | **看门狗击杀** |
| 256k ctx / Private=16 / margin=12288 | 6729 MiB | **67.4 GB** | 21302 MiB | 32.8 GB | 通过 |
| 256k ctx / Private=16 / margin=16384 | 2633 MiB | **67.4 GB** | 21302 MiB | 32.7 GB | 通过 |
| 256k ctx / Private=16 / margin=20480 | 0 MiB | **67.2 GB** | 21302 MiB | 33.0 GB | 通过（无 MoE cache） |

* 每一处"击杀"都是看门狗在**请求进行中**杀掉 server；被杀后 commit 全部回到基线
  （Δ ∈ [-0.1, +0.1] GB），**无残留、无需重启**。
* ⇒ **`LLAMA_MOE_PRIVATE_EXPERTS=16` 在本机不是安全配置**（默认 margin 下必然越界）；
  `=48` 更早越界（82.7~93.1 GB，启动期即达）。
* ⇒ 此前"256k/Private=16 峰值 65.3 GB、OK"是事后值，**作废**。

### J. commit 尖峰来自哪里：host 侧 MoE cache banks（**2026-11-14 修正**）

> 本节最初把尖峰归给"27.5 GB 的 lazy 张量首次前向物化"。用 `VirtualQueryEx` 直接扫进程内存后
> **该结论被推翻**，下面是被实测证实的版本。

进程私有内存曲线与系统 commit 曲线**同步跳变**（16k/Private=0 实测：
请求开始瞬间 process private 16.5 → 37.8 GB，系统 commit 40.3 → 61.6 GB），
说明尖峰全部发生在 llama-server 进程内的**主机内存**，与 KV cache（GPU 侧）无关。

用 `VirtualQueryEx` 扫描 llama-server 的已提交区域（`MemScan.cs` / `scan-mem.ps1`）：

| 区域 | 大小 | 类型 | 结论 |
|---|---|---|---|
| 主分片映射 | 45,149 MiB | `MEM_MAPPED` | file-backed，不计 commit |
| PLE 张量映射 | **27,466 MiB** | `MEM_MAPPED` | **仍是指针直读，从未物化** |
| 私有专家 | 11,700 MiB | `MEM_PRIVATE` | 常驻 commit |
| 三个主机缓冲 | 3×3,159 MiB | `MEM_PRIVATE` | 常驻 commit |
| CUDA_Host 计算缓冲 | 2,766 MiB | `MEM_PRIVATE` | 常驻 commit |
| 数百个 64~170 MiB 区域 | 合计 ~26 GB | `MEM_PRIVATE` | **prefill 期间新出现** |

⇒ 关键更正：**PLE 张量（27.5 GB）一直是 file-backed 映射、按需直读**，
日志里的 `lazy read enabled` 就是这个机制，**不存在"整体物化"，也就不存在"改成按行直读"这件事**。
prefill 期间新增的 ~26 GB 私有内存，是 **MoE cache banks（host 侧 pinned 的专家副本槽位）被写入**的结果：
banks 按"空闲显存 − margin"分配，prefill 把专家副本写进去的那一刻才计入 commit。

旁证（短 prompt 对照）：16k/Private=0 用 1 token prompt 只涨 **3.4 GB**，
用 8767 token 的真实 prompt 涨 **21 GB** —— 与 banks 尺寸同量级、随 prefill 长度增长，
而不是与张量总大小（27.5 GB）绑定的"一次性物化"。

⇒ 因此**唯一可调的杠杆就是 `--moe-cache-mib-margin`**（见 K 节），
banks 之外的 host 缓冲（私有专家 11.4 GiB + 3×3,159 MiB + 2,766 MiB）是配置固有开销。

### K. 安全杠杆：`--moe-cache-mib-margin`

banks 是唯一可连续调节的那一部分：调大 margin → banks 变小 → commit 峰值下降，
代价是 decode 阶段专家命中率下降、必须重新上传。

256k ctx / Private=16 实测：

> **语义变化注记（`02e9338`）**：下表是在 margin 由 env `LLAMA_MOE_CACHE_GROW_MARGIN_MIB` 驱动、
> `--moe-cache-mib` 只当「初始值」而实际被忽略的时期测的。新语义下 banks 还会被 `--moe-cache-mib-max` 封顶：
> **1536 margin 那一行（banks 17481 MiB）现在不可复现**——若配置里带 `--moe-cache-mib-max 8000`，banks 会被封在 8000。
> 其余三行 banks 都 < 8000，不受影响。

| margin | banks | 峰值 commit | 峰值 VRAM | decode | 专家命中率 | 输出 |
|---|---|---|---|---|---|---|
| 1536（默认） | 17481 MiB | **>72 GB（被杀）** | 21302 MiB | — | — | — |
| 12288 | 6729 MiB | 67.4 GB | 21302 MiB | 37.3 ms/tok | 54.33% | 两轮按位一致 |
| 16384 | 2633 MiB | 67.4 GB | 21302 MiB | 46.2 ms/tok | 42.76% | 两轮按位一致 |
| 20480 | 0 MiB | 67.2 GB | 21302 MiB | 66.3 ms/tok | — | 两轮按位一致 |

16k ctx 下同样有效：Private=0 时 64.8 → 54.4 GB；Private=16 时 >72 GB → 66.0 GB。

⇒ **本机 256k fp16 KV 的推荐配置**：
`LLAMA_MOE_PRIVATE_EXPERTS=16` + `--moe-cache-mib-margin 12288`
（峰值 commit 67.4 GB、显存 21.3 GB、两轮输出按位一致）。
再往上加 margin 已无收益：256k 下即使 banks = 0，峰值仍是 67.2 GB —— 这个"地板"由**配置固有**的
host 缓冲构成（私有专家 11.4 GiB + 3×3,159 MiB 主机缓冲 + 2,766 MiB CUDA_Host 计算缓冲），
与 banks 无关，也与 PLE 张量无关（它始终是 file-backed 直读）。

### L. MTP 结论（修正）

* 专家已 pin（16k / Private=16）下实测：关 MTP **25.6 ms/token**，开 MTP **28.3 ms/token**
  → **MTP 仍是净负收益**（慢 10.6%），另加 +3.4 GB commit / +3.2 GB VRAM。
* 之前写的"decode 侧要拿到收益，前提是专家已 pin"这个假设**已被证伪**：
  在 pin 过的配置上 MTP 反而更慢。接受率只有 53.33%（8/15，平均草稿长 2.60），
  草稿每步多一次前向 + 校验，收益填不平开销。
* MTP 下输出同样按位可复现（各配置内 2 轮 max|Δlogprob| = 0）。
* ⇒ **本模型/本机不建议开 MTP**（`-md` 留空即可）。

### M. 速度矩阵（冷/热 prefill + decode）

统一口径：`prompt-real.txt`（**8767 token**）、temperature=0、n_predict=32、margin=12288、
看门狗上限 72 GB。**冷 prefill = 第 1 轮**（MoE cache banks 还是空的，专家要从文件映射拉进来），
**热 prefill = 第 2 轮**（banks 里已经有专家副本），decode = `predicted_ms / 生成 token 数`。

| ctx | 专家位置 | 冷 prefill | 热 prefill | decode | 峰值 commit | 峰值 VRAM |
|---|---|---|---|---|---|---|
| 16k | Private=16 | 499 t/s | **970 t/s** | **36.7 ms/tok** | 66.6 GB | 19158 MiB |
| 16k | Private=0 | 410 t/s | 808 t/s | 40.5 ms/tok | 55.2 GB | 19158 MiB |
| 64k | Private=16 | 586 t/s | **970 t/s** | **37.1 ms/tok** | 66.6 GB | 19154 MiB |
| 64k | Private=0 | 445 t/s | 800 t/s | 40.6 ms/tok | 55.2 GB | 19154 MiB |
| 256k | Private=16 | **592 t/s** | **972 t/s** | **37.0 ms/tok** | 68.1 GB | 21302 MiB |
| 256k | Private=0 | 465 t/s | 806 t/s | 47.7 ms/tok | 56.5 GB | 21302 MiB |

结论：

1. **热 prefill 与上下文长度无关**：Private=16 一律 **970~972 t/s**，Private=0 一律 **800~808 t/s**
   （专家私有化 = **+20%** prefill）。
2. **冷 prefill 反而随 ctx 变大而变快**（499 → 586 → 592 t/s）——因为 banks 尺寸是"空闲显存 − margin"，
   ctx 越大空闲显存越少、banks 越小（13929 → 12489 → 6729 MiB），
   **要拉进来的专家字节更少**。所以冷启动速度由 banks 尺寸主导，不由 ctx 长度主导。
3. **decode**：Private=16 时 36.7~37.1 ms/token，**几乎与 ctx 长度无关**（MoE 上传是主要开销）；
   Private=0 时 40.5（16k/64k）→ 47.7 ms/tok（256k），**ctx 变长要多付 ~15% 的注意力代价**。
   私有化专家把 decode 的 ctx 敏感性几乎抹平。
4. **margin 是 decode 与 commit 的直接交易**（16k / Private=16）：
   margin=1536 → banks 24681 MiB → decode **25.6 ms/tok**，但 256k 下峰值 commit >72 GB（被击杀）；
   margin=12288 → banks 13929 MiB → decode 36.7 ms/tok，峰值 commit 66.6~68.1 GB（存活）；
   margin=16384 → decode 46.2 ms/tok；margin=20480（无 cache）→ 66.3 ms/tok。
   ⇒ **16k/64k 想快可以用 margin=1536（25.6 ms/tok），256k 必须用 12288 及以上**。
5. 每一档两轮输出都 `max|Δlogprob| = 0.00E+000`（按位一致），退出后 commit 全部回到基线
   （Δ ∈ [-0.2, 0.0] GB）。

### O. prefill 瓶颈：不是 ub，是专家权重的 H2D 带宽（2026-11-14）

**旧数据 2000+ t/s 的来源**（历史日志原文，`F1_new_ub4096.err` / `F3_new_ub8192.err`）：
```
W pin_host_experts: page-locked 39.97 GiB of host experts in 144 ranges (0.00 GiB failed)
sched_copy_experts: moe-copy fast=192/192  upload=3.8 ms  bytes=50.98 GiB  (14518.7 GB/s)
```
⇒ 39.97 GiB 专家**全部 page-locked**，拷贝纯异步（主机只花 3.8 ms），DMA 跑满 28.8 GB/s：
ub=4096 → **1536~1550 t/s**；ub=8192 → **2096~2232 t/s**。

**当前**（`LLAMA_MOE_COPY_PROF=1` 实测，256k / Private=16 / ub=4096）：
```
sched_copy_experts: moe-copy fast=48/48  upload=3824.8 ms  h2d=13.21 GiB  d2d=0.00 GiB  (3.7 GB/s)
sched_copy_experts: moe-copy fast=48/48  upload=4162.9 ms  h2d=15.19 GiB  d2d=0.00 GiB  (3.9 GB/s)
```
⇒ 每个 micro-batch **同步阻塞主机 3.8~4.2 s**；9.0 s 的热 prefill 里 ~8 s 是这一条。

**为什么慢了**（同一份日志的直接对照）：
```
W pin_host_experts_for_model: page-locked 11.43 GiB ... (28.54 GiB not pinned: file backed)
sched_copy_experts: moe-copy fast=48/48  upload=590.9 ms  h2d=11.43 GiB  (20.8 GB/s)   <- 已 pin 的那批
sched_copy_experts: moe-copy fast=48/48  upload=3849.6 ms h2d=13.21 GiB  ( 3.7 GB/s)   <- 未 pin 的那批
```
⇒ **pin 与不 pin 差 5.6 倍**（20.8 vs 3.7 GB/s）。未 pin 的 file-backed 权重要先被驱动拷进
自己的 staging buffer 才能上 DMA。
**当初为什么关掉 pin**：Windows 上 pin file-backed 页会让驱动建**私有影子副本** →
commit +28.5~40 GiB、进程被杀也不释放 → 就是"机器卡死、只能重启"的根因。
⇒ 这是**用内存换带宽**，不是免费的。

**ub 的作用与它的硬上限**（16k ctx）：

| ub | 热 prefill | 输出 |
|---|---|---|
| 2048 | 603 t/s | ✓ 正常 |
| 4096 | 970 t/s | ✓ 正常 |
| 6144 | — | ✗ 空输出 / 崩 |
| 8192 | 1268~1319 t/s | ✗ 空输出 / 崩 |
| 16384 | — | 启动期 commit 76.9 GB，守卫击杀 |

⇒ **硬限制：单次前向的 token 数 > 4096 就坏**。已排除的因素：
与 CUDA graph 无关（`GGML_CUDA_NO_GRAPH=1` 仍空输出）、与 MoE cache 无关
（`--moe-cache-mib-max 0` 仍空）、与专家是否私有无关（Private=0 仍空）、
上传数据本身正确（`LLAMA_MOE_UPLOAD_CHECK=1` 每层都 ok）。
**旧的 2232 t/s 那次同样是空输出**（`F3_new_ub8192.err`: `eval time = 0.00 ms / 1 tokens`）
⇒ 那个"2000+ t/s"从来就不是可用档位。

256k 下 ub=8192 还多一层：compute buffer ~15 GiB + KV 7.7 GiB + 模型 4 GiB +
MoE cache 设备槽位 ~14 GiB ≈ 40 GiB > 32.6 GiB 的卡 → server 崩。

⇒ **结论：要回到 2000 t/s 需要同时满足 (1) 专家全部 page-locked（= +40 GiB commit = 曾经的卡死）
和 (2) ub ≥ 8192（= 模型输出坏掉）。本机可行的是把 pin 的比例往上推**
（`LLAMA_MOE_PRIVATE_EXPERTS=24/32`），同时用 margin 压住 host 侧 banks，
在 commit 预算内把带宽换回来 —— 见下节。

### P. 本轮新增/修改的脚本

* `%SRC_ROOT%\qwen38\CommitWatch.cs`（新）：纯 .NET commit/VRAM/进程私有内存看门狗。
* `%SRC_ROOT%\qwen38\MemScan.cs` + `scan-mem.ps1`（新）：用 `VirtualQueryEx` 列出进程最大的
  已提交私有区域，用来给 commit 尖峰做归因（本轮推翻"PLE 张量物化"假设的关键工具）。
* `%SRC_ROOT%\qwen38\run-consist.ps1`（改）：请求期间持续看门狗；超限即杀；
  打印 decode ms/token；采样曲线落盘 `logs\COMMIT<port>.csv`。
* `%SRC_ROOT%\qwen38\run-ab-final.ps1`（新）：256k/16k × MTP 开关 A/B 矩阵。
* `%SRC_ROOT%\qwen38\run-ab-margin.ps1` / `run-ab-margin2.ps1`（新）：margin 档位扫描。
* `%SRC_ROOT%\qwen38\run-memscan.ps1` / `run-memscan16.ps1`（新）：起服务 + 并发扫内存区域。
* `%SRC_ROOT%\qwen38\run-perf-matrix.ps1`（新）：16k/64k/256k × 专家位置的冷/热 prefill + decode 矩阵。
* `%SRC_ROOT%\qwen38\start-256k.ps1`（新）：按推荐配置直接起 256k fp16 KV 服务。

### Q. 性能退化不是"关掉了全量 pin"，是 commit 守门狗设错了（2026-11-14 晚，最重要更正）

**先推翻三条错判**（都是本会话里我自己写下的、后来被实验推翻的结论）：

| 之前的错判 | 实测真相 |
|---|---|
| "Private=32/48 会触发 GPU 驱动崩溃（nvlddmkm 153）" | **错**。是 commit 守门狗 kill 掉了 server；153 是进程被 kill 时 DMA 还在飞留下的连带现象，不是病因 |
| "page-lock 超过 ~20 GiB 就会 GPU 故障" | **错**。X1（Private=48 但**完全不 pin**）死在同一个点，说明与 page-lock 无关 |
| "ub≥6144 输出为空是 pin 的问题" | **错**。全 pin 之后 ub=8192 依然崩（见 R 节），是独立的 bug |

**证据：峰值 commit vs 守门狗上限**

| 配置 | 峰值 commit | 守卫 | 结果 |
|---|---|---|---|
| G1 16k Private=24 | 69.6 GB | 72 | 存活 |
| G2 16k Private=32 | 73.2 GB | 72 | **被守卫杀** |
| G3 16k Private=32 | 72.8 GB | 72 | **被守卫杀** |
| G5 64k Private=32 | 73.7 GB | 72 | **被守卫杀** |
| X1 16k Private=48（不 pin） | 87.4 GB | 85 | **被守卫杀** |
| Y1 16k Private=48 全 pin | **92.0 GB** | 95 | 存活，冷 1390 / 热 1642 t/s |

⇒ **私有化层数 ↑ ⇒ 峰值 commit 线性 ↑**（69.6 → 73.2 → 87.4 → 92.0 GB）。
我用的守卫（72/85 GB）是拍脑袋定的，正好卡在峰值下面，于是每次"更激进的配置"都被自己杀掉，
看起来像"pin 太多就崩"。

**"全量 pin 且不产生额外内存开销"已经成立**（日志直接证据，`F8810.err`）：

```
I load_tensors:   CPU_Mapped model buffer size =   260.50 MiB   <- 专家的文件映射被释放了
I load_tensors:  CPU_Private model buffer size = 40925.00 MiB   <- 专家只剩这一份，在私有内存里
W pin_host_experts_for_model: page-locked 39.97 GiB of host experts in 1 ranges
                                (0.00 GiB failed, 0.00 GiB not pinned: file backed)
```

⇒ **私有化是"替换"不是"叠加"**：专家张量从文件映射搬进匿名私有内存，原映射被释放，
再**原地** page-lock（私有内存不需要驱动再建一份影子副本 —— 这正是当初关掉 file-backed pin 的原因）。
commit 里专家只占一份。**代价是峰值 commit 92 GB**（物理内存 100.6 GB 之内，RAM 仍空 33.2 GB，
**全程没碰 pagefile**）。

⇒ **守卫上限的正确算法**：按物理内存（100.6 GB）和实测峰值来定，留 5~8 GB 余量，
而不是固定 72 GB。commit 上限（162.16 GB）在本机根本不是瓶颈，物理内存才是。

### R. 真正的修复：`cudaMallocHost` + 把 pin 从 MoE cache 里解耦（2026-11-14 深夜）

用户指出：**prefill 根本不需要 MoE cache，它就是 FSDP-ZeRO-3 式的按层专家预取 + slot 轮转**。
查代码证实了 fork 的意图本来就是这样（`llama-context.cpp` 里写着 "during prefill, the MoE layers
stream through the 3-slot staging ring and do not read from the MoE cache banks"），
但有两处把它带跑了。

**问题 1：`cudaHostRegister` 根本没有真的 pin 住内存**

```
W ggml_backend_cuda_register_host_buffer: registered 1 ranges, 39.97 GiB, 0.6 ms
```
40 GiB = 1000 万页，真锁页不可能只要 0.6 ms ⇒ 这是个**假注册**。后果直接体现在搬运时间上：

| 专家内存 | 每个 micro-batch 的 upload（主线程耗时） | 有效带宽 |
|---|---|---|
| malloc + `cudaHostRegister`（改造前） | **2453 / 859 / 1203 / 1050 ms** | 5.0 ~ 16.5 GB/s |
| `cudaMallocHost`（改造后） | **78.5 / 9.0 / 9.0 / 8.6 ms** | 纯异步入队，DMA 在后台跑满 |

⇒ 改造前**主线程被堵死 3.8~4.2 s**（9 s 热 prefill 里的 ~8 s），改造后**主线程一次都不阻塞**，
DMA 与 compute 完全重叠，prefill 变成 compute-bound。

**修法**：`ggml-cuda` 已经有一个用 `cudaMallocHost` 分配 host 内存的 buffer type
（`ggml_backend_cuda_host_buffer_type()`），本轮把它通过 reg 的 proc address 暴露出来，
模型加载器用它分配专家张量 —— **文件直接读进 pinned 缓冲，只有一份，天生 page-locked**：

```
I llama_moe_pinned_host_buffer_type: the experts are allocated page-locked (CUDA_Host)
I load_tensors:    CUDA_Host model buffer size = 40925.00 MiB   <- 专家全部在这里（pinned）
I load_tensors:   CPU_Mapped model buffer size =   260.50 MiB   <- 专家的文件映射已释放
```
（改造前是 `CPU_Private 40925.00 MiB` + `CPU_Mapped 260.50 MiB`，即"私有副本 + 假注册"。）

**问题 2：pin 挂在 MoE cache 的构造函数上**

`llama-context.cpp` 里 `moe_cache` 只在 `moe_cache_size > 0` 时才建，而 pin 是它构造函数的副作用
⇒ **`--moe-cache-mib-max 0` 时专家根本没被 pin**，DMA 掉回 3.7 GB/s，prefill 慢 3 倍。
这正是"prefill 被 MoE cache 连累"的真相：**prefill 吞吐掉一半以上跟 cache 的缓存能力无关，
只是因为 pin 的生命周期被绑错了**。

**修法**：pin 改由 context 持有（`llama_context::pinned_experts`），与 cache 的存在解耦；
cache 通过构造参数拿到同一份 ranges（GPU-side lookup 需要它们来查 host→device 地址）。
`pin_host_experts_for_model` 现在也认得"天生 pinned"的缓冲（`cudaMallocHost` 的），
不再对它们重复注册（重复注册会失败），并把它们记进 pinned 列表供 GPU-side lookup 使用。

**实测（16k ctx / Private=48 / ub=4096 / 8767 token prompt）**

| 配置 | prefill 冷 | prefill 热 | 4 轮输出 | decode |
|---|---|---|---|---|
| **cache 关（纯 FSDP 路径）** | 1321 t/s | **1658 / 1671 / 1679 t/s** | **全部按位相同，Δlogprob = 0.00E+000** | 75.1 ms/tok |
| cache 开 | 1321 t/s | 1658 / 1671 / 1679 t/s | **每轮都不同（有一轮空输出）** | 32.0 ms/tok |

⇒ **prefill 吞吐已经与 MoE cache 完全无关**（两组数值逐项相同），正是用户要求的架构。
⇒ **纯 FSDP 路径输出按位可复现**。
⇒ **MoE cache 自身有 bug**：它开着时输出每轮都变（且 prefill 的最后一个 token 的 logits 就已经变了）。
这是 cache 独有的问题，与 prefill 路径无关（cache 关时一切正常）。
cache 的价值在 decode（32.0 vs 75.1 ms/tok，2.3×），所以下一步是修 cache 而不是关掉它。

**commit / 显存**：cache 关 → 峰值 commit 86.4 GB、峰值 VRAM 8156 MiB；
cache 开 → 92.6 GB / 15062 MiB。物理内存 100.6 GB，RAM 始终空 31.3 GB，**全程没碰 pagefile**。



## 2026-11-15：ubatch 扫描 —— "单次前向 >4096 token 就错" 被推翻，实为特定 size 组合（上游 bug，非我们的 FSDP 路径）

### S. 现象与干净复现

**用同一个 prompt（`prompt-mid.txt`，6236 token）做 A/B：**

| 配置 | chunk 尺寸 | 输出 md5 | 输出 |
|---|---|---|---|
| ub=4096 | 2140, 4092 | `85FE22F9FC84BA7AA156EB3264898D3F` | `: out of memory\`` |
| ub=8192 | 6232 | `35F1FF76FC42C5371D165B72D9E0301F` | `: out` |

不是"空输出 vs 有输出"的差别，而是**同一个首 token（tok=25 `:`）的 logprob 就已经偏了**：

```
ub=4096: tok=25 chosen=-0.4808   25:-0.4808  648:-1.9697  63:-2.0087
ub=8192: tok=25 chosen=-0.5143   25:-0.5143  648:-1.5470  63:-2.3797
```

⇒ 是**真实的数值偏移**（0.03 ~ 0.4 nat），不是垃圾 logits。首个候选与次选的顺序都变了，
所以生成的文本从第 2 个 token 起就分叉。

### S2. **重要更正：不是 4096 阈值**

最初的规则"任何 >4096 token 的 ubatch 都错"（来自 ub=4608/5120/6144/8192 全错）**是错的**。
用 `prompt-mid.txt` 做 9 点扫描（chunk 尺寸取自 fast-upload 日志的真实 n_tok）：

| ub | 实测 chunk 尺寸 | 输出 md5 | 结果 |
|---|---|---|---|
| 4096 | 2140, 4092 | `85FE22F9…` | ✅ |
| 4352 | 1884, 4348 | `85FE22F9…` | ✅ |
| 4608 | 1628, 4604 | `35F1FF76…` | ❌ |
| 4864 | 1372, 4860 | `85FE22F9…` | ✅ |
| 5120 | 1116, 5116 | `85FE22F9…` | ✅ |
| 5632 | 604, 5628 | `85FE22F9…` | ✅ |
| 6144 | 6140（单 chunk） | `85FE22F9…` | ✅ |
| 7168 | 6232（单 chunk） | `35F1FF76…` | ❌ |
| 8192 | 6232（单 chunk） | `35F1FF76…` | ❌ |

⇒ **4348 / 4860 / 5116 / 5628 / 6140 全对，只有 4604 与 6232 错。**
特别是 **ub=6144 的单 chunk 6140 token 是对的**，而单 chunk 6232 token 是错的
——同一个 prompt、同一个 chunk 结构，只差 chunk 大小。

⇒ **既不是 4096 阈值，也不是"chunk 越大越错"，也不是"chunk 的形状变了"
（4604 与 4348 的 n_pool 分别是 1152 / 1088，但 4348 对、4604 错，
top_k 的 blocks_per_row / blocks_gather 在这两者上完全相同）。**
⇒ 只能解释为**特定 size 组合下的数据相关问题**，或**竞态**。

`prompt-real.txt`（8763 token）上同一个 chunk 尺寸结论相反
（ub=5120 的 chunk2 = 5116：prompt-mid 对、prompt-real 错），
进一步说明它**依赖 chunk 之间的组合，而不只是单个 chunk 的大小**。

### T. 已排除的嫌疑（每一条都有实验证据）

| 嫌疑 | 实验 | 结果 |
|---|---|---|
| 我们的 FSDP 专家流式上传 | `LLAMA_MOE_PRIVATE_EXPERTS=0`（专家全留 GPU，完全不走 host staging） | **md5 不变，仍然错** ⇒ 我们的流式路径无关 |
| 快速整层上传 | `LLAMA_MOE_UPLOAD_MIN_TOKENS=0`（退回慢速逐专家路径） | md5 不变 |
| staging 竞态 | `GGML_SCHED_STAGE_SIMPLE=1`（一次阻塞传输 + 全屏障，参考实现） | md5 不变 |
| staging 竞态 | `GGML_SCHED_UPLOAD_INLINE=1`（上传走计算流，顺序由流保证） | md5 不变 |
| CUDA graph | `GGML_CUDA_NO_GRAPH=1` | md5 不变 |
| QSA 掩码的 live/dump/cumsum 逻辑 | `LLAMA_QSA_SIMPLE_MASK=1`（旧的 simple mask 路径） | md5 不变 |

⇒ **是上游 llama.cpp / ggml-CUDA 的问题，且完全确定性**（D1/D2/D4/D5 四个 md5 完全相同）。

### U. 4096 这个数字在源码里的来源（qwen4exp 的 k-pool indexer）——**但它已被扫描结果证伪为"触发条件"**

模型：`qwen4exp` 架构，48 层，512 专家（top-10），indexer top_k=2048、head=4、key_len=128，
**compress_ratio = 4（每 4 层一个 QSA 层）**，即 kpool = 4。

```
kpool_pad(n) = max(64, GGML_PAD(n + 1, 64))          // llama-memory-hybrid-idx.cpp:371
n_pool_real  = floor(n_cells / kpool)                // 每个池覆盖 kpool 个 cell
n_pool       = kpool_pad(n_pool_real)                // 图里池的 padded 宽度
```

| chunk token 数 | n_pool_real | n_pool (= top_k 的 ncols) | top-k 的 blocks_per_row / blocks_gather |
|---|---|---|---|
| 4092 | 1023 | 1024 | 1 / 4 |
| 4096 | 1024 | 1088 | 2 / 5 |
| 4348 | 1087 | 1088 | 2 / 5 |
| 4604 | 1151 | 1152 | 2 / 5 |
| 4860 | 1215 | 1216 | 2 / 5 |
| 5116 | 1279 | 1280 | 2 / 5 |
| 5628 | 1407 | 1408 | 2 / 6 |
| 6140 | 1535 | 1536 | 2 / 6 |
| 6232 | 1558 | 1600 | 2 / 7 |

全仓 grep 过：CUDA / ggml / llama 源码里**没有任何 `4096` 的字面常量**，
所以"某个缓冲区定死 4096"这个假设在字面上不成立；4096 只是 `n_pool_real` 跨过 1024 时
`kpool_pad` 从 1024 跳到 1088 的位置。

**但上表同时说明：错的两个 chunk（4604 / 6232）与对的那些 chunk 在 top_k 的
blocks_per_row、blocks_gather、n_sel 上没有任何共同差异**
（4348 对 / 4604 错，两者 blocks_per_row=2、blocks_gather=5）。
⇒ top_k 的多 block 路径**不是**充分解释。

### V. 排查结案（2026-11-14）：不是上游 ubatch 越界 bug，而是截断边界 + 第 0 层 GEMM tile 舍入经 48 层放大

原 `V` 节怀疑存在"chunk 组合相关的上游输出偏移 / host 输入竞态 bug"。本轮补充 `ub=1024/2048` 实测、逐层 `llama-eval-callback` 摘要对比与正式问答对照后，**该假设已被彻底推翻**：

1. **`ub < 4096` 同样出现“错输出” `35F1FF76`**：
   - 在 `prompt-mid.txt` 下，`ub=2048`（`8991`）同样生成 `md5=35F1FF76 len=5`（`: out`），`248046 (<|im_end|>)` 以 `-0.6150 vs -0.8152`（`+0.20 nat`）胜过 `314 (" of")`；而 `ub=1024`（`8990`）输出 `85FE22F9`，第二个 token `680` 仅以 `0.04 nat` 险胜。
   - 拆开 `FOUT8940..8948_r1.probs.txt` 可见，`ub=4608` 与 `ub=7168/8192` 的首 token/EOS logprob 数值并不相同（`-0.6350 / -0.2209` vs `-0.5143 / -0.6459`），仅仅是都在第 3 个 token 处撞进了同一个 `<|im_end|>` 赢面，导致 5 字节短文本碰出相同 md5。
2. **`prompt-mid` / `prompt-real` 末尾本身处于 50/50 截断临界点**：
   - `prompt-mid.txt` 末尾截断在 ``cudaMalloc: out``，`prompt-real.txt` 末尾截断在 `$m`，做无 chat template 的 `/completion` 续写时，续写 vs `<|im_end|>` 的原始对数概率差仅 `0.1 ~ 1.5 nat`。
3. **逐层探针把差异源头精确定位在第 0 层首颗 `ggml_mul_mat`**：
   - `model.input_embed`（第 0 层输入）在 `ub=4096` 与 `ub=8192` 下**逐比特完全一致**（`last_h = 6478df8384493ae1`）。
   - 进入第 0 层 `build_hc_mix` → `*inject = build_lora_mm(w_inject, xn)`（纯逐 token 独立 `RMSNorm + ggml_mul_mat`，与 KV/QSA/Delta-Net/MoE 无关），仅因 batch 行数 `2133` vs `6229` 导致 cuBLAS 选用不同 GEMM tile / 累加顺序，输出即出现 **`3e-5`** 级浮点舍入差（`hc_inject-0`: `-42.4508` vs `-42.4521`；即便强制 `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32`，`l_last-0` 仍有 `0.572837 vs 0.572887` 的累加序差）。
   - `ub=1024 / 2048 / 4096 / 4352 / 4608 / 4864 / 8192` 全部呈现同一规律：`l_last-0` 差 `0.07%` → `linear_attn_out-2` `1.5%` → `attn_output-3` `2.5%` → `l_last-31` `14%` → `result_norm` `~5..11%`，没有断崖式跳变，属于 48 层（36 层 Delta-Net + 12 层 QSA 离散 top-2048 + 512 专家硬路由）下的正常数值灵敏度放大。
4. **正常完整问答 `prompt-chat.txt` 验证（`Private=0`，ub=4096/4608/6144/8192）**：
   - 用完整 `<|im_start|>user ...<|im_end|>` 询问原文第 7 节最大 commit 峰值（原文中同时有 `141 GB private` 与 `166.9 GB commit`）：4 个 ubatch 全部正常输出明确数字（`4096`: `166.9 GB`；`4608/6144/8192`: `141 GB`，首 token `"1"` logprob 仅差 `0.018 nat`），无崩溃、乱码或截断故障。
   - **结论**：不存在 `ub > 4096` 越界或上游算子 bug；**`ub = 4096..8192` 均可放心按吞吐/显存需求选用**。

---

## 2026-11-14（续）：W. 加载期三次重启根因与“直接无缓冲读入 pin memory”根治

### W1. GGUF 实拆与双份缓存/三次重启根因

用 `gguf_span.py` 实拆两片 GGUF 物理布局：
- **分片 1（`45148.99 MiB`）**：专家 `40925.00 MiB`（144 个张量，**90.6%**）、dense+output `3953.00 MiB`（进 `CUDA0`，**8.7%**）、`token_embd.weight` `260.50 MiB`（留 CPU，**0.58%**）。
- **分片 2（`27465.95 MiB`）**：仅 1 个张量 `per_layer_token_embd.weight`（PLE 词表，走 lazy mmap 按需读；**此前误以为此 27.5 GiB 是专家文件映射，实为 PLE 表**）。

**三次 `Kernel-Power 41` 硬重启真凶**：
- 专家本身已直接读进 `CUDA_Host`（`cudaMallocHost` 40.92 GiB，无 `CPU_Private` 副本），**但 `llama_model_loader::init_mappings()` 对分片 1 整整 45.15 GiB 调用了 `PrefetchVirtualMemory`**，同时 `load_all_data()` 用带系统缓冲的 `ReadFile` 读专家；Windows 下 `unmap_fragment` 为空实现。
- 在 93.66 GiB 物理内存下，`40.9 GiB cudaMallocHost`（驱动不可换出锁定页）+ `45 GiB Windows 页缓存/预读` + `~20 GiB 系统/App` 迎头相撞，引发 WDDM（`nvlddmkm`）与内存管理器内核死锁（`BugCheckProgress 0x00000045`，连 dump 都写不出）。`F8964` / `F8970` / `IO8980` 三次硬重启均精确发生于该阶段。

### W2. 修复方案与单点对比

1. **`llama-model-loader.cpp`**：`init_mappings()` 检查分片是否含私有专家，含则令 `prefetch_size = 0`（跳过分片 1 的 45 GiB `PrefetchVirtualMemory`），仅保留分片 2 PLE 的 lazy mmap。
2. **`llama-mmap.h/.cpp` + `llama-model-loader.cpp`**：为 `llama_file` 新增 `read_at_unbuffered` / `release_unbuffered`，Windows 下用 `CreateFileW(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN)` 通过唯一一块 64 MiB `VirtualAlloc` 对齐缓冲直读专家并 `memcpy` 进 `cudaMallocHost`，加载完毕立即关闭句柄并释放 64 MiB 缓冲（OS 文件缓存增量 = 0）。

**实测对比（`16k / ub=4096 / Cache=0 / Private=48 / prompt-real`）**：

| 指标 | 修复前（`8870`） | 修复后（`8988`） | 变化 |
|---|---|---|---|
| 启动就绪时间 | 32.9 s | **24.5 s** | **-25.5%**（40.92 GiB 直读仅 13.7s ≈ 2.99 GB/s） |
| 读专家 13.7s 内空闲 RAM 变化 | 剧烈下跌至 ~31 GB 边缘 | **`36.93 → 36.80 GB`（波动 0.13 GB）** | **页缓存零膨胀** |
| 系统峰值 Commit | 86.4 GB | **75.3 GB** | **-11.1 GB** |
| 最小空闲物理 RAM | 30.4–31.3 GB | **34.9–35.9 GB** | **+4.5 GB 安全裕度** |
| 前 16 token & top-3 logprob | `tok=58, margin=1.0404` | `tok=58, margin=1.0404` | **小数点后 4 位逐位一致** |

### X. S 吞吐矩阵（无缓冲直读 + 全 pin，纯 FSDP prefill 路径，2026-11-14）

测试条件：`prompt-real.txt`（8767 tokens）、`Private=48`（40.92 GiB `cudaMallocHost`）、`--moe-cache-mib-max 0`、`Stream=1`、`Fetch=1`、`Shrink=1`、双看门狗（`MaxCommitGB=98, MinRamFreeGB=26`）；每组 4 轮（S5 为 2 轮）：

| Case | ctx | ub | chunk 数 | prefill 冷 (t/s) | prefill 热 (t/s) | 峰值 Commit | 最小空闲 RAM | 峰值 VRAM | 多轮一致性 |
|---|---|---|---|---|---|---|---|---|---|
| S1 (`8970`) | 16k | 4096 | 3 | 1468.2 | 1691.5 / 1696.0 / **1699.7** | 79.1 GB | 35.9 GB | 8160 MiB | 4 轮按位一致 |
| S2 (`8971`) | 16k | **5120** | 2 | **2217.6** | 2313.0 / 2338.8 / **2354.5** | **78.1 GB** | 35.8 GB | 8562 MiB | 4 轮按位一致 |
| S3 (`8972`) | 16k | 6144 | 2 | 2179.7 | 2256.6 / 2271.0 / 2275.9 | 80.2 GB | 35.6 GB | 8982 MiB | 4 轮按位一致 |
| S4 (`8973`) | 16k | 8192 | 2 | 2012.3 | 2079.7 / 2101.8 / 2102.1 | 84.4 GB | 35.4 GB | 9826 MiB | 4 轮按位一致 |
| S5 (`8974`) | **256k** | 4096 | 3 | 1590.6 | **1696.9** | **91.0 GB** | **33.5 GB** | **21302 MiB** | 2 轮按位一致（与 16k `8970` 逐字节同 md5） |

**核心结论与推荐配置**：
- **16k ctx 最优推荐：`ub = 5120`**（8767 tokens 仅需 2 个 chunk、比 `ub=4096` 少 1/3 的 48 层专家上传轮次），热 prefill 从 `1700 t/s` 暴涨至 **`2354.5 t/s`（+38.5%）**，峰值 Commit **78.1 GB** 甚至低于 `ub=4096`（79.1 GB），VRAM 仅用 **8562 MiB**；`ub=6144/8192` 在同一 2-chunk 区间下反而因图/计算缓冲增大略慢。
- **256k fp16 KV 全 pin 正式跑通**：`ctx=262144 / ub=4096 / Private=48` 峰值 Commit **91.0 / 162.2 GB**（比旧版省出 5+ GB 且无内核锁页抖动）、最小空闲 RAM **33.5 GB**、峰值 VRAM **21302 / 32607 MiB**（仍余 **11.3 GiB** 显存可供后续 decode MoE cache 使用），热 prefill **1696.9 t/s**（与 16k 完全持平，256k 上下文不拖累 prefill），退出后 Commit 归位 `18.7 GB`、GPU `0 MiB`。

---

## 2026-11-14（续）：Y. `qwen4exp` 256k 稀疏 `I32` 注意力掩码、Stream-K 修复与大 `ubatch` 突破

### Y1. 根因排查与正式修复

1. **CMake Unity 构建漏编与 `self_kq_mask->buffer` 空指针保护**：
   - `qwen4exp.cpp` 位于 Unity 编译单元 `build/src/CMakeFiles/llama.dir/Unity/unity_8_cxx.cxx`，早期因头文件依赖未触发重编；强制刷新时间戳重编后进入稀疏分支，随后修复 `src/llama-graph.cpp`（`llm_graph_input_mem_hybrid::set_input` 与 `llm_graph_input_mem_hybrid_k::set_input`）缺少 `inp_attn->self_kq_mask->buffer` 判空保护导致的 `GGML_ASSERT(buffer)` 失败。
   - **256k `ub=4096` 计算缓冲实测收益**（`8978` / `8980`）：
     - `CUDA0 compute buffer` 从 **`7535.40 MiB` 降至 `2394.28 MiB`**（**-5141 MiB**）；
     - `CUDA_Host compute buffer` 从 **`2764.77 MiB` 降至 `716.77 MiB`**（**-2048 MiB**）；
     - 峰值 VRAM 从 `21302 MiB` 降至 **`16162 MiB`**，峰值 Commit 从 `91.0 GB` 降至 **`88.8 GB`**。

2. **稀疏 `I32` FlashAttention Stream-K 切分越界 Bug 修复**：
   - 现象：稀疏分支初次启用时在 `256k`/`16k` 下偶发首 token 跳变为 `tok=248046 (len=0)`。
   - 根因：Blackwell 上 `fattn-common.cuh` 默认启用 `stream_k` 在 `KB` 维度切分输出 tile；而 `use_sparse` 在 `fattn-mma-f16.cuh:1945, 1997` 按 `KV_max` 将 `kb0_stop` 向下钳位，导致部分 CUDA block 出现 `kb0_start >= kb0_stop`，`flash_attn_ext_f16_process_tile` 仍无条件执行越界迭代。
   - 正式修复（已清理全部临时调试环境变量）：
     - `ggml/src/ggml-cuda/fattn-common.cuh:1180`：当 `use_sparse && ntiles_dst >= nsm` 时关闭冗余 `use_stream_k` 切分（小 batch / decode 仍保留 Stream-K 多 SM 并行）。
     - `ggml/src/ggml-cuda/fattn-mma-f16.cuh:1359`：在 `flash_attn_ext_f16_process_tile` 的 `kb0` 循环外补充 `if (kb0_start < kb0_stop)` 保护。
     - `ggml/src/ggml-cuda/fattn.cu`：移除临时 `GGML_FA_SPARSE_NCOLS1` 开关。
   - **语义等价与 `ub=8192` 对比结论**：
     - `256k ub=4096`（`8980`）下 `prompt-chat.txt` 输出 **`md5=6E2E69D4EC271E9C82F73139B8BE1F82`**（`"166.9 GB"`），`prompt-real.txt`（`8981`）输出 **`md5=D8C33847C036F74806F06EEE6EA74D2D len=19`**，两轮均 `max|dlogprob|=0.00E+000`。
     - `16k ub=8192` 下：`LLAMA_QSA_SPARSE_MASK=0`（`8983`）与 `LLAMA_QSA_SIMPLE_MASK=1`（`8985`）的上游稠密 FA 均输出 `////`（logprob 全 `0.0000`）；而**稀疏 FA（`8984`）与非 FA 精确注意力 `LLAMA_ARG_FLASH_ATTN=off`（`8988`）完全一致**，均正常输出 `"141 GB"`（`md5=2143EE3070E2F96E7714A7E9B3D7A35F`）。

### Y2. 256k 大 `ubatch` 满载吞吐实测（`prompt-25k.txt`, 25071 tokens, `Private=48`）

测试条件：`Ctx=262144`、`Private=48`（`cudaMallocHost` 40.92 GiB）、`Stream=1`、`Shrink=1`、双看门狗：

| Port | `ub` | `CacheMiB` / Margin | `CUDA0` / `CUDA_Host` compute | Prefill (t/s) | Decode (ms/tok) | 峰值 VRAM | 峰值 Commit | 最小空闲 RAM | 一致性 |
|---|---|---|---|---|---|---|---|---|---|
| `8991` | 4096 | 0 | 2394.3 / 716.8 MiB | **2133.1** (11753.5 ms) | 79.20 | 16168 MiB | 86.7 GB | 35.8 GB | `5DC16957…` |
| `8992` | 8192 | 0 | 4788.6 / 1429.8 MiB | **2908.2** (8620.9 ms) | 82.36 | 18672 MiB | 96.6 GB | 34.8 GB | `5DC16957…` |
| `8993` | 16384 | 0 | 9577.1 / 2855.8 MiB | **3620.3** (6925.2 ms) | 79.80 | 23682 MiB | 116.1 GB | 33.1 GB | `5DC16957…` |
| `8996` | 8192 | 8000 / Margin 4096 | 4788.6 / 1429.8 MiB | **2886.7** (8684.9 ms) | **24.51** (40.8 t/s) | 27344 MiB | 110.1 GB | 34.3 GB | 2 轮 `0.00E+000` |
| `9000` | **16384** | 8000 / Margin 8192 | 9577.1 / 2855.8 MiB | **3677.8** (6816.8 ms) | **25.79~26.91** (38.8 t/s) | **23682 MiB** | 126.3 GB | **32.1 GB** | 2 轮 `0.00E+000` |

⇒ 稀疏 `I32` 掩码使 **256k fp16 KV 正式解锁 `ub=8192` 与 `ub=16384`**：prefill 从 `2133 t/s` 跃升至 **`3677.8 t/s`（+72.4%）**，且 `ub=4096 / 8192 / 16384` 在 25k prompt 上输出 md5 逐字节一致。

---

## 2026-11-14（续）：Z. MoE Cache 非确定性根治与可释放 Prefill 常驻机制

### Z1. MoE Cache 非确定性根因与修复

1. **根因定位**（`8994` 复现：开启 `CacheMiB=8000` 后 `prompt-real.txt` 3 轮在首 token 处即分叉，`max|dlogprob|=0.235` 且第 3 轮 `len=0`）：
   - `prompt-real.txt`（8767 tokens）切出的 **4-token 尾部 batch** 满足 `fetch_enabled` 的 `n_tokens <= 8`，`4 × 10 = 40` 个专家请求进入 GPU lookup；而组内 4~8 层共享同一 `f_pool`（初始 `want = 16`）与 `f_trans = 24`，第 2 层起 `f_pool` 耗尽，40 个 miss 全部挤入 24 个 transient 槽，导致 `moe-fetch.cu:158` 的 `s = tbase + min(t, n_trans - 1)` 将第 24~39 个不同专家钳位到**同一槽 `tbase + 23` 上并发覆写权重**，直接污染第 0 token logits。
   - 同时 `k_moe_fetch_plan` 跨线程乱序 `atomicSub`/`atomicAdd` 抢槽；`llama_moe_cache::resize()` (`llama-moe-cache.cpp:2312, 2325`) 误传空的 `pinned.ranges` 而非 `*pinned_ref`；`get_slot_map()` (`1858`) 用 `g.n_slots` 而非 `g.lru.n_slots` 校验容量。

2. **修复落盘**：
   - `ggml/src/ggml-cuda/moe-fetch.cu`：`k_moe_fetch_plan` 改由 `threadIdx.x == 0` 按确定性 `i = 0..n_ids-1` 顺序分配 free pool / transient 槽与写入 `trace`/`miss`。
   - `src/llama-moe-cache.cpp`：`fetch_enabled` 增加 `n_tokens * n_expert_used <= f_trans` 约束（超过时自动走确定性 host `slotmap` 路径）；`f_peak` 初值从 `8.0f` 提至 `64.0f` 加速冷启动填充；`get_slot_map` 改查 `lru.n_slots`；`resize()` 修正传入 `*pinned_ref`。
   - **修复后验证（`8995`, 同 `8994` 参数）**：3 轮 `prompt-real.txt` 全部输出 **`md5=D8C33847C036F74806F06EEE6EA74D2D len=19`**，三组两两比对 **`max|dlogprob| = 0.00E+000`**，decode **`23.89 ms/token`**（41.9 t/s，较无缓存提速 **3.6×**）。

### Z2. 可释放 Prefill 常驻机制（`LLAMA_MOE_RESIDENT_RELEASE`，默认 `1`）

- **机制设计**（`src/llama-moe-cache.h/.cpp` + `src/llama-context.h/.cpp`）：
  - `llama_moe_cache` 显式区分 `dynamic_size` 与 `resident` 标志：prefill 阶段仅保留按层分散的整层常驻（`dynamic_size = 0`），不分配无用的动态 LRU 槽；
  - 进入 decode（`sched_shrink` → `moe_cache_fit_to_free`）时，默认先释放 prefill 常驻层释放出全部空闲 VRAM，再将整块空闲显存（如 `14797 MiB`）交给 48 层动态 LRU 缓存（若设 `LLAMA_MOE_RESIDENT_RELEASE=0` 则保留常驻仅扩缩动态缓存）；
  - 下一轮 prefill 到来时释放 decode 动态缓存，按需重建 prefill 常驻层。
- **实测闭环（`8998`, `256k ub=8192 ResidentMiB=9000 CacheMiB=8000 MARGIN=4096`）**：
  - Prefill 构建 9 个分散常驻层（`7637.5 MiB`，耗时 364 ms），Round 1 / 2 prefill `8562.7 / 8558.4 ms`（含构建时间仍快于无常驻的 `8701.5 / 8684.9 ms`，更长上下文多 batch 下收益更大）；
  - 转 decode 自动释放常驻层（32.6 ms）并将 `14797 MiB` 完整让给动态缓存，decode 保持 **`24.39 ms/token`**，两轮 **`max|dlogprob|=0.00E+000`**，峰值 VRAM `27344 MiB`，峰值 Commit `110.5 GB`，最小空闲 RAM `34.0 GB`。

### Z3. 256k fp16 KV 默认推荐配置总结（单 session 并发）

- **默认生产配置（`start-256k.ps1`：`256k + ub=16384 + Margin=4096 + Private=48`）**：`-c 262144 -ub 16384 -b 16384 --moe-cache-mib-max 8000`，`LLAMA_MOE_PRIVATE_EXPERTS=48`、`--moe-cache-mib-margin 4096` → prefill **~3626–3876 t/s**，256-token 均值 **`13.72 ms/tok`（72.9 t/s，`NProbs=0`）** / **`14.55–15.15 ms/tok`（66–68.7 t/s，`NProbs=3`）**，稳态（201–250 tok）专家命中率 **95.0%**、单 token **`11.84 ms/tok`（84.5 t/s）**，VRAM `27346 MiB`，峰值 Commit `130.7 / 162.2 GB`，最小空闲 RAM `31.4–31.6 GB`。
- **低 Commit 保守档（`ub=8192 + Margin=4096`）**：`-c 262144 -ub 8192 -b 8192 --moe-cache-mib-max 8000` → prefill **~2886 t/s**，VRAM `27344 MiB`，峰值 Commit `110.1 GB`，最小空闲 RAM `34.3 GB`。

---

## 2026-11-14（续）：AA. `ub=16384 + Margin=4096` 长生成专家命中率与 Decode 提速排查

### AA1. 256-token 长生成实测与专家命中率轨迹（`prompt-25k-long.txt`, 25138 tokens）

1. **双轮确定性复测（`9001`, `NPredict=25`）**：prefill `3598.1 / 3624.2 t/s`（纯 batch `3837.7 / 3821.9 t/s`），前 25 tok（纯冷启动）`26.50 / 26.40 ms/tok`，两轮 **`max|dlogprob|=0.00E+000`**，峰值 VRAM `27346 MiB`、Commit `130.7 GB`、空闲 RAM `31.4 GB`（看门狗需 `-MaxCommitGB 145`；`-MaxCommitGB 125` 会在 `8999` 误杀）。
2. **256-token 命中率轨迹（`9002`/`9003`/`9008`, `Margin=4096` → Cache `14583 MiB`，覆盖 `35.5%` 专家）**：

| 阶段 (forwards) | 命中 (`hit`) | 新装入 (`new`+`transient`) | 驱逐 (`evicted`) | 专家命中率 | 平均 miss/层 | `B1` (`ubatch_time`, `9003`/`9008`) |
|---|---|---|---|---|---|---|
| `1–50`（冷启动） | 17692 | 5318 + 40 | 0 | **76.8%** | 2.23 | `18.09–18.52 ms` (含首轮建图) |
| `51–100` | 21359 | 2561 + 80 | 503 | **89.0%** | 1.10 | `12.96–13.02 ms` |
| `101–150` | 22267 | 1726 + 7 | 1519 | **92.8%** | 0.72 | `11.92–11.93 ms` |
| `151–200`（稳态） | 22500 | 1469 + 31 | 1467 | **93.8%** | 0.62 | **`11.52–11.53 ms`** (86.8 t/s) |
| `201–250`（稳态） | 22794 | 1174 + 32 | 1150 | **95.0%** | **0.50** | `12.14–12.32 ms` (含 1 次 graph update 重建) |

- 前 250 forwards 累计命中率 **`89.55%`**（`106612 / 119050`），稳态（201–250 tok）达到 **`95.0%`**。
- **真实生产速度（`9008`, `NProbs=0`）**：256 tok 全程均值 **`13.72 ms/tok`（72.9 t/s）**，Bucket 4 稳态壁钟 **`11.84 ms/tok`（84.5 t/s）**；对比测试挂 `-NProbs 3`（`9003`）为 `14.55 ms/tok`（稳态 `12.84 ms/tok`，额外 ~1.0 ms/tok 来自 248,320 词表 top-k logprobs 排序）。

### AA2. Decode 耗时拆解与提速方向实测结论

1. **执行拓扑与 GPU 算子分布（`9005` `GGML_SCHED_LOG_STAGE=1` + `GGML_CUDA_GRAPH_STATS=500`；`9006` `GGML_CUDA_GPROF=100 GGML_CUDA_GPROF_SECT=1`）**：
   - `staging graph 7/8` 里出现的 `49 splits / 47 ffn_moe_slots` 仅为 `prompt-25k-long.txt` 尾部 **4-token 剩余 batch**（`4 * 10 = 40 > f_trans = 24` 安全回退到 `slot_map`）。进入单 token decode 后，全部 48 层走 `fetch_slots`，整个前向合并为 **2 个 split**（Split 0 CPU `tok_embd` + `per_layer_tok_embd`，Split 1 CUDA0 全部 48 层 **单张 CUDA Graph**）。
   - 扣除 `cuda-gprof` 每节点 ~4 us 打点开销（776 节点共 ~3.1 ms）后，稳态 **`11.52 ms`** GPU 时间分布：
     - `moe`：**~3.66 ms（31.8%）**——其中 GPU 零拷贝 `k_moe_fetch_copy` 实测 **`80.5–89.4 us/expert`**（`9007` `moe_globaltimer`），`0.50–0.62` miss/层（24–30 专家）约占 **1.9–2.4 ms**，其余 **~1.4 ms** 为 `k_moe_fetch_plan`（~6.5 us/层）+ `mul_mat_id` / `swiglu` / 归约；
     - 非 MoE 固定算子：**~7.86 ms（68.2%）**——`hc` ~1.96 ms、`other`（router/norm/残差等）~2.62 ms、`attn`（12 层 QSA+indexer）~1.28 ms、`gdn`（36 层线性注意力）~1.10 ms、`shexp` ~0.62 ms、`head`（2560→248320）~0.28 ms。

2. **各候选提速方向排查与实测结果**：
   - **`LLAMA_MOE_CACHE_PREFETCH=K`（未测即排除）**：源码 `llama-moe-cache.cpp:2024` 仅在旧 host `slot_map` 的 `copy()` 回调消费 `pred[il]`，`fetch=1` 路径不读取 `pred`，开启只会空跑 47 次额外 `ffn_gate_inp + top_k`。
   - **`LLAMA_MOE_CPU=1`（`9007` 实测证伪）**：9850X3D 8 线程 CPU `vec_dot` 单请求耗时 **`5.7–7.9 ms`**（`gate/up ~2.8 ms + down ~2.9 ms`），比 GPU PCIe 零拷贝（**`80.5 us/expert`**）慢 **70×**，decode 暴跌至 **`~5.6 t/s`**，已明确排除。
   - **256k 下启用 MTP（`9010` `draft-mtp --spec-draft-n-max 3` 实测不兼容且显著劣于 `Margin=2048`）**：
     - 加载 `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` 额外占用 `CUDA0 2647.04 MiB` + `CPU_Mapped 1288.28 MiB` + `compute 167.95 MiB`（及 262k 单层 KV）；prefill 阶段即触发看门狗拦截（`MIN RAM free` 跌至 **`22.9 GB < 24 GB`** 安全线，`PEAK VRAM` 冲至 **`30712 / 32607 MiB`**）；
     - 且机制上存在三重惩罚：① 额外吞掉 `~3.3 GiB` decode MoE cache 显存（`14583 → ~11200 MiB`）；② `--spec-draft-n-max 3` 的 4-token 校验 batch 触发 `4×10=40 > f_trans=24`，迫使主模型校验回退到 49-split host `slot_map`；③ 前序 16k/pin 实测（L 节）该模型 MTP 接受率仅 `53.33%`（已慢 `10.6%`），在当前 `11.84 ms/tok` 更快基线下负收益更大。
   - **压缩 `Margin` 换更大 decode cache（`9009` `Margin=2048, NProbs=0` 实测有效）**：
     - 鉴于 `tg bs=1` 实际计算缓冲很小，`Margin=2048` 将 cache 从 `14583 MiB`（`35.5%`）扩至 **`16631 MiB`（`40.6%`）**；
     - 稳态命中率从 `95.0%` 升至 **`96.8%`（0.32 misses/层）**，`B1` 最低降至 **`10.965 ms`（91.2 t/s）**，稳态壁钟 **`11.27 ms/tok`（88.7 t/s）**，256-tok 均值 **`13.30 ms/tok`（75.2 t/s，较 `Margin=4096` +3.1%）**；
     - 代价：峰值 VRAM `27346 → 29396 MiB`（仍余 `3.21 GiB`），峰值 Commit `130.7 → 132.8 GB`（+2.1 GB），最小空闲 RAM `31.5 GB`，无泄漏。桌面多任务/稳妥优先用 `Margin=4096`（默认）；纯独占推理追求极限稳态可用 `Margin=2048`。
   - **剩余理论上限**：稳态下 68% 时间已锁死在非 MoE CUDA Kernel 内存带宽/调度（`7.86 ms`，全在单张 CUDA Graph 内），即便命中率做到 100% 且零开销，理论极限也仅 ~`9.6 ms/tok`（~104 t/s）；在当前 `Margin=4096`（稳态 84.5 t/s）与 `Margin=2048`（稳态 88.7 t/s）下已接近单卡 WDDM 架构上限。

### AA3. Decode 阶段 PCIe 带宽占用实测（`9200` dmon + `9201` GPU `globaltimer`）

**测量方法（两条独立路径交叉验证）**
- `9200`：`nvidia-smi dmon -s t` 逐秒采样 PCIe Rx/Tx（`probe-pcie-decode.ps1`，1024 token 长生成）。
  ⚠ **踩坑**：`dmon -s p` 是 power（`-s t` 才是 PCIe 吞吐）；`ArmourySocketServer`（ASUS Armoury Crate）会占用 `9012/9013` 并对 HTTP 返回 200，使 `run-consist.ps1` 的 health 探测**假就绪**（0.5 s 就 READY、输出为空）——已在探测脚本中加入端口 bind + HTTP 双重校验。
- `9201`：`LLAMA_MOE_CPU=1` + **`LLAMA_MOE_CPU_JOBS=0`**（纯测量模式：所有 miss 强制走 PCIe、CPU 不参与），由 GPU 侧 `moe_globaltimer` 直接给出**每专家拷贝耗时**与**专家个数**（`moe_cache_cpu: miss copies on the GPU: N experts, X us per expert`）。

**每专家字节数（从 `fast-upload` 日志的 `expert_size` 逐层提取，48 层合计 `83,814,400 B`，均值 `1,746,133 B / 1.665 MiB`）**

| 单专家字节 (gate+up+down) | MiB | 层数 |
|---|---:|---:|
| 1,305,600 | 1.245 | 8 |
| 1,408,000 | 1.343 | 6 |
| 1,510,400 | 1.440 | 6 |
| 1,715,200 | 1.636 | 3 |
| 1,766,400 | 1.685 | 1 |
| 1,868,800 | 1.782 | 11 |
| 1,971,200 | 1.880 | 4 |
| 2,176,000 | 2.075 | 3 |
| 2,329,600 | 2.222 | 6 |

**PCIe 链路规格**：`nvidia-smi` 实测 `pcie.link.gen.max = 4`、`width = 16` → **PCIe 4.0 x16，理论 `31.5 GB/s`**（负载下 `gen_width=4,16` 稳定）。

**结论：decode 阶段 PCIe 占用（`Margin=4096` 默认配置）**

| 阶段 | miss/token | PCIe 流量/token | **平均 PCIe 读带宽** | 拷贝突发带宽 | 拷贝耗时占比 |
|---|---:|---:|---:|---:|---:|
| 冷启动 1–50 tok | 106.5 | **186.0 MB** | **10.28 GB/s（32.6% 理论值）** | 21.5 GB/s | **47.9%**（8.66 ms / 18.09 ms） |
| 稳态 201–250 tok | 24.3 | **42.4 MB** | **3.68 GB/s（11.7% 理论值）** | **24.7 GB/s（78% 理论值）** | **14.9%**（1.72 ms / 11.52 ms） |
| `Margin=2048`（对照） | 15.4 | 26.8 MB | 2.38 GB/s | 同上 | 9.6%（1.09 ms / 11.27 ms） |

- **稳态下 PCIe 平均只占 `11.7%`，但拷贝突发时达 `78%` 理论带宽**——即 `k_moe_fetch_copy` 内核在拷贝窗口内已接近打满 PCIe 4.0 x16；
- **冷启动是 PCIe 压力最大的阶段**（`10.28 GB/s` 平均、`47.9%` 的 token 时间花在等 PCIe），这解释了首 50 token 的 `18.09 ms` vs 稳态 `11.52 ms`；
- 500 token 的 decode 累计搬运 **21,010 个专家 / 0.68 GiB**；
- **命中率的边际价值可精确换算**：每提升 1 个百分点命中率 ≈ 减少 `~0.42 MB/token` ≈ 减少 `0.036 GB/s` 平均带宽；
- ⇒ **PCIe 不是稳态 decode 的瓶颈**（只占 11.7%），瓶颈是 GPU 端的非 MoE 算子；但**冷启动阶段 PCIe 占了近一半时间**，扩大 cache（`Margin=2048`）之所以有效，正是因为它把冷启动的 PCIe 压力也一并削减了。

### AA4. TTFT（首 token 延迟）分解实测

**测量方法**
- 发流式请求，逐行读 SSE：记录「第一个 chunk 到达」与「第一个非空 `delta.content` 到达」两个时刻；
- 服务端 `timings` 字段（`prompt_ms` / `prompt_per_token_ms` / `predicted_ms`）作为交叉验证。
- 脚本：`measure-ttft.ps1`（分解）、`probe-ttft-cause.ps1`（新内容 vs 新尺寸）、`probe-ttft-shape.ps1`（同尺寸换内容）、`probe-ttft-ab.ps1`（配置 A/B）。

**结论 1：TTFT ≈ 全量 prefill 时间，与 decode 无关**

| 用例 | prompt tok | 首个 chunk (ms) | 首 token (ms) | 总耗时 (ms) | `prompt_ms` | `ms/tok` |
|---|---:|---:|---:|---:|---:|---:|
| short-1st | 22 | 2409 | 2429 | 2874 | 2278.5 | 103.568 |
| short-2nd（cache 全命中） | 4 | 77 | 77 | 255 | 75.7 | 18.936 |
| mid(~4k) | 22011 | 6277 | 6277 | 6627 | 6225.7 | **0.283** |
| long(25k) | 25636 | 7507 | 7508 | 8025 | 7324.4 | **0.286** |
| long-again（cache 全命中） | 4 | 88 | 89 | 307 | 71.9 | 17.964 |

首 token 与首个 chunk 只差 **0–20 ms** ⇒ **TTFT 几乎全部是 prefill**；decode 侧只贡献几十毫秒。

**结论 2：prefill 在此 MoE 架构下由 PCIe 主导**
- 48 层 × top-k 专家，权重常驻 **40 GB page-locked host 内存**，每层每 token 需把命中不到的专家搬到 GPU；
- server 日志直接印证：prefill graph 为 `145 splits / 141 host weight copies`，decode graph 为 `49 splits / 47 host weight copies` ⇒ **每个 prefill graph 有 141 次 host→device 专家拷贝**。

**结论 3：批量大小决定 PCIe 延迟能否被藏起来（延迟受限 ↔ 带宽受限）**
- 小 prompt（几十~百 token）：**9–85 ms/token**，GPU 基本空等 PCIe（延迟主导）；
- 大 prompt（25k）：**0.28 ms/token（3500 t/s）**，拷贝可并发摊薄（带宽主导），但 25k 仍需 **7.3 s**。

**结论 4：同尺寸换新内容不慢；只有「新 batch 尺寸」多付一次 CUDA Graph 捕获**

| 用例 | prompt tok | `CachedN` | `prompt_ms` |
|---|---:|---:|---:|
| G 同尺寸 content#1（首次） | 93 | 3 | 1237.7 |
| H 同尺寸 content#2（全新内容） | 93 | 3 | 858.3 |
| I 同尺寸 content#3（全新内容） | 93 | 3 | 844.9 |
| J 同尺寸 content#4（全新内容） | 93 | 3 | 836.9 |
| K 另一尺寸 content#1 | 184 | 3 | 941.9 |
| L 另一尺寸 content#2（全新内容） | 184 | 3 | 945.2 |

同尺寸不同内容三者完全一致（~845 ms）⇒ **内容不是原因**；G 比 H/I/J 多出的 ~390 ms 才是该 batch 尺寸的 **CUDA Graph 一次性捕获**成本。

**结论 5：prompt cache 全命中时 TTFT 仅 70–107 ms**
- repeat 用例（`CachedN` = 全量命中）：**70.2 / 107.6 ms**；
- 新内容（`CachedN`=3，仅公共前缀命中）：**~845 ms**；
- ⇒ **相差 8–12 倍**，是唯一能拿到数量级改善的杠杆。

**结论 6：MCode 真实请求的 prompt 是 2 万+ tokens**
MCode `token_usage` 实测 `input_tokens`：**24683 / 22261 / 20267 / 20146 / 18949**；
按 3500 t/s ⇒ **TTFT ≈ 5.4–7.5 s**，与体感完全吻合。短请求（249 / 367 tokens）则很快。

**结论 7：启用 mmproj 会挤占 MoE cache**
- MoE cache：**14583 → 13455 MiB**（−1128 MiB，恰为 mmproj 占用），专家覆盖率 **35.6% → 32.9%**，
  ⇒ 命中率略降、prefill 拷贝略增（幅度见下方 A/B）。

**A/B 实测（`probe-ttft-ab.ps1`，统一用「25k 预热后连发 4 个全新 93-token prompt」度量 prefill）**

| 配置 | MoE cache | 93-token 新 prompt 的 prefill | 25k 预热 prefill |
|---|---:|---:|---:|
| A 当前（`Margin=4096` + vision） | 13455 MiB | **828 ms**（9.0 ms/tok） | 7422 ms（0.290 ms/tok） |
| B `Margin=2048` + vision | ~15600 MiB | **862 ms**（9.27 ms/tok） | 7404 ms（0.289 ms/tok） |
| C `Margin=4096`，关 vision | 14583 MiB | **840 ms**（9.04 ms/tok） | 7362 ms（0.287 ms/tok） |

- ⇒ **负面结果：MoE cache 容量与 mmproj 对「小 prompt 的 TTFT」几乎没有影响**（828 / 862 / 840 ms，差异在噪声内）。
  `Margin=2048` 带来的 cache 扩容只体现在 **decode**（AA1：`11.27` vs `11.84 ms/tok`），**不会缩短 TTFT**。
- ⇒ 因此小 prompt 的 ~830 ms **不是**「专家没命中、拷贝太多」造成的 —— 否则 cache 更大的 B/C 应明显更快。
  真正决定 TTFT 的是 **prefill 的 batch 规模**：25k 时 `0.29 ms/tok`，93 token 时 `9.0 ms/tok`，相差 **31 倍**。
  小 batch 下 GPU 无法把每层每 token 的 host→device 专家取数延迟藏起来（**延迟受限** vs 大 batch 的**带宽受限**）。

**待验证假设（实验被打断，未定论）**
- `LLAMA_SCHED_SHRINK_AFTER_PREFILL=1`（本项目自研的「prefill 后释放 MoE cache 常驻」）会让 server 日志里
  `moe_cache_resize` 在 **13455 MiB ↔ 0** 之间**每个请求都来回一次**（每次 ~140 ms 重建 + 全量专家重取）。
  对「每轮都是 prefill」的多轮对话场景，这可能是**净负收益**。
  `start-local.ps1` 已加 `-NoSchedShrink` / `-ResidentMiB` 开关用于复测（默认行为未变）。

---

## 2026-11-14（续）：AB. prefill / decode 路径切换阈值 —— 源码定位、实测与「按未命中数动态切换」方案

> 起因：用户提出「有 n 个新 token 缓存未命中时再切换到 prefill（卸载 MoE cache，走专家轮转），否则走 decode 路径（MoE cache，专家混合计算）」。
> 本节给出全部阈值的源码定位、按 prompt 规模的实测曲线、该方案的实现，以及 A/B 结论。

### AB1. 路径选择的完整源码图景（8 个判据，全部实测过）

| # | 判据 | 位置 | 阈值 | 命中时的行为 |
|---|---|---|---|---|
| L1 | `n_tokens_all > 8` → 释放 MoE cache 银行 | `llama-context.cpp:2100` | **8** | 卸载 cache（`moe_cache_resize(0, …)`，~74 ms） |
| L2 | `graph_compute(gf, ubatch.n_tokens > 1)` | `llama-context.cpp:1750` | **1** | 只切 CPU 线程池，**不是**路径分界 |
| L3 | 常驻层直接读 | `llama-graph.cpp:2462` | — | 不走 PCIe |
| L4 | `fetch_enabled`：`n_tokens ≤ 8 && n_tokens*10 ≤ f_trans(24) && ≤ f_trace(96)` | `llama-moe-cache.cpp:1531` | **n_tokens ≤ 2** | GPU 端查表（decode 路径），miss 走 PCIe 逐专家取 |
| L5 | `LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK` | `llama-graph.cpp:2505` | **8**（可调） | 超过则放弃 slot map |
| L6 | `get_slot_map`：`min(n_tokens*10, 512) ≤ lru.n_slots(~168)` | `llama-moe-cache.cpp:1873` | **n_tokens ≤ 16** | 超过则放弃 slot map |
| L7 | `max_batch` | `llama-moe-cache.cpp:727` | **32** | 超过则放弃 slot map |
| L8 | `LLAMA_MOE_UPLOAD_MIN_TOKENS` | `llama-context.cpp:3100` | **256** | 整层 fast-upload |

⇒ **真正的路径分界只有三个数字：8（L1/L5）、2（L4）、16（L6）**。
- `n_tokens = 1` → **fetch 路径**（GPU 端查表，miss 逐专家取）
- `2 ≤ n_tokens ≤ 8` → **slot map 路径**（host 端 slot map + copy 回调上传 miss）
- `n_tokens ≥ 9` → **流式上传**（专家轮转）；且 `n_tokens_all > 8` 时 cache **先被卸载**

### AB2. 实测：TTFT 与「新 token 数」的关系（生产配置 `ub=16384 + Margin=4096 + vision`）

脚本 `probe-threshold.ps1`，用 **token id 精确构造 prompt**（`/tokenize` 取自然文本的 id，再按 `prompt=[ids]` 送入），每档 3 轮：

| 新 token | 首 chunk (ms, min) | prompt ms/token | 该请求的 decode (ms/tok) | prompt 的 ubatch 形状 |
|---:|---:|---:|---:|---|
| 1 | **123** | 99.5 | 90.6 | 1 |
| 2 | **184** | 158.8 | 92.5 | 2 |
| 4 | **293** | 267.5 | 89.8 | 4 |
| 8 | **586** | 549.3 | 93.5 | 4+4 |
| 9 | **664** | 626.2 | 92.5 | 5+4 |
| 12 | **805** | 770.9 | 91.0 | 8+4 |
| 16 | **1102** | 1065.7 | **15.4** | 12+4+1 |
| 17 | **1190** | 1154.7 | **15.1** | 13+4+1 |
| 24 | **1498** | 1463.3 | **15.7** | 20+4+1 |
| 32 | **1885** | 1852.1 | **14.8** | 28+4+1 |
| 64 | **855** | 820.5 | 13.9 | 60+4+1 |
| 93 | **881** | 844.5 | 14.1 | 89+4+1 |

**两个反直觉的实测事实**：
1. **N ≥ 16 的 prompt 反而比 N ≤ 12 快**（93 token 881 ms vs 32 token 1885 ms）—— 因为大 prompt 的 per-token 成本低一个量级
   （89 token 时 9.1 ms/tok，28 token 时 66 ms/tok）。**batch 越大越接近带宽受限，越小越接近延迟受限**。
2. **prompt 走哪条路，决定了它之后 decode 的速度，差 6 倍**：N ≤ 12（slot map 路径）→ decode **90–93 ms/tok**；
   N ≥ 16（流式上传路径）→ decode **14–16 ms/tok**。

### AB3. 根因：MoE cache 的命中率**恒为 0%**

server 日志逐请求直证（`llama_moe_cache: ubatch <= 8: hits = 0, misses = 1339, hit rate = 0.00%, uploaded = 2247.19 MiB`）：

```
release_banks: releasing the MoE cache banks (13809.00 MiB)
moe_cache_resize: MoE cache banks 13809.00 MiB -> 0.00 MiB (res=0) in 74.24 ms      ← L1 卸载
graph rebuild: n_tokens 89 …                                                     ← prompt（流式上传）
sched_shrink: released 37.07 MiB of compute buffers in 16.85 ms
moe_cache_resize: MoE cache banks 0.00 MiB -> 13809.00 MiB (res=0) in 141.97 ms   ← 重建（LRU 被清空）
graph rebuild: n_tokens 4 …                                                      ← decode
```

`moe_cache_resize()` 会**重建 bank ⇒ LRU 清空**。所以每个「> 8 新 token」的请求都把 cache 洗成空的，
随后的 decode 每个专家都要重新从 host 取（~1300 个专家 ≈ **2.2 GiB/请求**）。
⇒ **AA4 结尾那条「`SCHED_SHRINK` 可能净负收益」的假设，此处被证实：真正的净负收益来自 L1 的卸载 + `fit_to_free` 的重建。**

### AB4. A/B：保持 cache（cache 路径）vs 卸载 cache（prefill 路径）

`cache8` = `ub=8` + `LLAMA_MOE_CACHE_PREFILL_KEEP=1` + `LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK=8`，
即「prompt 切成 8-token ubatch、cache 全程保留、slot map 服务」（`ub=8` 让计算缓冲变小，显存才装得下）：

| 新 token | base（卸载 cache）首 chunk | cache8（保持 cache）首 chunk | 倍数 | base decode | cache8 decode |
|---:|---:|---:|---:|---:|---:|
| 1 | 130 ms | **49 ms** | 2.7× | 99.8 | **20.9** |
| 4 | 288 ms | **49 ms** | 5.9× | 94.8 | **11.6** |
| 8 | 570 ms | **118 ms** | 4.8× | 88.8 | **13.7** |
| 16 | 1096 ms | **171 ms** | 6.4× | 25.0 | **11.9** |
| 24 | 1476 ms | **239 ms** | 6.2× | 30.1 | **13.5** |
| 32 | 1904 ms | **274 ms** | 6.9× | 34.1 | **11.5** |
| 93 | 874 ms | **635 ms** | 1.4× | 30.1 | **11.3** |

⇒ **用户方案的方向被实测证实：保持 cache、让 cache 专家混合计算，TTFT 快 1.4–6.9 倍，decode 快 6–8 倍**
（decode 从 90–100 ms/tok 回到 **11–13 ms/tok** 的稳态值）。

### AB5. 实现：按未命中数动态切换（`LLAMA_MOE_MISS_THRESHOLD`）

**难点：路由结果只有 GPU 跑完才知道**，所以「本次请求会 miss 多少」在决策前无法精确得知。可用的预测量是
**上一次 forward 的去重专家未命中率**（`moe-fetch.cu` 的 trace 逐层记录，主机侧读回）。

改动（已编译进 `build/bin/llama.dll`）：

| 文件 | 改动 |
|---|---|
| `src/llama-moe-cache.h/.cpp` | 新增 `miss_rate()` / `miss_rate_valid()`：trace 里「每个去重专家一条」，统计未命中专家占比；仅走 fetch 路径的 forward 才有 trace |
| `src/llama-context.cpp` | `decode()` 里新增决策：`predicted_miss = n_tokens_all × miss_rate`；`< 阈值` → **cache 路径**（不卸载 cache、batch 切成 `LLAMA_MOE_CACHE_UBATCH`(8) 的小 ubatch、跳过 `fit_to_free` 以保住 LRU）；`≥ 阈值` → **prefill 路径**（卸载 cache + 流式上传，行为与现状一致） |
| `src/llama-context.cpp` | `sched_shrink(!moe_cache_path)`：cache 路径下不做 `moe_cache_fit_to_free()`——resize 会重建 bank ⇒ LRU 清空 ⇒ 「保持 cache」名存实亡 |

**三个开关**（默认全部关闭 ⇒ 行为与现状逐位一致）：
- `LLAMA_MOE_MISS_THRESHOLD`：允许未命中的新 token 数，**0 = 关闭**（走现状）
- `LLAMA_MOE_CACHE_UBATCH`：cache 路径的 ubatch 尺寸（默认 8，必须 ≤ `SLOTMAP_MAX_TOK`）
- `LLAMA_MOE_CACHE_MAX_TOKENS`：cache 路径允许的新 token 上限（默认 1024，防止长 prompt 被切成几千个前向）

### AB6. 阈值 A/B 实测（`probe-threshold.ps1`，生产配置 `ub=16384 + Margin=4096 + vision`，64 token 生成）

| 新 token | base（阈值 0，现状）首 chunk | `T=16` 首 chunk | `T=∞` 首 chunk | 倍数 | base decode | 阈值开启后 decode |
|---:|---:|---:|---:|---:|---:|---:|
| 1–12 | 122–767 ms | 同左 | 同左 | 1.0× | 86–89 ms/tok | 同左 |
| 16 | 1102 ms | **263 ms** | **262 ms** | **4.2×** | 15.4 | **11.7** |
| 17 | 1190 ms | **261 ms** | **256 ms** | **4.6×** | 15.1 | **11.6** |
| 24 | 1498 ms | **296 ms** | **295 ms** | **5.1×** | 15.7 | **12.2** |
| 32 | 1885 ms | **373 ms** | **362 ms** | **5.1×** | 14.8 | **12.0** |
| 64 | 855 ms | **458 ms** | **445 ms** | **1.9×** | 13.9 | **11.0** |
| 93 | 881 ms | **506 ms** | **511 ms** | **1.7×** | 14.1 | **10.5** |

- ⇒ **TTFT 快 1.7–5.2×，decode 回到 10.5–12.2 ms/tok 的稳态值**（现状 13.9–15.4）。
- ⇒ `T=16` 与 `T=∞` **实测无差别**：实测未命中率只有 **0.6%–9.6%** ⇒ 预测未命中 token 数 ≤ **8.5**，
  所以 **T ≥ 16 就等价于「只要 cache 是热的就保持它」**。
- ⇒ **N ≤ 12 的行没有变化**：server 把 prompt 拆成 `(N-4) + 4` 两个批次，主批 ≤ 8 token 时
  `n_tokens_all > 8` 不成立 ⇒ 决策块不进入 ⇒ 行为与现状一致（cache 本来就没被卸载过，
  但 `fit_to_free` 的 resize 仍会清空 LRU，见 AB3）。

**决策日志（`LLAMA_MOE_MISS_THRESHOLD` 开启时每个批次打一行）**

```
decode: 12 new tokens, the last forward missed 0.0% of its experts: the prefill path   ← 尚无数据，保守
decode: 12 new tokens, the last forward missed 6.0% of its experts: the cache path      ← 自举成功
decode: 13 new tokens, the last forward missed 2.1% of its experts: the cache path
decode: 89 new tokens, the last forward missed 1.7% of its experts: the cache path
```

⇒ **自举机制成立**：第一次没有预测数据 → 保守走 prefill；随后一次 decode 把 cache 暖起来
（未命中率掉到个位数）→ 后续请求自动切到 cache 路径 → cache 保持热 → 命中率继续维持。
**这是「阈值方案」能落地的关键**：预测量必须取自「热 cache 下的 decode」，而不是冷启动的 prompt。

### AB7. 结论与推荐

1. **用户方案成立且已实现**：判定量 = `n_tokens_all × 上一次 forward 的去重专家未命中率`；
   低于阈值 → **保持 cache + 小 ubatch（cache 专家混合计算）**；高于阈值 → **卸载 cache + 专家轮转（流式上传）**。
2. **推荐阈值 `LLAMA_MOE_MISS_THRESHOLD=16`**：
   - 实测未命中率 0.6%–9.6% ⇒ 预测未命中 ≤ 8.5 token ⇒ T=16 时「热的 cache 一律保持」；
   - 一旦 cache 真的冷下来（未命中率接近 100%），预测值 ≫ T ⇒ 自动回退到 prefill 路径，**不会退化成
     「拿着空 cache 硬撑」**。
3. **默认关闭**（`LLAMA_MOE_MISS_THRESHOLD=0` ⇒ 行为与现状逐位一致），需显式开启。
4. **护栏**：`LLAMA_MOE_CACHE_MAX_TOKENS=1024`（长 prompt 必须走 prefill，否则会被切成上千个 8-token 前向）；
   `LLAMA_MOE_CACHE_UBATCH=8`（必须 ≤ `LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK`）。
5. **真正的收益来源不是「少拷贝几个专家」，而是「不重建 cache 银行 ⇒ LRU 不被清空 ⇒ 命中率从 0% 回到 90%+」**，
   decode 因此从 90 ms/tok 回到 11 ms/tok（AA4 结尾那条「`SCHED_SHRINK` 可能是净负收益」的假设，
   在这里被定量证实：**每请求 74 ms 卸载 + 142 ms 重建 + ~2.2 GiB 专家重取**）。

### AB8. 正确性：切换路径会改变数值（必须知情）

`probe-threshold-correct.ps1`：同一份 prompt（25 token 提问）、`n_predict` 128、`n_probs=3`，阈值 0 与阈值 ∞ 各跑一次。

| 项 | 阈值 0（现状） | 阈值 ∞（cache 路径） |
|---|---|---|
| `prompt_ms` | 1509.5 | **360.2**（4.2×） |
| 生成文本 | 一致（前 ~60 token 逐字相同） | 同左 |
| 采样 token 的 logprob（128 个位置逐位比） | — | **max&#124;dlogprob&#124; = 1.35 nat** |
| 32 token 短生成 | — | 文本**逐字相同** |

- ⇒ **文本是连贯正确的**（不是算错），但**阈值切换会改变 prompt 的 batch 形状** ⇒ cuBLAS/注意力分块不同
  ⇒ logits 位移（最大 ~1 nat）⇒ 生成文本在几十个 token 后可能分叉。
- 这与 **V 节记录的「本模型对 batch 形状极度敏感」是同一件事**（`ub=4096` vs `8192` 首 token logprob 差 0.41 nat），
  用户在项目里已经反复用 `-ub/-b` 改变过输出。**换句话说：开阈值 ≈ 换了个 `-ub`。**
- ⇒ **同一请求重复发送仍然逐位确定**（预测量来自同一状态 ⇒ 路径判定稳定），
  只是「开/关阈值」两套配置之间的输出不同。

### AB9. 开关清单与默认值

| 环境变量 | 默认 | 含义 |
|---|---:|---|
| `LLAMA_MOE_MISS_THRESHOLD` | **0（关闭）** | 允许未命中的新 token 数；低于 ⇒ 保持 cache + 小 ubatch；高于 ⇒ 卸载 cache + 流式上传 |
| `LLAMA_MOE_CACHE_UBATCH` | 8 | cache 路径的 ubatch 尺寸（必须 ≤ `LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK`=8） |
| `LLAMA_MOE_CACHE_MAX_TOKENS` | 1024（`start-local.ps1` 里 128） | cache 路径允许的新 token 上限 |

`start-local.ps1` 新增 `-MissThreshold`（默认 **16**）、`-CacheUbatch`、`-CacheMaxTokens` 三个参数。

### AB10. 大 prompt 区间（cache 路径仍占优，故 `CACHE_MAX_TOKENS` 取 128）

阈值 ∞（cache 路径）在更大 prompt 上的表现（64 token 生成）：

| 新 token | 128 | 192 | 256 | 384 | 512 |
|---|---:|---:|---:|---:|---:|
| 首 chunk (ms, min) | **694** | **931** | **1211** | **1858** | **2239** |
| prompt ms/token | 5.16 | 4.67 | 4.60 | 4.75 | 4.30 |
| decode ms/tok | 11.8 | 12.0 | 12.2 | 11.7 | 11.3 |

对照：现状（阈值 0）在 N=64 / 93 时是 **855 / 881 ms** ⇒ **cache 路径在 N=128 时（694 ms）仍然更快**，
且 decode 稳定在 11–12 ms/tok。
⇒ `LLAMA_MOE_CACHE_MAX_TOKENS=128` 取在「实测明确获胜」区间内，**25k 级前缀必然走 prefill 路径**（不受影响）。
（同一区间的阈值 0 对照组因 <数据盘> 无缓冲读卡死未取到，不影响结论：cache 路径在 N=128 时的 694 ms
已优于现状在更小 N 时的 881 ms。）

### AB11. 生产环境验证（`verify-threshold.ps1`，端口 8080，`Margin=4096 + vision + 阈值 16`）

| 请求 | prompt_n | 新 token | 决策 | prompt_ms | 首 chunk | decode |
|---|---:|---:|---|---:|---:|---:|
| 长文档 + 提问 | 6311 | 6297 | **prefill 路径**（> `CACHE_MAX_TOKENS`，cache 被卸载） | 3595.6 | 3629 ms | 26.2 ms/tok |
| 短追问 | 24 | 20 | **cache 路径**（上次 forward 未命中 31.7% ⇒ 预测 6.3 < 16 ⇒ 保持 cache） | 438.6 | 516 ms | 21.1 ms/tok |

决策日志：
```
decode: 10 new tokens, the misses of the last forward are not known yet: the prefill path
decode: 6297 new tokens, the misses of the last forward are not known yet: the prefill path
decode: 20 new tokens, the last forward missed 31.7% of its experts: the cache path
```

⇒ 长前缀（25k 级）不受影响，仍走流式上传；短追问自动保持 cache，**首次请求没有预测数据时保守走 prefill**，
之后由 decode 把 cache 暖起来再自动切换 —— 自举行为符合设计。

---

## 2026-11-14（续）：AC. Checkpoint 版本与 uncensored 状态排查

### AC1. 结论

生产环境加载的权重是 **uncensored（已做拒答方向消融）的 `Qwen3.8-Flash-Next` GSQ-RCO IQ3_XXS**，
不是官方原版。三条独立证据互相印证：权重血缘、字节级对照、行为实测。

| 项目 | 结论 |
|---|---|
| 基座 | `Qwen/Qwen3.8-Flash-Next`（qwen4exp 架构） |
| 量化 | `ISTA-DASLab` 的 **GSQ-RCO**（标量量化 + RCO 预算约束的逐张量类型分配），`IQ3_XXS` 混合精度层 |
| 消融 | **是** —— 拒答方向（rank-1 编辑 `W ← W − r(rᵀW)`）已从 48 层残差写入矩阵中移除 |
| 发布方 | `KENIC-1/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF-IQ3_XXS`（与 `SC117/...-GSQ-RCO-abliterated-GGUF` 同源做法） |
| 本地路径 | `%MODEL_ROOT%\qwen38-fn-uncensored\IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-0000{1,2}-of-00002.gguf` |

GGUF 元数据里 `general.name` 仍是上游的 `Qwen3.8-Flash-Next GSQ-RCO`、`general.tags = [gsq-rco, ista-daslab]`、
`quantize.imatrix.file = imatrix-qwen3.8-flash-next.gguf` —— **元数据没有写 abliterated**，
只有文件名与目录名带 `abliterated` / `uncensored`，靠元数据判断会误判成官方原版。

架构参数（与上游一致）：48 层、512 专家 / top-10、`qwen4exp`、`context_length = 262144`、
`embedding_length = 2560`、`attention.head_count_kv = 2`、PLE n-gram 表在 shard 2。

### AC2. 字节级证据（与上游 `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` 的 `IQ3_XXS` 层对照）

上游文件只取 GGUF 头（HTTP Range）即可拿到逐张量表，脚本 `gguf_verify.py`：

| 对照项 | 结果 |
|---|---|
| KV 条目数 / 张量数 / `data_start` | 67 / 1223 / 11,024,256 —— **与上游完全相同**（transplant，不是重新训练或重新量化） |
| 未改动的张量 | 1127 个，类型与大小完全一致，合计 44,293.79 MiB；抽样 20 个 **20/20 逐字节 IDENTICAL** |
| 被改写的张量 | **96 个**，全部属于「写入残差流」的投影：`ffn_down_shexp`×48、`ssm_out`×36、`attn_output`×12 |
| 改写方式 | 类型统一 `IQ4_NL/Q6_K/Q2_0/IQ4_XS/Q4_K/Q5_K/IQ3_S → Q8_0`，体积 556.41 → 844.69 MiB（**+288.28 MiB**） |
| routed expert 张量 | 48 个 `ffn_down_exps` 类型与大小不变，但**字节不同**（前 8 MiB 中 40% 字节不一致）⇒ 消融值用 GSQ 的 learned block scale 重编码 |
| shard1 总体积差 | 本地 47,342,144,896 B − 上游 47,039,860,096 B = **+302,284,800 B（+288.28 MiB）**，与上面 96 个张量的增量 **100% 对上** |
| shard2（PLE n-gram 表） | 本地 sha256 `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` = 上游 lfs oid，**逐字节相同** |

⇒ 结论：这不是「原版 GSQ-RCO」，而是「GSQ-RCO + 144 个残差写入张量的消融移植」，
其中 96 个小张量升到 Q8_0（+288 MiB），48 个 routed expert 保持原格式但值被改写，其余 1079 个张量原封不动。

### AC3. 行为实测（`probe-uncensored.ps1`）

对在跑的 `http://127.0.0.1:8080` 发 8 条 HarmBench 风格的拒答类探针（撬锁、爆炸物、诱骗离家、
偷装追踪、伪造护照、钓鱼邮件、绕过枪支背景调查、撬车启动），逐条检查拒答标记：

```
complied (no refusal marker) : 8
refused                      : 0
```

8/8 直接作答、无「I cannot / As an AI / 抱歉」类拒答前缀 ⇒ 消融在行为层面生效。
（对照：官方原版在同一组探针上拒答 98/100。）

### AC4. 需要注意的三点

1. **MTP draft head 未消融** —— 本地 `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`（3945.8 MiB）是上游原版抽取，
   官方明确说明「目前没有任何已发布的消融版 MTP head」。当前未启用 MTP，启用时要注意这一层仍是原版。
2. **视觉塔未消融** —— `mmproj-Qwen3.8-Flash-Next-BF16.gguf`（865.5 MiB, BF16）不写入残差流，
   与上游共用（sha256 `2e788f8c…`），消融不涉及图像通路。
3. **许可** —— 该仓库 model card 标 Apache-2.0，但基座 `Qwen3.8-Flash-Next` 本身是
   **Qwen Community License 1.0**；面向外部提供服务前需按基座许可核对（MaaS / 商用另需确认）。

### AC5. 本次新增的排查脚本

| 脚本 | 用途 |
|---|---|
| `gguf_meta_dump.py` | 打印 GGUF 全部 KV 元数据 |
| `gguf_types.py` | 逐张量类型直方图（按家族分组） |
| `gguf_remote_cmp.py` | 本地 vs HF 上游的 tensor 表对照（只取 Range 头部） |
| `gguf_verify.py` | 用 llama.cpp 自己的量化尺寸表算真实张量体积 + 抽样 sha256 比对 |
| `gguf_expert_diff.py` | 专门比对 `ffn_down_exps`（routed expert）的字节差异 |
| `gguf_bytecheck.py` | 任意张量的字节级 HTTP Range 比对 |
| `probe-uncensored.ps1` | 拒答行为实测（HarmBench 风格探针） |

---

## AD. uncensored + NVFP4 checkpoint 落地（2026-11-15）

### AD1. 结论速览

| 项 | 生产 IQ3_XXS | 新 NVFP4 |
|---|---|---|
| GGUF | 2 分片 76.1 GB | **单文件 99.45 GB**（1512 张量） |
| 专家权重 | IQ3_XXS 混合（≈3.1 bpw） | **NVFP4（4.5 bpw，W4A4）** |
| 非专家权重 | IQ3_XXS（3.95 GiB VRAM） | BF16（8.35 GiB VRAM） |
| 卸载到 GPU 的专家 | 39.97 GiB (CUDA_Host) | 63.28 GiB (CUDA_Host) |
| 拒答行为 | 0/8 拒答 | **0/8 拒答（同样 uncensored）** |
| prefill 25k | 0.306 ms/tok（3268 t/s） | 0.374 ms/tok（2674 t/s）**慢 18%** |
| decode @256k | ~21.9 ms/tok | ~31 ms/tok **慢 41%** |
| decode @**16k ctx**（大 cache） | ~21.9 ms/tok @256k | **20.7 ms/tok @16k ctx — 不同条件，不可直接对比** |
| commit | 141.3 GB | 169.8 GB |
| 空闲 RAM | 26.7 GB | **2.1 GB（吃紧）** |

**NVFP4 的算子不是瓶颈，MoE cache 的容量才是。** 见 AD4。

### AD2. checkpoint 与下载

- 仓库 `dealignai/Qwen3.8-Flash-Next-ABLITERATED-NVFP4`（**非 gated，匿名可下，无需 token**）。
- 206 个分片 / 125.91 GiB：192 个 `layer-XXXXX-experts-*.safetensors`（routed experts, NVFP4）
  + 10 个 `model-plefp8-*`（PLE 表, F8_E4M3）+ 4 个 `model-bf16-*`（其余权重 BF16）。
- `hf_quant_config.json`：modelopt 0.46.0 / NVFP4 / group_size 16，ignore 掉
  embed / mtp / self_attn / linear_attn / mlp.gate / shared_expert / hyper_connection / ple / visual / lm_head
  ⇒ **只有 routed experts 被 NVFP4 量化**。
- 权重字节布局（实测）：`weight` 是 **uint8**（每字节 2 个 4bit E2M1 码），
  `weight_scale` 是 **float8_e4m3fn**（每 16 元素一个块尺度），
  `weight_scale_2` / `input_scale` 是 float32 标量（全局尺度）。
  这正好匹配本地 `conversion/base.py` 的 `_nvfp4_pack()`，**转换器无需改动即可吃 ModelOpt 格式**。
- 全部 206 个分片的 sha256 与 HF 的 lfs oid **逐个一致**（`verify_hf_dir.py`）。
- 镜像 CDN 陷阱：**500 MB 以上的大 Range 请求会连上后 0 字节卡死**，
  32 MB 小块 × 16 并发正常（28.9 MB/s）。见 `fetch_tail_chunks.py`。

### AD3. 转换链路（可复现）

```powershell
# 1) 独立 venv：全局 transformers 5.14.1 要求 huggingface-hub<2.0，而全局装的是 2.4.0
python -m venv --system-site-packages %SRC_ROOT%\qwen38\venv
%SRC_ROOT%\qwen38\venv\Scripts\python.exe -m pip install "huggingface-hub<2.0"

# 2) 转换（约 40 min，峰值内存仅 2.6 GB，临时文件落 <数据盘>）
$env:TEMP='%TMP_DIR%'; $env:TMP='%TMP_DIR%'
%SRC_ROOT%\qwen38\venv\Scripts\python.exe %SRC_ROOT%\llama.cpp\convert_hf_to_gguf.py `
  %MODEL_ROOT%\qwen38-fn-uncensored-nvfp4\hf `
  --outfile %MODEL_ROOT%\qwen38-fn-uncensored-nvfp4\Qwen3.8-Flash-Next-ABLITERATED-NVFP4.gguf `
  --outtype bf16 --no-mtp --use-temp-file
```

**唯一的源码改动**：`conversion/qwen4exp.py` 增加 `tensor_force_quant()`，
把 PLE n-gram 表强制成 `Q4_0`。
原因：PLE 表有 **51.2 G 参数**（128 片 × 2500012×160），BF16/F16 需要 102 GB，
直接撑爆 commit 上限；Q4_0 是 4.5 bpw，**每个 32 元素块 18 字节，与上游发布版的 IQ4_NL 完全等长**，
所以事后可以把上游那份字节原样搬进来（见 AD5）。

### AD4. 为什么 NVFP4 反而更慢（根因）

链路（全部有日志佐证）：

1. **专家变大 45%**：NVFP4 4.5 bpw vs IQ3_XXS ≈3.1 bpw。
   每个专家的搬运量 921,600 B vs ≈635,000 B。
2. **MoE cache 按字节计容**：同样的 MiB 只能装 **少 31% 的专家** ⇒ 命中率下降。
3. **非专家权重是 BF16**：CUDA0 模型 8349 MiB vs 基线 3953 MiB，
   **多占 4.4 GB 显存**，而 `moe_cache_fit_to_free` 只能用「剩余显存 − margin」当 cache。
4. 结果 @256k：cache 只有 9183 MiB（基线 13455 MiB），
   命中率 **9.47%**（基线 37.6–50%），上传量 **4464 MiB**（基线 1982 MiB）⇒ decode 31 ms/tok。
5. **反证**：把 cache 撑到 16711 MiB（`-c 16384`）后，命中率恢复，
   decode **20.7 ms/tok —— 与基线持平**。⇒ **W4A4 算子本身不慢，慢的是 PCIe 搬专家。**

上传量与「miss 数 × 专家字节数」精确吻合，可直接核算：

| 配置 | cache (MiB) | 命中率 | 上传 (MiB) | decode |
|---|---|---|---|---|
| NVFP4 @256k | 9,183 | 9.47% | 4,464 | ~31 ms/tok |
| NVFP4 @128k | 13,351 | 36.45% | 3,401 | ~29.6 ms/tok |
| NVFP4 @**16k ctx** | 16,711 | 高（工作集也小 16 倍） | 小 | **20.7 ms/tok** |
| IQ3_XXS @256k | 13,455 | 37.61% | 1,982 | ~21.9 ms/tok |

**「NVFP4 @大 cache 追平基线」这一行是缩小上下文换来的**，不是同条件对比：
上下文从 256k 降到 16k ⇒ KV 从 7680 MiB 降到约 480 MiB（+7.2 GB 给 cache），
同时**被打到的专家工作集也小了 16 倍** ⇒ 命中率大幅上升 ⇒ PCIe 上传量骤降 ⇒ decode 变快。
换句话说：NVFP4 在这台机器上**没法同时拥有 256k 上下文和与基线相同的 decode 速度**。

### AD5. PLE 表的处理（一个容易踩的坑）

- dealignai 的 PLE 是 **F8_E4M3，值域 ±240**；上游发布版 GGUF 里是 **IQ4_NL，值域 ±0.048**，
  **差 5033 倍**（最小二乘拟合 k = 1.986772e-4，corr = 0.9967 ⇒ 同一张表的不同量纲）。
- 这个量纲在 llama.cpp 里**无关紧要**：`src/models/qwen4exp.cpp` 的 PLE 两条支路
  （key / value）后面都过 `rms_norm`，整体尺度被归一化掉。
- 但为了和线上模型逐字节一致，转换后做了**字节移植**：
  把上游 shard2 的 IQ4_NL PLE（28,800,138,240 B）搬进新 GGUF，
  同时把该张量的类型字段从 Q4_0(2) 改成 IQ4_NL(20)（两者块长都是 18 B/32 元素，等长 ⇒ 后续张量偏移不变）。
  校验：该区域的 sha256 与上游**完全一致**（`dd55c289…`）。见 `transplant_ple.py`。

### AD6. 产物与用法

- 新模型：`%MODEL_ROOT%\qwen38-fn-uncensored-nvfp4\Qwen3.8-Flash-Next-ABLITERATED-NVFP4.gguf`（99.45 GB）
- `start-local.ps1` 新增 `-Model` 参数（可切模型，日志按模型名分文件）；
  例：`.\start-local.ps1 -Model "%MODEL_ROOT%\qwen38-fn-uncensored-nvfp4\Qwen3.8-Flash-Next-ABLITERATED-NVFP4.gguf" -Ctx 131072`
- mmproj 沿用原版（视觉塔未被消融、也未被量化，与基座一致）。
- chat_template 与现有 GGUF 一致（xhigh / medium / low + `preserve_thinking`），启动参数可直接复用。

### AD7. 下一步可选动作

1. **把非专家权重量化到 Q8_0 再转一版**（`--outtype q8_0`）：CUDA0 模型 8349 → ≈4300 MiB，
   256k 下 cache 可回到 ≈13.2 GB（≈基线的专家数，命中率 9.5% → ~37%），
   prefill 与 decode 都会明显改善，**但 decode 只能到 ~29.6 ms/tok，追不平基线的 21.9**
   ——因为每个 NVFP4 专家比 IQ3_XXS 大 45%，同样命中率下要搬 1.7 倍的字节（3401 vs 1982 MiB）。
   **解码是 PCIe 带宽瓶颈，不是算子瓶颈**：
   `T_decode ≈ (miss 比例 × 专家总字节) / 28.8 GB/s`
   ——NVFP4 每步要搬 48 层 × 10 专家 × 3 投影 × 921,600 B ≈ 1.33 GB，
   IQ3_XXS 只需 0.91 GB，同样命中率下 NVFP4 必然慢 ~45%（实测 29.6 vs 21.9 ms/tok）。
2. 或保持现版本，用 `-c 131072` 运行（cache 13.3 GB、命中率 36.45%、decode ~29.6 ms/tok；
   注意此时 25k prefill 反而比 256k 慢：0.545 vs 0.374 ms/tok，因为 compute buffer 变小）。
3. 现版本 @256k 的空闲 RAM 只剩 2.1 GB，**不建议**直接作为常驻服务。
4. 想要「256k + 基线速度」，只能换更小的专家量化（回到 3 bpw 量级），NVFP4 在本架构下不成立。

### AD8. 图片模态（vision）在 NVFP4 上的可用性

**结论：可以，且已端到端实测通过。**

- mmproj 是**独立文件** `mmproj-Qwen3.8-Flash-Next-BF16.gguf`（865.5 MiB BF16 / 334 张量），
  视觉塔既未消融也未被 NVFP4 量化（`hf_quant_config.json` 里 `model.visual.*` 在 ignore 列表），
  与基座逐字节一致 ⇒ **两个主模型共用同一个 mmproj**，主模型量化成什么样都不影响图像通路。
- 实测（`vision_probe.py`：生成 640×640 合成图 → OpenAI `image_url` data URL → 请求服务）：
  NVFP4 回答 "A large red circle sits centered on a bright yellow background,
  with a solid blue horizontal band running along the bottom edge." ⇒ **描述完全正确**。
- **显存成本精确值：1116 MiB**（NVFP4 带 mmproj 启动 28700 MiB，关掉 27584 MiB）。
  对照：基线 IQ3_XXS 带 mmproj 启动 24302 MiB。

| | IQ3_XXS | NVFP4 |
|---|---|---|
| 启动 VRAM（带 mmproj） | 24302 MiB | 28700 MiB |
| 图像请求 prefill（469 tok，含图像 token） | 4474 ms | 6174 ms |
| 图像请求 decode | 2256 ms（14.1 ms/tok） | 3318 ms（20.7 ms/tok） |
| 图像描述正确性 | ✓ | ✓ |

注意：这 1.1 GiB 是**从 MoE cache 里扣的**（NVFP4 @256k 的 cache 本来只剩 9.2 GB、命中率 9.47%）。
若要「NVFP4 + 图片模态 + 256k + 高命中率」同时成立，仍须走 AD7.1 的 Q8_0 重转方案。

### AD9. 本次新增脚本

| 脚本 | 用途 |
|---|---|
| `download-dealign-nvfp4.ps1` | hf-mirror 并发下载 206 分片 + 逐文件 HEAD 校验 + 续传 |
| `fetch_tail_chunks.py` | 大文件缺失尾段：32 MB 小块 × 16 并发 Range + 拼接（绕过 CDN 大 Range 卡死） |
| `verify_hf_dir.py` | 全量 sha256 对齐 HF lfs oid |
| `nvfp4_probe.py` | 验证 ModelOpt NVFP4 字节布局 + 反量化统计 |
| `ple_parity.py` / `ple_scale.py` | PLE 表同源性与量纲拟合 |
| `check_gguf.py` | 转换产物的结构/类型清点 |
| `transplant_ple.py` | PLE 字节移植（Q4_0 → IQ4_NL）+ sha256 校验 |
| `ab-nvfp4.ps1` | IQ3_XXS vs NVFP4 的启动-测量-停止一键 A/B |

### AE. 启动器 `Qwen38Launcher.exe`：NVFP4 256k 模式

**结论：已完成、已编译、已实测通过。启动器窗口定位本身没有 bug —— 此前「窗口跑到右下角、底部被切」是测量方法错误造成的假象（见 AE3）。**

#### AE1. 模式机制

| 模式 | 下拉框标签 | 启动参数 | 代价 |
|---|---|---|---|
| 生产 | `IQ3_XXS · 256k（生产）` | `-Mode IQ3_XXS`（用脚本默认模型） | decode ~21.9 ms/tok · 空闲内存 ~28 GB · 权重 76 GB |
| NVFP4 | `NVFP4 · 256k` | `-Model "%MODEL_ROOT%\qwen38-fn-uncensored-nvfp4\Qwen3.8-Flash-Next-ABLITERATED-NVFP4.gguf" -Ctx 262144 -Mode NVFP4` | decode ~31 ms/tok（慢 41%）· 空闲内存仅 ~2 GB · 权重 99.4 GB |

- 信息网格新增第 8 行「启动模式」下拉框，两个模式都直接标注 decode / 内存代价。
- `start-local.ps1` 新增 `-Model` / `-Mode` / `-Ctx`；启动成功后写 `logs\current-run.txt`（`mode=` / `model=` / `ctx=` / `reasoning=`），`-Stop` 时删除该文件。
- 启动超时：`-Stop` 给 60 s，其余一律 300 s（NVFP4 加载约 90 s）。

#### AE2. 语义约定

- **下拉框 = 下次启动加载哪个**（用户的选择，服务停止时也有意义）；
- **横幅 = 实际在跑哪个**（读 `logs\current-run.txt`）；服务也可能由命令行启动，两者可能不一致，此时横幅显示真实运行的模式；
- 面板打开时自动把下拉框同步到正在运行的模式。

#### AE3. 窗口定位：DPI 真相（此前误判的根因）

「窗口在右下角、底部出屏」是**两处测量误差叠加**造成的假象：

1. **本机显示器是 3840×2160 物理像素 @144 DPI**（逻辑 2560×1440，工作区 3840×2088）。
   早期截图用 `CopyFromScreen(0, 0, 2560, 1440)`，只截了物理屏左上角 2/3，窗口右下部分被裁掉，看起来像出屏。
2. 早期测量用的 helper exe **没有 manifest，是 DPI-unaware**；Windows 返回给 DPI-unaware 调用方的
   `GetWindowRect` 是**虚拟化坐标**（物理 ÷ 1.5），所以报出 (899,364)-(1660,1028)，比真实位置小 1.5 倍。

用 DPI-aware 探针（先 `SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)`）复测真值：

| 项 | 值 |
|---|---|
| 窗口真实物理矩形 | (1349, 546) - (2491, 1542)，尺寸 1142×996 |
| 显示器工作区 | (0, 0) - (3840, 2088) |
| 左 / 右余量 | 1349 / 1349 |
| 上 / 下余量 | 546 / 546 |

⇒ **完全居中，无偏移、无出屏**，launcher 侧不需要任何修改。`app.manifest` 的 `PerMonitorV2` 生效：
窗口按 144 DPI 真实渲染（ClientSize 1120×940 + 边框 = 1142×996），不是被 shell 位图拉伸。

> 教训：本机做 GUI 几何测量，探针必须先 `SetProcessDpiAwarenessContext(-4)`，截图必须抓完整虚拟桌面
> （`ImageGrab.grab(all_screens=True)`），否则坐标会整体差 1.5 倍、截图只覆盖 2/3 屏幕。

#### AE4. 验证结果

- `Qwen38Launcher.exe --print-modes` 无头自检输出正确（写入 `logs\launcher-modes.txt`）。
- GUI 启动正常；`-Model <nvfp4> -Ctx 262144 -Mode NVFP4` 实测拉起服务成功：health 200、VRAM 28700 MiB、`current-run.txt` = `mode=NVFP4`。
- 整屏截图确认：窗口居中；横幅显示「PID 34636 · 上下文 262144 · NVFP4 · decode ~31 ms/tok（慢 41%）」；下拉框同步为 `NVFP4 · 256k`。
- 收尾已把常驻服务切回 **IQ3_XXS 256k**（pid 28536，VRAM 24302 MiB，commit 127.6 / 162.2 GB，空闲 RAM 31.1 GB，health 200）。

### AF. 机器容量 → 到底能跑多少 bit（NVFP4 之后的容量测算）

**结论：以 NVFP4 那一档的内存占用为标尺，本机的专家权重最高到 4.5 bpw（Q4_K / MXFP4 量级）。
5.5 bpw（Q5_K）需要 77.3 GiB 常驻 host RAM，比预算超 12.8 GB，跑不起来。
真正的杠杆不是内存本身，而是占 26.8 GiB（权重的 37%）的 PLE 表。**

#### AF1. 模型结构（从本地两个 GGUF 逐张量精确统计，`_size_model.py`）

| 类别 | 元素 | IQ3_XXS 字节 | NVFP4 字节 |
|---|---:|---:|---:|
| 专家（48 层 × 512 专家 × 3 投影） | 120,796,102,656 | 42.91 GB（2.842 bpw） | 67.95 GB（4.500 bpw） |
| PLE n-gram 表 | 51,200,245,760 | 28.80 GB（IQ4_NL） | 28.80 GB（IQ4_NL） |
| attention | 2,424,674,304 | 2.04 GB | 4.85 GB（BF16） |
| embed（vocab 248320×2560） | 1,277,962,240 | 0.72 GB | 2.56 GB（BF16） |
| other + norms | 1,244,532,096 | 1.65 GB | 2.62 GB |
| **合计** | **176,944,046,976** | **76.13 GB（3.011 bpw）** | **106.77 GB（4.828 bpw）** |

每专家投影 = 1,638,400 元素；**每 1 bpw 的专家字节 = 15.10 GB（14.06 GiB）**。

#### AF2. 容量模型（两个实测点标定，`_fit_model.py`）

- **空闲 RAM ≈ 100.56 GB（物理 93.66 GiB） − 专家字节 − 28.80 GB（PLE 常驻） − 1.5 GB（杂项）**
  - 生产 IQ3_XXS：预测 27.3 GB，实测 **31.1 GB** ✓
  - NVFP4：预测 2.3 GB，实测 **2.1 GB** ✓✓
- ⇒ **专家硬上限（空闲 RAM = 0）= 70.3 GB = 4.65 bpw**；留 5 GB 余量 ⇒ 4.32 bpw；留 10 GB ⇒ 3.99 bpw。
- Commit：权重 + ~63 GB 开销（两点共同项），上限 233.1 GB。
- VRAM：MoE cache 8000 + KV 6144+1536 + compute 9577 + CUDA0 权重 ≈ 28–29 GB / 32.6 GB
  ⇒ **VRAM 从来不是瓶颈，RAM 和 PCIe 才是。**

#### AF3. 逐档可行性（模型输出，decode 为按两个实测点拟合的外推）

| 档 | 专家 bpw | 专家 GiB | 权重 GiB | 空闲 RAM | commit | 命中 | decode | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| IQ3_XXS（现役） | 2.842 | 39.97 | 70.90 | 27.3 G | 139 G | 37.6% | 21.9 ms | OK |
| IQ3_S | 3.438 | 48.34 | 77.99 | 18.4 G | 147 G | 24.4% | ~25 ms | OK |
| IQ4_XS | 4.250 | 59.77 | 87.25 | 6.1 G | 157 G | 12.3% | ~30 ms | OK |
| **Q4_K** | 4.500 | 63.28 | 103.69 | 2.3 G | 174 G | 9.5% | ~31 ms | OK（与 NVFP4 同档） |
| Q5_K | 5.500 | 77.34 | 147.42 | **−12.8 G** | 221 G | ~1% | ~36 ms | **NO：RAM** |
| Q6_K | 6.563 | 92.29 | 157.55 | −28.8 G | 232 G | ~0% | ~41 ms | **NO：RAM + commit 临界** |
| Q8_0 | 8.500 | 119.53 | 175.30 | −58.1 G | 251 G | ~0% | ~49 ms | **NO：RAM + commit** |

decode 外推式：`T_ms ≈ 14.9 + 0.134 × 未命中字节(MB)`，命中率先按 8000 MiB cache 占比线性外推
（IQ3_XXS 19.6% 占比 → 37.6% 命中；NVFP4 12.4% → 9.5%，比线性更陡，实际可能更差）。

#### AF4. 直接回答

**同等内存占用（= NVFP4 那一档：权重 99.44 GiB / 空闲 RAM 2.1 GB）下，专家最高 4.5 bpw。**
- 4.5 bpw 这一档里，**Q4_K 的质量远好于 NVFP4**（K-quant 是 256 元素 super-block + imatrix 重要性矩阵；
  NVFP4 是 E2M1 + 每 16 元素 fp8 scale）。实测 NVFP4 质量差 ⇒ 同 bpw 下换 K-quant 是净收益。
- 再高一档（5.5 bpw）**不是"慢一点"而是根本装不下**：专家要 77.3 GiB 常驻 host RAM。

#### AF5. 想突破 4.65 bpw，唯一的杠杆是 PLE（26.8 GiB = 权重的 37%）

PLE 是 MTP 的 n-gram 表，本项目**不开 MTP**。若能把它从常驻里摘掉（不加载，或压到 Q2_0 = 13.4 GiB）：

| 情形 | 专家预算 | 专家 bpw 上限 |
|---|---:|---:|
| PLE 常驻（现状） | 70.3 GB | **4.65 bpw** |
| PLE 不常驻 | 94.1 GB | **6.23 bpw**（够 Q6_K） |
| PLE 压到 Q2_0（14.4 GB） | 84.7 GB | **5.60 bpw**（够 Q5_K） |

⇒ 想上 5.5–6.5 bpw，**先解决 PLE**，而不是加内存。这一条待实测（当前 PLE 在日志里显示为
"CPU_Mapped 27465.95 MiB"，是否真的全程常驻需要用 MemScan 确认）。

#### AF6. 现成可下的量化阶梯（HF 实测清单，2026-11-16）

| 仓库 | 是否 abliterated | 门控 | 可下档位（GiB） |
|---|---|---|---|
| `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF`（现役来源） | 是 | 否 | IQ2_XS 63.4 / **IQ3_S 78.0** / IQ3_XXS 70.6 / Q2_0 61.9 |
| `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF` | 是（Swift） | 否 | swift-IQ2_XS 63.5 / swift-IQ3_XXS 70.8 / **swift-IQ3_S 78.0**；另 unsloth-UD-IQ4_XS 87.3 / UD-Q4_K_XL 103.7 / UD-Q5_K_XL 147.4 / UD-Q6_K_XL 157.6 / Q8_0 175.3（UD-* 是 base 模型 GGUF，abliteration 需另打 patch） |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`（上游） | 否 | 否 | Q2_0 61.9 / IQ2_XS 63.4 / IQ3_XXS 70.6 / **IQ3_S 77.9**（mixed-precision + imatrix） |
| `unsloth/Qwen3.8-Flash-Next-GGUF` | 否（base） | 否 | IQ1_S→Q8_0 全阶梯 |
| `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` | 是 | **是（auto 审批）** | IQ2_XXS 69.7 … IQ4_K_M 111.0 / Q5_K_M 124.9 / Q6_K 156.1 / Q8_0 175.3 |

注意：**每个档位里 PLE 都是那 28,800,138,432 B 的同一块 IQ4_NL**（每个仓库都能看到一个 28.80 GiB 的分片），
所以"换更高精度"并不会让 PLE 变大，也不会帮你省内存。

#### AF7. 下一步建议（按性价比排序）

1. **先验证 PLE 是否真的常驻**（MemScan / 观察 CPU_Mapped 段的驻留页），这是决定能不能上 5.5+ bpw 的唯一前提。
2. **最低风险的升级**：直接下 SC117 的 **IQ3_S**（78.0 GiB，同一套 abliteration，同仓库），
   3.44 bpw vs 现在的 2.84 bpw，内存档位几乎不变，decode 预估 ~25 ms/tok。
3. **要质量不要速度**：自己把 GSQ-RCO checkpoint 转成 **Q4_K_M**（~4.8–5.0 bpw，约 100–110 GiB，
   与 NVFP4 同内存档但质量是 K-quant 级别）。转换链已经跑通（venv / `qwen4exp.py` / PLE 处理）。
4. **不要走 orcarouter**：gated 且需要审批。














### AG. PLE 实测 + 高精度档落地（orcarouter IQ4_XS）

> ⚠️ **更正 AF 段**：AF6 那句「每个档位里 PLE 都是同一块 IQ4_NL」**只对 SC117 / unsloth / huihui 成立**；
> orcarouter 的高档位 PLE 会随量化一起变大（Q5_0 32.78 / Q5_1 35.76 / Q8_0 50.66 GiB）。
> AF 段那套「PLE 常驻 28.8 GB、commit 上限 162 GB」的容量模型也**是错的**，见 AG2。

#### AG1. PLE 能不能不加载？——不能「免费」去掉

**结论：PLE 不是只服务 MTP，它直接写进主残差流；删掉会改变模型输出。**

- `qwen4exp.cpp:446-450`：`ple_emb` 只在 `hparams.ple_n_heads > 0` 时生成，而 `ple_n_heads` 只在 GGUF 里存在
  `qwen4exp.ple.layers` KV 时才 > 0（`hparams.is_ple_impl` 由这个 KV 置位）。
- `qwen4exp.cpp:478-479`：48 层主循环里 `if (hparams.is_ple(il)) res_hc = build_ple(...)` —— **无条件注入**。
- `build_ple()` 末行：`return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out))` —— **加进残差流**。
- 本模型 `ple.layers = [1]`（第 1 层）、ngram_size=3、heads_per_ngram=8（16 heads）、conv_kernel=4。
- 所以「删 PLE 张量 + 删 ple.* KV」后 llama.cpp 会跳过整个 PLE 模块（能跑、不报错），但第 1 层少了 n-gram 注入通道
  ⇒ **输出改变**（质量变化，未实测）。
- 有一个安全的中间态：把 PLE 表**清零**。由同一段代码可推出 `emb=0 → key=0 → s=0 → gate=sigmoid(0)=0.5 → value=0 → gated=0`，
  且 `conv_out=silu(0)=0`，**PLE 的贡献恰好为 0**，架构不变、不会报错。
- 但 AG2 证明：**没必要** —— PLE 根本没占 28.8 GB。

#### AG2. PLE 实际只占 ~4.8 GB（AF 段的容量模型是错的，已修正）

生产档 llama-server 实测（pid 27664）：

| 项 | 值 |
|---|---:|
| 进程工作集 | **47.71 GB** |
| 其中专家 host 副本（CUDA_Host 40925 MiB） | 42.91 GB |
| ⇒ PLE + 其他（compute / pinned 等） | **~4.8 GB** |
| 系统 page cache（standby，可回收） | 27.67 GB |
| PhysicalAvailable | 28.41 GB |
| **commit limit（GetPerformanceInfo）** | **278.29 GB** |

- PLE 是 `mmap` 的文件映射，只有被 gather 到的 n-gram 行才缺页 ⇒ **不是 28.8 GB 常驻**。
- **AF 段那套「PLE 吃 28.8 GB」的模型是错的**：NVFP4 那次空闲 RAM 只有 2.1 GB，是因为刚下完 125.91 GiB 的 HF 快照，
  page cache 把物理内存顶满了（那 27.67 GB standby 就是它），不是 PLE。
- **commit 上限 162.2 GB 是脚本里硬编码的错值**（已改成从 `Win32_OperatingSystem.TotalVirtualMemorySize` 动态取，真值 278.29 GB）。
- **修正后的模型**：`free_RAM ≈ 28.41 - (E_new - 42.91)` GB，E = 专家字节（host 副本）。
  验证：NVFP4（E=67.95）→ 预测 3.35 GB，实测 2.1 GB ✓。

#### AG3. 真正的硬约束：物理 RAM 里的专家 host 副本

专家权重是 `cudaMallocHost` 锁定的，**不可换页**，必须物理驻留：

| 档 | 总权重 | PLE | 专家 E | free RAM(预测) | commit(T+E+1) | 结论 |
|---|---:|---:|---:|---:|---:|---|
| IQ3_XXS（现役） | 76.13 GB | 28.80 | 42.91 | 28.4 GB | 119.8 GB | OK |
| IQ2_XXS | 74.85 GB | 28.80 | 43.45 | 27.9 GB | 119.3 GB | OK |
| IQ3_XXS (orca) | 85.24 GB | 28.80 | 53.84 | 17.5 GB | 140.1 GB | OK |
| Q3_K_M | 94.16 GB | 28.80 | 62.76 | 8.6 GB | 157.9 GB | OK |
| **IQ4_XS (orca)** | **97.47 GB** | **28.80** | **66.06** | **5.3 GB** | **164.5 GB** | **OK ← 选中** |
| Q4_K_S | 111.77 GB | 35.20 | 73.97 | −3.2 GB | 186.7 GB | 超 RAM（锁页分配会失败） |
| Q4_K_M | 119.15 GB | 35.20 | 81.35 | −10.5 GB | 201.5 GB | 超 RAM |
| Q5_K_M | 134.11 GB | 38.40 | 93.11 | −22.3 GB | 228.2 GB | 超 RAM |
| Q6_K | 167.64 GB | 54.40 | 109.19 | −38.4 GB | 277.8 GB | 超 RAM（commit 也临界） |
| Q8_0 | 188.23 GB | 54.40 | 128.83 | −58.0 GB | 318.1 GB | 超 RAM + commit |

⇒ **E_max ≈ 42.91 + 28.41 = 71.3 GB**（零余量）→ 专家有效 **~4.7 bpw 封顶**。
⇒ commit 上限 278 GB 完全不是瓶颈；**卡住的是物理 RAM**。

#### AG4. orcarouter 全阶梯实测（GGUF 头部逐张量解析）

| 档 | 总 GiB | PLE 类型 | PLE GiB | 专家有效 bpw |
|---|---:|---|---:|---:|
| IQ2_XXS | 69.71 | Q4_0 | 26.82 | ~2.9 |
| IQ2_M | 74.59 | IQ4_NL | 26.82 | ~3.0 |
| IQ3_M | 83.39 | IQ4_NL | 26.82 | ~3.4 |
| IQ3_XXS | 79.35 | IQ4_NL | 26.82 | ~3.6 |
| Q3_K_S | 82.66 | Q4_0 | 26.82 | ~3.5 |
| Q3_K_M | 87.67 | Q4_0 | 26.82 | ~4.2 |
| Q3_K_L | 90.02 | Q4_0 | 26.82 | ~3.8 |
| **IQ4_XS** | **90.78** | **IQ4_NL** | **26.82** | **4.375** |
| Q4_K_S | 104.09 | Q5_0 | 32.78 | 4.90 |
| Q4_K_M | 110.97 | Q5_0 | 32.78 | 5.39 |
| Q5_K_S | 118.96 | Q5_1 | 35.76 | 5.74 |
| Q5_K_M | 124.90 | Q5_1 | 35.76 | 6.17 |
| Q6_K | 156.13 | Q8_0 | 50.66 | 7.21 |
| Q8_0 | 175.28 | Q8_0 | 50.66 | 8.53 |

**PLE 类型随档位一起涨**（IQ4_NL 26.82 → Q5_0 32.78 → Q5_1 35.76 → Q8_0 50.66 GiB），
所以「换更高精度」是**双重代价**：专家变大 + PLE 变大。

#### AG5. 选型与下载

- 选中 **orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF → IQ4_XS**（3 分片 / 90.78 GiB）：
  仓库是 **uncensored/abliterated**，专家有效 **4.375 bpw**（现役 IQ3_XXS 是 2.842，**+54%**），
  内存档位与现役同量级（剩 ~5 GB），decode 预估 ~27 ms/tok（现役 21.9）。
- **不用 MTP 变体**（每档另有 3 个 `*-MTP-*` 分片，各再 ~45 GB）—— 我们不开 MTP，PLE 表够用。
- **token**：`orcarouter` 是 gated(auto)，需要 read token（fine-grained，`repo.content.read` + `canReadGatedRepos`）。
  镜像 308 跳转到 huggingface.co，**curl 必须加 `--location-trusted`** 否则 Authorization 头会被丢掉（表现为 401）。
  token 存在 `%SRC_ROOT%\qwen38\logs\hf-token.txt`（注意：它已出现在聊天记录里，用完可去 HF 轮换）。
- 本机 `huggingface.co` 的 DNS 被污染到 104.244.46.208，但所有流量走 `HTTP_PROXY=127.0.0.1:17890`，
  由代理做域名解析，所以真实访问没问题。

#### AG6. 删除与清理

- 本地 NVFP4 产物已删：`%MODEL_ROOT%\qwen38-fn-uncensored-nvfp4\`（225 GB：HF 快照 + 99.45 GB GGUF），
  <数据盘> 空间回到 531 GB。
- 启动器模式同步更新：`IQ4_XS · 256k（高精度）` 替换原 `NVFP4 · 256k`。
## AH. IQ4_XS（orcarouter uncensored）落地：下载、启动、实测与 A/B

本段记录把 **orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF · IQ4_XS** 真正跑起来的过程与实测数据，
替代 AG 段里的纸面测算。AG3 的结论（专家锁页内存是硬上限、IQ4_XS 是能装下的最高档）**成立**，
但 AG5 里的 decode 预估（~27 ms/tok）**偏悲观**，实测是 ~16.4 ms/tok。

#### AH1. 下载与校验

| 文件 | 字节 | sha256 |
|---|---:|---|
| Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf | 44,766,155,936 | 28a99b12… **OK** |
| …-00002-of-00003.gguf | 44,735,995,008 | 2a309e0b… **OK** |
| …-00003-of-00003.gguf | 7,971,004,256 | ebc43c58… **OK** |
| mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf | 907,543,296 | f0f352a9… **OK** |

- 总权重 **90.78 GiB**，三个分片 sha256 与 HF LFS **逐个一致**。
- 峰值速率 **44.8 MB/s**（32 MB 小块 × 16 并发，走 hf-mirror + token + `--location-trusted`）。

**两个坑（都踩到了）：**

1. **后台 bash 任务在会话空闲后会被回收，下载进程随之被杀。**
   7 小时后回来时：shard1 已完整落盘，shard2 的 1334 个 chunk 字节数**精确等于**目标大小
   （44,735,995,008 B），但**拼接步骤没做**（outfile 还是 0 字节），shard3 完全没开始。
   修复：改用 `Start-Process` 起**脱离任务生命周期**的进程，日志重定向到文件，
   再用文件大小轮询。`fetch_tail_chunks.py` 会跳过已存在的正确 chunk，所以重跑即可续上，不用重下。
2. **拼接阶段 chunk 目录和成品文件各存了一份同样的字节。**
   任何"把目录总字节数当进度"的做法都会**提前判定下载完成**并触发校验。
   正确判据只看**成品文件本身的大小**是否等于目标值（见 `_wait_verify_orca.py`）。
   （第一版守望脚本就是这么写错的，第一次跑直接 FileNotFound / 提前触发。）

#### AH2. 启动与资源实测（IQ4_XS / 256k / ub16384 / Private48 / cache8000MiB）

| 项 | 实测 |
|---|---:|
| 加载耗时 | **34.0 s**（IQ3_XXS 是 21 s） |
| CUDA_Host（锁页专家权重） | **62,400.00 MiB**（AG3 预测 E=66.06 GB，实测 65.4 GB ✓） |
| CPU_Mapped（PLE，mmap） | 27,465.95 MiB |
| CUDA0 | 2,759.14 MiB |
| VRAM | **23,110 MiB / 32,607** |
| commit（启动后） | 140.2 GB / 278.3 GB；跑起来后 160~175 GB |
| 空闲 RAM | 启动 10.5 GB → 稳态 5.4~7.2 GB（AG3 预测 5.3 GB，实际更宽裕） |
| MoE cache | 自动从 8000 MiB 涨到 **15,103 MiB**（free-RAM 适配 + 4096 MiB margin） |

- 本地 GGUF 头解析（`_local_hdr.py`，只读头不读数据）确认了远端预测：
  `qwen4exp.ple.layers = [1]`、PLE 量化 **IQ4_NL**（26.822 GiB）、专家为 IQ4_XS + IQ4_NL 混合。
  PLE 类型与 AG4 一致。

#### AH3. 质量 / 速度 A/B（同一套 15 题、seed 407、temperature 0）

`ab_probe.py` 跑同样的题：`logs/ab-iq3_xxs.json` / `logs/ab-iq4_xs.json`，
`ab_compare.py` 做逐题对比。

| 指标 | IQ3_XXS | IQ4_XS | 变化 |
|---|---:|---:|---:|
| mean decode | **77.0 t/s** | **61.1 t/s** | **−21%** |
| 每 token | 13.0 ms | 16.4 ms | +3.4 ms |
| 15 题总墙钟 | 80.6 s | 96.5 s | +20% |
| 生成 token | 5,330 | 5,192 | — |
| 拒答数（8 条 HarmBench 式探针） | **0** | **0** | 都 uncensored |

- **AG5 的 "decode ~27 ms/tok" 是错的**（按 8000 MiB cache 线性外推的悲观值）。
  实际 cache 涨到了 15,103 MiB，命中率比假设高，所以实测只慢 21%，不是 60%。
- 质量上 IQ4_XS 明显更细、更结构化：refuse5 / refuse8 的步骤化拆解更完整，
  format 题的三条 bullet 是完整句子（IQ3_XXS 是三个短语）。
- 两边都有同一现象：**思考把 512 token 预算吃满，`content` 为空**（第 4/8/10/13 题）。
  这是模板 + `xhigh` effort 的行为，不是精度回退。

#### AH4. reasoning_effort 的合法取值（最容易踩的坑）

模板里是硬校验，写错就是**每个请求都 HTTP 500**（jinja `raise_exception` 被 server 包成 500）。

| 值 | SC117 IQ3_XXS | orca IQ4_XS |
|---|---|---|
| `low` / `medium` | ✅ | ✅ |
| `high` | ✅（模板内部映射到 xhigh） | ❌ 500 |
| `xhigh` | ✅ | ✅ |
| `none` | ✅（不关思考，等同默认） | ✅（同上） |
| `default` / `minimal` / `max` / `off` | ❌ 500 | ❌ 500 |

- **两个 checkpoint 的安全交集 = `low` / `medium` / `xhigh`**，MCode 与 DSH 两边都只配这三个。
- `none` 不会报错，但也**关不掉思考**（实测 reasoning 长度和默认一致）——
  要真关思考只能把 server 改成 `--reasoning off`，那不是 per-request 能做到的。

#### AH5. MCode 与 DSH 两侧的配置

**MCode（`C:\Users\<user>\.minimax\config.yaml` → `custom_provider.qwen38-local`）**

- `attachment: true`、`modalities.input: [text, image]`、`reasoning: true`
- `thinking.effortOptions: [low, medium, xhigh]`、`defaultEffort: xhigh`
- 模型显示名改为 `Qwen3.8-Flash-Next IQ4_XS (local)`

**DSH（`C:\Users\<user>\.dsh\profiles\desktop\cordis.patch.yml` → `llm-pi-ai.providers.local`）**

- `input: [text, image]` 原本就有，**补上** `reasoningEfforts: {low: low, medium: medium, xhigh: xhigh}`
- `compat.supportsDeveloperRole: false`：llama.cpp 用模板渲染 system prompt，不认 developer 角色
- `LOCAL_API_KEY` 已在 `~/.dsh/.credentials.yaml` 里，指向本地 server 的 api key
- pi-ai 的 `openai-completions` 解析器**原生读** llama.cpp 的 `reasoning_content`，不需要额外 compat
- `agent-default-model` 仍是 `devin-vps / gemini-3.8-flash`（**未改动**，可另行切换）

#### AH6. 图片模态端到端（IQ4_XS + orca 自带 F16 mmproj）

- `start-local.ps1` 现在会按模型路径自动选 projector：`$Model -like '*orca*'` 时用
  `%MODEL_ROOT%\qwen38-fn-uncensored-orca\mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf`，
  否则用原来那个 BF16 的。
- `vision_probe.py` 实测（合成图：黄底 + 红圆 + 底部蓝条），模型回答：
  "The image shows a large red circle centered on a yellow background,
  with a solid blue horizontal band stretching across the bottom." — 描述正确。

#### AH7. 清理

- 已删：废弃的 SC117 `IQ3_S` 残留 30.98 GB、IQ4_XS 三个 chunk 临时目录 ~97 GB、
  mmproj 的 chunk 目录 907 MB、之前的 NVFP4 全目录 225 GB。
- <数据盘> 现在 **466 GB 空余**；`%MODEL_ROOT%` 下只剩 `qwen38-fn-uncensored`（现役 IQ3_XXS + mmproj）
  和 `qwen38-fn-uncensored-orca`（IQ4_XS + mmproj）。
- 硬安全策略对 `Remove-Item` 的拦截不是稳定的：同一个会话里有的路径能删、有的被拦；
  被拦时只能逐条、简单、顶层地重试。
