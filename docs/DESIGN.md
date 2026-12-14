# 设计文档：Qwen3.8-Flash-Next 单卡 MoE 推理运行时

> 适用范围：Windows 原生 + 单张消费级 GPU（RTX 5090，32 GB）+ 大内存主机（96 GB）
> 代码基线：llama.cpp @ upstream 781dbc5 + 本 fork 的 66 个提交
> 文档版本：**rev.2 / 2026-11-16** —— rev.1 对 **prefill 路径**与 **resident 层**的描述有误，本版按代码更正

---

## 0. 本版更正（rev.1 → rev.2）

rev.1 把 prefill 理解成「按 token 挑去重专家上传」，把 resident 层理解成「常驻的热层」。
两处都与实现不符。本版按代码重写，证据位置一并给出：

| 项 | rev.1 的说法 | 实际实现 | 证据 |
|---|---|---|---|
| prefill 路径 | 「批量流式上传：传多少取决于这批 token 激活了多少**互不相同**的专家」 | **按层整层预取、用完即释放**（FSDP / ZeRO-3 式）。token 一多，每层 512 个专家几乎必然全被选中，所以干脆整层传 | `src/llama-context.cpp` `sched_copy_experts()`；`ggml/src/ggml-backend.cpp` `ggml_backend_sched_stage_host_weights()` |
| 上传粒度 | 单一级 | **两级**：路径选择看 `miss_rate` 预测；层内上传粒度看 token 数（≥256 → 整层单次传输，否则读回路由 id 逐专家传） | `llama-context.cpp` 路径判定块 + `upload_min_tokens` |
| resident 层 | 「常驻专家（热层）」，与动态 cache 并存 | **prefill 专用**：prefill 时走 device-to-device 不碰 PCIe；decode 前默认释放，把 VRAM 预算让给动态 cache banks | `llama-context.cpp:982`；`llama-moe-cache.cpp:880-886`；`llama_moe_cache_resident_released()` |

另外本版把 §11 的「被推翻的假设」补成三条（原 rev.1 只有一条）。

---

## 1. 这套东西要解决什么问题

Qwen3.8-Flash-Next 是一个 **120.8 B 参数的稀疏 MoE**：

| 项 | 值 |
|---|---:|
| 层数 | 48 |
| 每层专家数 | 512 |
| 每 token 激活专家数 | 10（GGUF 里 `qwen4exp.expert_used_count = 10`） |
| 专家权重总量 | 120,796,102,656 参数，占全模型 **68%** |
| PLE（`per_layer_token_embd`） | 51,200,245,760 元素，单独占 26.82 GiB（IQ4_NL） |
| 上下文 | 262,144（native） |

**约束**：一张 32 GB 的卡装不下专家权重；一台 96 GB 的主机装得下，但**装下之后怎么喂给 GPU** 才是问题。

传统做法有两条路，都不够好：

- **全 CPU offload**：每次前向都要把激活过的专家从内存搬到 GPU。PCIe 4.0 x16 实测单向 ~25 GB/s，
  而每生成一个 token 需要搬 10/512 的专家权重的若干份，算下来每 token 的搬运量是 0.5 GB 级别，
  光搬运就吃掉大部分时间。
- **全 VRAM**：根本放不下。

本项目的核心命题是：**把「搬哪些字节」这件事交给一个缓存 + 一个预测器**，
让绝大多数 token 的专家完全不用搬。

---

## 2. 总体架构

```
   HTTP (OpenAI compatible)
        |
   llama-server (tools/server)
        |
   llama_context  ---- 调度决策层
        |                 - 路径判定（cache / prefill）
        |                 - MoE cache 动态 resize
        |                 - sched_shrink（prefill 后释放计算缓冲）
        |                 - resident 层释放（decode 前）
        v
   ggml_backend_sched  ---- 调度/暂存层
        |                 - 3 槽 staging ring（FSDP/ZeRO-3 双缓冲）
        |                 - copy callback（专家上传）
        |                 - GGML_SCHED_ASYNC_INPUTS（异步拆分输入拷贝）
        v
   MoE cache (src/llama-moe-cache.cpp)  ---- 缓存层
        |                 - VRAM banks（热专家，decode 用）
        |                 - resident 层（prefill 用）
        |                 - slot map + GPU 侧查找
        |                 - 命中率统计（miss_rate）
        v
   ggml-cuda
        |                 - GGML_OP_MOE_FETCH（GPU 侧 slot 查找）
        |                 - moe-fetch.cu / top-k.cu
        |                 - 专家权重的 page-locked host buffer (CUDA_Host)
        v
   GPU
```

两条**互斥**的数据路径贯穿其中，这是整个设计的骨架。

### 2.1 Prefill 路径：按层整层预取、用完即释放（FSDP / ZeRO-3 式）

这是 rev.1 讲错最多的地方。正确的心智模型是：**把每一层的专家当成一个 ZeRO-3 分片，
prefill 时按层 all-gather 上来，算完就扔掉。**

**为什么是整层，而不是挑去重后的专家**

代码里的原话（`llama-context.cpp`，`sched_copy_experts()`）：

```
// number of tokens above which the ids of the experts are not read back and the layer is uploaded
// as a whole. in a batch of that size practically every expert of the layer is selected, so the
// readback is pure overhead: it forces a full device synchronization on every single layer, which
// stalls the DMA engine and prevents the upload from running at the full PCIe bandwidth.
if (upload_min_tokens > 0 && n_tok >= upload_min_tokens) {   // 默认 256
    // upload the whole layer of experts in a single transfer
```

三个要点：

1. **token 一多 ⇒ 整层的专家都会被用到**。所以「按 token 去重再上传」在 prefill 上没有任何收益。
2. **去重需要把路由 id 从 GPU 读回 host**。这一步会**每层强制一次 device synchronization**，
   把 DMA 引擎卡住，PCIe 带宽跑不满（理论 28 GB/s，实际掉下来）。
3. **整层上传不需要读回 id**：destination 被完整覆盖，没有 padding 要处理。
   整层 = 一次连续的大块 DMA，是最省事的形态。

因此 prefill 的上传粒度是二级决策：

| 条件 | 上传形态 | 代码 |
|---|---|---|
| `n_tok >= LLAMA_MOE_UPLOAD_MIN_TOKENS`（默认 **256**） | **整层一次传输**（`ggml_nbytes(src)`） | `sched_copy_experts()` 快路径 |
| 否则 | 读回路由 id，逐专家上传 | 同函数慢路径（cache 路径的小 ubatch 走这条） |

**为什么能「预取」（上传与计算重叠）**

`ggml_backend_sched_stage_host_weights()`（`ggml/src/ggml-backend.cpp`）把 host→device 拷贝的
**destination 放进一块专用 staging buffer**，而不是交给图分配器。原因写在注释里：
destination 不能和计算的临时量共享内存，否则 allocator 会把上一层的上传目标发给后一层的临时量，
直接把还在被读的权重覆盖掉。

这块 staging buffer 是一个 **ring of N 个 slot**（`GGML_SCHED_STAGE_SLOTS`，默认 **3**）：

```
// the staging buffer is a dedicated device buffer with a ring of slots: the copies of split i use the
// slot i % n_slots, so that the upload of a split can be in flight while the compute of the previous
// splits is still running (FSDP/ZeRO-3 style double buffering).
```

顺序保证靠事件：split *i* 的上传要等**上一次用过这个 slot 的 split 的计算**结束
（`copy_slot_last_use` / `copy_dst_last_use` + `ggml_backend_event`）。

所以整条 prefill 流水线是：

```
        层0        层1        层2        层3   ...
上传 → [slot0]   [slot1]   [slot2]   [slot0]  ...
计算    ▓▓▓        ▓▓▓        ▓▓▓        ▓▓▓
           ↑         ↑
      slot0 被层3 复用时，层0 的计算早已完成（事件保证）
```

**「用完即释放」体现在三个地方**

1. **进 prefill 前**：动态 cache banks 被卸掉（`moe_cache_resize(0, want_res)`）。
   VRAM 里只剩 staging ring + 计算缓冲 + 可选的 prefill-resident 层，
   不再背着 decode 用的 idle bank。
2. **层与层之间**：staging ring 是固定 3 槽，第 L 层的专家字节在第 L+3 层时被覆盖，
   而事件保证第 L 层的计算那时早已读完。**专家权重在 VRAM 里的驻留窗口只有 3 层。**
3. **prefill 结束**：resident 层（如果开了）在 decode 开始前被释放（见 §2.4）。

**代价**：整层传输的字节数 = 整层专家权重（IQ4_XS 下约 1.3 GB/层，48 层 ≈ 63 GB/次 prefill）。
PCIe 4.0 x16 @ 28 GB/s ⇒ 纯 DMA 约 2.2 s，摊在大 ubatch 上就是 §6.2 的 prefill 吞吐。

### 2.2 Cache 路径：按专家取（per-expert fetch）

- 保留 MoE cache，把这一批切成**小 ubatch**（默认 8 token）。
- 每个 ubatch 的专家 id 由 GPU 侧查找（`GGML_OP_MOE_FETCH`）在 slot map 里解析，
  命中的专家**根本不用搬**，只有 miss 的专家需要上传。
- 优点：命中率高时几乎零搬运。
- 缺点：单次上传小，带宽低（~3.7 GB/s），但**只在 miss 时才发生**。

这条路径是 **decode 的主路径**。prefill 阶段 cache 的 slot map 几乎覆盖不到东西
（实测 prefill 阶段只有 1.92 / 50.98 GiB 命中），所以 prefill 不适合靠 cache 命中来省带宽。

### 2.3 两级决策：走哪条路 × 上传多细

这是容易混淆的地方，拆开看：

| 决策 | 判据 | 目的 |
|---|---|---|
| **① 路径选择**（cache 还是 prefill） | 上一次 forward 的 `miss_rate` 预测 | 决定「保不保留 cache banks」「用不用小 ubatch 切片」 |
| **② 上传粒度**（整层还是逐专家） | 当前 split 的 token 数（阈值 256） | 决定「一次 DMA 搬一整层，还是读回 id 逐个搬」 |

① 的判据：

```
predicted_misses = n_new_tokens * miss_rate_of_last_forward

cache_path  <=>  miss_threshold > 0
             and miss_rate_valid()
             and predicted_misses < miss_threshold
             and n_new_tokens <= cache_max_tokens
```

代码位置：`src/llama-context.cpp`（`llama_context::decode()` 开头）。

设计上的取舍：

- **预测器只统计 decode 路径**（只有小 batch 的 forward 才会走 GPU 侧查找、才有 trace）。
  所以第一次大批量请求时命中率未知，走 prefill 路径（安全的默认值），
  之后由一次 decode 把 cache 暖起来、再自举切到 cache 路径。
- 阈值是一个**绝对 token 数**而不是比例，因为搬运成本正比于 miss 的专家字节数，
  而每个专家的大小是常数——用 token 数当阈值比用比例更直观。
- `cache_max_tokens`（出厂默认 1024，本部署用 **128**）给 cache 路径的 ubatch 数量封顶：
  一次 10k token 的 prompt 如果走 cache 路径要切成 1250 个 ubatch，调度开销不划算。

② 的判据见 §2.1。**两条路径都会用到整层上传**：cache 路径下如果某个 ubatch 的 token 数
大于 256（受 `LLAMA_MOE_CACHE_UBATCH`=8 限制，实际上不会），也会整层传。

### 2.4 resident 层：prefill 专用

代码里的定义（`llama-moe-cache.cpp:880-886`）：

```
// the resident layers: their experts stay in VRAM for good. the prefill reads them from the
// cache instead of uploading them, and the decode does not have to upload them either.
// they are spread over the layers, so the PCIe traffic of the prefill is spread over the
// whole forward pass instead of arriving in one burst.
// LLAMA_MOE_RESIDENT=0 disables them, LLAMA_MOE_RESIDENT=N sets their number
// LLAMA_MOE_RESIDENT_MIB is the VRAM budget for them, it is taken from the free VRAM and not
// from the budget of the dynamic cache, which keeps its hot experts for the decode
```

**它到底解决什么问题**：prefill 时，resident 层的专家**不走 PCIe**，
而是从 cache 做的 device-to-device 拷贝（`sched_copy_experts()` 快路径里专门处理了这一支）。
而且 resident 层是**均匀分布**在各层上的（`is_res[idx[(k*idx.size())/n_res]] = 1`），
所以被省掉的那部分 PCIe 流量是**摊在整个 forward 上**的，而不是集中在某几层形成爆发。

**它什么时候被释放**：默认 `LLAMA_MOE_RESIDENT_RELEASE` 未设置 ⇒ `resident_released()` 返回 true ⇒
在 decode 开始前释放：

```
// release prefill-only resident layers before measuring free VRAM so decode gets the whole budget
const bool keep_res = moe_cache->resident_configured() && !moe_cache->resident_released();
if (moe_cache->has_resident() && !keep_res) {
    llama_moe_resize(0, false);
}
```

⇒ **resident 的「常驻」只常驻到 prefill 结束**。这是它作为 **prefill 专用加速** 的关键：
decode 阶段用的是动态 cache banks，它们按「空闲显存 − margin」生长，需要整块预算，
所以 prefill-only 的 resident 层必须在 decode 前让位。
（如果显式设 `LLAMA_MOE_RESIDENT_RELEASE=0`，它才会一直留到 decode，
那时 decode 也能直接读 cache 不上传——但那是调试选项，会挤掉动态 cache 的预算。）

**开关语义**

| 变量 | 含义 |
|---|---|
| `LLAMA_MOE_RESIDENT=0` | 关闭 |
| `LLAMA_MOE_RESIDENT=N` | 指定 resident 层数（均匀分布在各层上） |
| `LLAMA_MOE_RESIDENT_MIB` | resident 的 VRAM 预算，**从空闲 VRAM 取，不占动态 cache 的预算** |
| `LLAMA_MOE_RESIDENT_RELEASE=0` | 不在 decode 前释放（调试用；生产上不要开） |

**本部署实际没有启用 resident**：生产配置是 `LLAMA_MOE_RESIDENT=-1` + `LLAMA_MOE_RESIDENT_MIB=0`，
而 `resident_configured()` 要求 `RESIDENT > 0` 或 `RESIDENT_MIB > 0` ⇒ **返回 false，一层 resident 都没有**。
想试的话用 `start-local.ps1 -ResidentMiB <N>` 打开。

---

## 3. 关键机制

### 3.1 专家权重放在 page-locked host buffer 里

这是整个 fork 里最重要的一行代码。

```
cudaHostRegister(existing_range)  ->  39.97 GiB 在 0.6 ms 内"注册"完
                                     但上传带宽只有 5..16 GB/s
cudaMallocHost(pinned_buffer)     ->  上传带宽 28 GB/s
```

**`cudaHostRegister` 并不真的锁页**。它只是登记一段地址范围让 CUDA 知道，
页面仍然可以被操作系统换出，换出后的 DMA 就会走一个极慢的路径。
所以本 fork 不用 `cudaHostRegister`，而是让 CUDA backend 直接分配一段
**`CUDA_Host` buffer type**（即 `cudaMallocHost` 分配的内存）来放专家权重。

相关的代码路径：

| 文件 | 作用 |
|---|---|
| `src/llama-model-loader.cpp` | 加载时把路由专家复制进 page-locked buffer（`LLAMA_MOE_PRIVATE_EXPERTS`） |
| `src/llama-moe-cache.{h,cpp}` | `llama_moe_pinned_host_buffer_type()` / `pin_host_experts()` / `unpin_host_experts()` |
| `src/llama-context.cpp` | 上下文拥有这些 pin 区间，销毁时释放 |

一个历史坑：**pin 原本是 MoE cache 构造函数的副作用**。于是
「`--moe-cache-mib-max 0`（完全不用 cache）」的运行会从**未锁页**内存上传专家：
3.7 GB/s，prefill 慢 3 倍。所以 pin 被提到 model loader / context 层，
与 cache 是否存在解耦。

### 3.2 MoE cache

- 每个 GPU 一份 bank，bank 里放最近用过的专家权重。
- 每层在 host 内存有一张 **slot map**：专家 id -> bank 里的 slot。
- 调度器把 slot map 拷到设备后，copy callback 负责把缺的专家补上去。
- **动态 resize**：`llama_moe_cache::resize()` 可以在运行时重建 bank。
  旧 bank 先释放再建新的；如果新的预算放不下就恢复旧的，再不行就禁用 cache。
  这个能力是 §3.3 的前提。
- **resident 层**（prefill 专用，详见 §2.4）：指定数量的层的专家在 prefill 期间留在 VRAM，
  prefill 从 cache 读、不上传；decode 前默认释放。

### 3.3 Cache 预算自动适配空闲内存（受硬上限封顶）

margin 由 `--moe-cache-mib-margin`（默认 1536 MiB，本部署 4096 MiB）控制 cache 在空闲显存里的生长；
`--moe-cache-mib-max` 是**硬上限**：banks = min(空闲显存 − margin, 上限)，`0` = 禁用。
原先的 env `LLAMA_MOE_CACHE_GROW_MARGIN_MIB` **已退役**：不再驱动 margin，检测到只打 WARN。

```
空闲显存 = GPU 空闲显存
可用预算 = 空闲显存 - margin
cache banks = min(可用预算, --moe-cache-mib-max)
```

实测：IQ3_XXS 长跑时 cache 稳定在 **13,905 MiB**，IQ4_XS 起来后涨到 **15,103 MiB**。
配置里的 `--moe-cache-mib-max 8000` 是**硬上限**（旧名 `--moe-cache-mib` 仍是可用别名，已 deprecated）。

> **语义变化注记**：上面 13,905 / 15,103 MiB 是旧语义下测的——当时 `--moe-cache-mib` 只当「初始值」、
> 实际被忽略，banks 只由「空闲显存 − margin」决定。新语义下同样的配置带 `--moe-cache-mib-max 8000`
> 会把 banks 封在 8000 MiB，这两个数字不再可复现。

这条能力依赖 §3.2 的动态 resize——所以它和「路径判定」是配套的：
prefill 之前先把动态 bank 卸掉（腾出 VRAM），prefill 之后再按空闲内存重建。

> 注意 `moe_cache_resize()` 会**重建 bank ⇒ LRU 被清空**。
> 所以「prefill 路径每请求都卸载再重建 cache」在多轮对话里是净负收益
> （每请求 74 ms 卸载 + 142 ms 重建 + ~2.2 GiB 专家重取），
> 这正是 §2.3 的预测器要解决的问题：命中率够高时干脆别卸载。

### 3.4 PLE（per_layer_token_embd）

Qwen3.8-Flash-Next 在第 1 层有一个 n-gram embedding 表（51.2 B 元素），
它的输出**直接加进主残差流**，所以不能简单地关掉。

| 事实 | 结论 |
|---|---|
| `qwen4exp.ple.layers = [1]` | 只有第 1 层有 PLE |
| `build_ple()` 的返回值直接 `ggml_add` 到 hidden | 删掉会改变模型输出 |
| 把 PLE 表清零 | 贡献恰好为 0（emb=0 -> key=0 -> s=0 -> gate=0.5 -> value=0） |
| PLE 是 mmap | **只被 gather 到的 n-gram 行会缺页**，不是 26.82 GiB 常驻 |

实测：PLE + 其他非专家部分合计只占 **~4.8 GB** 工作集（Qwen4-35B 上 PLE 单独约 5.2 GiB 常驻）。

早期结论是「**不要动 PLE**——它不是内存瓶颈，也不是性能瓶颈」，**这条已被推翻**：
直读（`LLAMA_PLE_DIRECT_IO=1`，并发 unbuffered read，完全不建 mmap）把 PLE 驻留降到 0，
代价是 decode −2.3%、TTFT 持平（12 条真实改写请求，逐条配对：decode −2.72 t/s，
CI −4.05..−1.39；TTFT −2.87 ms，CI −23.98..18.24，不显著）。

实现要点（`src/llama-mmap.cpp` 的 `llama_direct_reader`）：

| 机制 | 作用 |
|---|---|
| 整个文件不建 mmap | 进程里只要有 section，所有 OVERLAPPED 并发读都被串行化，连读另一个文件也一样（47.8 → 92.4 μs/read） |
| 常驻线程池并行 submit | 每批新建线程反而更慢（27k 行 prefill：827 ms vs 常驻池 87 ms） |
| 按行号去重 | prefill 31616 行里 14.7% 重复，submit 是瓶颈时直接省这部分 |
| `apply()` 之后提前提交 | IO 与 graph build、以及 `set_inputs` 前那次 `sched_synchronize` 重叠 |
| `LLAMA_PLE_DIRECT_IO` 分档 | `prefill` / `decode` / `1`(=全开) / `0`(=mmap)；全开档才不建 mmap |

> mmap 这条路之后大概率会砍掉，换成我们自己的缓存机制——能控制驻留量，而不是交给 OS 决定。

PLE 的一个细节：它按 n-gram 前缀做随机行访问，
所以 `src/llama-mmap.cpp` 加了预取（`LLAMA_PREFETCH_TOUCH`），
在 macOS 上用 GCD 并发 fault 目标页。Windows 上当启用了 private experts 时，
mmap 预取会被跳过（`init_mappings: skipping mmap prefetch for shard N (private experts enabled)`），
因为那部分内存已经不是 mmap 了。

### 3.5 调度层

| 改动 | 作用 |
|---|---|
| `GGML_SCHED_ASYNC_INPUTS` | 把 host->device 的输入拷贝拆到独立 stream，和计算重叠 |
| `LLAMA_SCHED_SHRINK_AFTER_PREFILL` | prefill 之后释放占满的计算缓冲，decode 期间不占着 |
| `LLAMA_GRAPH_CACHE` | 按小 batch shape 缓存计算图 |
| `ggml_backend_sched_stage_host_weights` | 分 split 暂存 host 权重 + **3 槽 staging ring**（FSDP/ZeRO-3 双缓冲） |
| copy callback（`sched_copy_experts`） | 调度器把「缺的专家」交给回调去补；≥256 token 时走整层快路径 |
| `ggml_backend_sched_set_copy_upload_backend` | 把上传放到独立 stream，与计算重叠 |

### 3.6 CPU help（可选，默认关）

`LLAMA_MOE_CPU*` 系列让 CPU 帮忙做部分专家计算（并行接收 kernel、AVX2 多 token down kernel、
自适应 PCIe 准入预算）。在 5090 + 96 GB 内存的配置下**没有启用**——PCIe 不是瓶颈，
让 CPU 分担反而会抢走主机内存带宽。

---

## 4. 改动清单（66 个提交）

| 子系统 | 提交 | 说明 |
|---|---:|---|
| MoE cache / fetch | 9 | GPU 侧查找、page-locking、resident、动态 resize、miss 预测 |
| 调度 / 图缓存 | 6 | 异步输入拷贝、staging ring、graph cache、延迟释放 |
| Qwen4Exp 模型 | 6 | QSA 稠密短序列、HC mix 融合、GDN gate、PLE |
| MTP 推测解码 | 13 | 粗粒度 LM head、深度控制器、停止规则、context lookup |
| Metal 后端 | 21 | HC mix 融合、few-token MoE kernel、barrier 削减、profiling |
| Windows / 平台适配 | 8 | 主机时钟、HC mix、CPU help、CUDA 注册 |
| profiling / 诊断 | 3 | 主机时间、NVTX、图统计 |

完整列表见 `patches/` 下的 66 个 patch，主题按提交信息分组。

---

## 5. 关键设计取舍

| 决策点 | 选项 | 选定 | 理由 |
|---|---|---|---|
| 专家 host 内存 | mmap / cudaHostRegister / cudaMallocHost | **cudaMallocHost** | 只有它真锁页：28 GB/s vs 3.7 GB/s |
| pin 的归属 | cache 构造时 / model loader | **model loader** | 无 cache 时也要锁页，否则 prefill 慢 3 倍 |
| prefill 上传粒度 | 按 token 去重逐专家 / 整层一次 | **整层一次**（≥256 token） | token 一多全层都被用到；读回 id 每层强制同步，DMA 跑不满 |
| prefill 的重叠 | 同步拷贝 / 3 槽 staging ring | **staging ring** | 上传第 L+1 层与计算第 L 层重叠（FSDP/ZeRO-3 式） |
| 路径选择 | 固定 / 按命中率预测 | **按预测** | 固定阈值在长 prompt 和短 prompt 上表现相反 |
| 缓存预算 | 固定 / 跟随空闲内存 | **跟随空闲** | 机器内存不同，硬编码会浪费或 OOM |
| resident 层 | 常驻到 decode / prefill 专用 | **prefill 专用** | decode 的动态 cache 需要整块空闲显存 |
| PLE | 保留 / 清零 / 删除 | **保留** | 删掉改模型输出；它只占 ~4.8 GB，不是瓶颈 |
| MTP | 开 / 关 | **关** | 深度控制器不稳定，且 MTP 变体权重要额外 ~45 GB |
| 上下文 | 256k / 降级 | **256k** | KV 在 GPU 上，实测 VRAM 27.3 / 32.6 GB 有余量 |
| 上下文与精度 | 降上下文换精度 | **不换** | 内存够，且上下文是硬需求 |

---

## 6. 性能模型与实测

### 6.1 容量模型（这是硬约束）

专家权重以锁页副本常驻物理内存，**不可换页、不可回收**：

```
free_RAM ≈ PhysicalAvailable - (E_new - E_current)
E_max    ≈ E_current + PhysicalAvailable
         ≈ 42.91 GB + 28.41 GB = 71.3 GB   (零余量)
```

由此推出**专家有效位宽上限 ≈ 4.7 bpw**。更高的档位（Q4_K_S 起）在物理内存里放不下，
无论 commit limit（278 GB）看起来多充裕——commit 不是瓶颈，**物理内存里的锁页副本才是**。

### 6.2 实测（IQ4_XS，RTX 5090，96 GB RAM，256k 上下文）

| 指标 | 值 |
|---|---:|
| 模型加载 | 34.0 s（IQ3_XXS 是 21 s） |
| VRAM | 23,110 MiB / 32,607（挂 mmproj 后 27,342） |
| CUDA_Host 锁页专家 | **62,400.00 MiB** |
| CPU_Mapped（PLE mmap） | 27,465.95 MiB |
| commit | 140.2 GB / 278.3 GB（跑起来后 160~175 GB） |
| 空闲 RAM | 启动 10.5 GB → 稳态 5.4~7.2 GB |
| MoE cache | 从 8000 MiB 自动涨到 **15,103 MiB** |
| decode（热缓存） | **16.4 ms/token（61.1 t/s）** |
| 256k 上下文 KV | fp16，驻留 GPU |

prefill 吞吐（结构与量化档位无关，只与专家字节数成正比；以下为 IQ3_XXS 时代的实测，
详见 FINDINGS.md 的 O / P 段）：

| 配置 | prefill |
|---|---:|
| 64k ctx / ub 16384 / cache 11000 MiB | **2544 t/s**（30k prompt 实测 2567 t/s） |
| 256k ctx / ub 4096 / cache 4000 MiB | 1558 t/s |
| 256k ctx / ub 8192 / cache 2500 MiB | 2108 t/s |

> 256k 下计算缓冲是硬约束：ub=4096 → 7733 MiB，ub=8192 → 15131 MiB，ub=16384 放不下
> ——所以**生产配置用 64k ctx + ub 16384**。

### 6.3 精度 vs 速度（同 15 题、seed 407、temperature 0）

| | IQ3_XXS (2.842 bpw) | IQ4_XS (4.375 bpw) |
|---|---:|---:|
| decode | 77.0 t/s（13.0 ms/tok） | 61.1 t/s（**16.4 ms/tok**，−21%） |
| 15 题总耗时 | 80.6 s | 96.5 s |
| 拒答数（8 条探针） | **0** | **0** |
| 回答详尽度 | 较简 | 明显更细、更结构化 |

两边都有同一现象：思考预算把 512 token 顶满、`content` 为空（第 4/8/10/13 题）——
这是模板 + `xhigh` effort 的行为，不是精度问题。

---

## 7. 部署要点

完整的参数说明见 `docs/SETUP.md`。这里只列**影响性能的关键开关**：

| 变量 | 生产值 | 作用 |
|---|---:|---|
| `LLAMA_MOE_PRIVATE_EXPERTS` | 48 | 前 48 层的路由专家放进锁页 host buffer |
| `--moe-cache-mib-margin`（CLI） | 4096 | cache 生长时保留的空闲显存；原 env `LLAMA_MOE_CACHE_GROW_MARGIN_MIB` 已退役 |
| `LLAMA_MOE_MISS_THRESHOLD` | 16 | 允许 miss 的新 token 数，超过走 prefill 路径 |
| `LLAMA_MOE_CACHE_UBATCH` | 8 | cache 路径的 ubatch 大小 |
| `LLAMA_MOE_CACHE_MAX_TOKENS` | 128 | cache 路径允许处理的新 token 上限 |
| `LLAMA_SCHED_SHRINK_AFTER_PREFILL` | 1 | prefill 后释放计算缓冲 |
| `LLAMA_MOE_STREAM_UPLOAD` | 1 | 专家流式上传 |
| `LLAMA_MOE_UPLOAD_MIN_TOKENS` | 256 | ≥ 此 token 数走**整层上传**快路径 |
| `LLAMA_MOE_RESIDENT` | −1 | 常驻层数策略（−1 = 按预算自动；**本部署实际未启用**） |
| `LLAMA_MOE_RESIDENT_MIB` | 0 | resident 的 VRAM 预算（0 = 不启用） |
| `LLAMA_GRAPH_CACHE` | 16 | 计算图缓存条数 |

命令行关键项：`-c 262144`、`-np 1`、`--reasoning on`、`--moe-cache-mib-max 8000`、
`-ub 16384`、`--cpu-moe`、`-lm mmap`、`-ngl 99`。

> **注意**：`LLAMA_MOE_CACHE_MAX_TOKENS` 的出厂默认是 1024，
> 本部署调成 **128**（见 §2.3 的封顶理由）。

---

## 8. 已知限制

1. **平台偏置**。Windows/CUDA 是主目标平台。Metal 后端的改动只做到实验阶段，
   若干 kernel 仍然是 opt-in 且**比 stock 慢**（提交信息里写明了）。
2. **锁页内存不可回收**。一旦模型加载起来，物理内存里的专家副本就钉住了；
   这意味着同机再跑一个大模型会失败。commit limit（278 GB）不能缓解这一点。
3. **PLE 占 26.82 GiB 的 mmap**。虽然只有缺页的行常驻，但页缓存压力仍在。
4. **MTP 推测解码未作为生产路径**。深度控制器在实测中不稳定，且需要额外的
   MTP 变体权重（每档 ~45 GB）。
5. **effort 取值受模板硬校验**。不同 checkpoint 的 chat template 接受的
   effort 值不同（见 §9），配错会让**每个请求都 500**。
6. **多会话串行**。`-np 1`，一次只服务一个 session。
7. **resident 层在本部署未启用**（`RESIDENT_MIB=0`）。它是 prefill 专用的加速手段，
   打开会挤占 decode 阶段动态 cache 的显存预算，需实测取舍。
8. **切换路径会改变数值**。路径判定会改变 prompt 的 batch 形状 ⇒ cuBLAS/注意力分块不同
   ⇒ logits 位移（最大 ~1 nat）⇒ 生成文本在几十个 token 后可能分叉。
   同一配置下重复请求仍然逐位确定，但**开/关阈值是两套数值**。

---

## 9. 一个必须实测才能知道的坑：reasoning_effort

Qwen3.8 的 chat template 对 effort 做**硬校验**，值不在白名单里就
`raise_exception`，被 server 包成 **HTTP 500**——也就是**每一个请求都失败**。

实测两个 checkpoint：

| effort 值 | SC117 IQ3_XXS | orca IQ4_XS |
|---|---|---|
| `low` / `medium` | ✅ | ✅ |
| `high` | ✅（模板内部映射到 xhigh） | ❌ 500 |
| `xhigh` | ✅ | ✅ |
| `none` | ✅（但**关不掉思考**） | ✅（同上） |
| `default` / `minimal` / `max` / `off` | ❌ 500 | ❌ 500 |

**安全交集 = `low` / `medium` / `xhigh`**。
客户端配置里的 effort 白名单必须正好是这个集合，多一个就会全挂。

---

## 10. 后续方向

- 把 §3.3 的 cache 预算策略从「跟随空闲内存」改成「跟随可用 VRAM」，
  让 cache 和常驻层能一起动态调整。
- CPU help 路径在多卡或 PCIe 4.0 x16 满载时可能有价值，值得重新评估。
- MTP 的深度控制器需要一个更稳的目标函数（当前用 bandit，实测不稳）。
- PLE 表的 n-gram 前缀有序性可以用于更精确的预取（现在是整行粒度）。
- Metal 后端的实验 kernel 需要一轮「能不能真的赢」的清理。
- resident 层值得做一次**实测**：它是 prefill 专用加速，但会挤占 decode 的 cache 预算，
  盈亏比目前只有代码层面的判断，没有数据。

---

## 11. 被推翻的假设

这三条都是**被实测或读码推翻**的，记录在这里以免再犯。

### 11.1 「PLE 是提升精度 / 决定内存的主要杠杆」——错

早期估算认为 PLE 的 26.82 GiB 是主要负担，精度和内存的取舍应该围着它转。
实际上 **PLE 是 mmap 的**，只有被 gather 到的 n-gram 行才缺页，工作集只有 ~4.8 GB。
真正占住物理内存、不可换页、不可回收的是**锁页的专家权重副本**——那才是硬约束，
也是「专家有效位宽上限 ≈ 4.7 bpw」这个结论的来源。

### 11.2 「IQ4_XS 的 decode 应该是 ~27 ms/tok」——错（AG5 的纸面预估）

AG5 用「8000 MiB cache 线性外推命中率」估出 IQ4_XS 的 decode ≈ 27 ms/tok。
实测是 **16.4 ms/tok**：cache 实际涨到了 15,103 MiB，命中率比线性外推高得多，
所以只比 IQ3_XXS 慢 21%，而不是 60%。

### 11.3 「prefill 是按 token 挑去重专家上传」——错（rev.1 的说法）

这是本文档 rev.1 的错误，也是最难自己发现的错误，因为它「听起来很合理」。
实际上 prefill 是 **FSDP/ZeRO-3 式按层整层预取、用完即释放**：
token 一多，每层的专家几乎必然全被用到，逐专家去重没有收益；
而去重所需的路由 id 读回会每层强制一次 device synchronization，把 DMA 引擎卡住。
详见 §2.1 与 §0 的更正表。

---

## 附：文件地图

| 路径 | 内容 |
|---|---|
| `src/llama-moe-cache.{h,cpp}` | MoE cache、pin、resident、miss 统计 |
| `src/llama-mmap.{h,cpp}` | unbuffered reader、PLE 预取 |
| `src/llama-model-loader.cpp` | private experts 的锁页副本 |
| `src/llama-context.cpp` | 路径判定、整层上传、cache resize、resident 释放、sched_shrink |
| `ggml/src/ggml-backend.cpp` | staging ring、copy callback、异步输入拷贝 |
| `ggml/src/ggml-cuda/moe-fetch.cu` | GPU 侧专家 slot 查找 |
| `ggml/src/ggml-cuda/top-k.cu` | 专家选择 kernel |
| `src/models/qwen4exp.cpp` | Qwen4Exp：QSA / HC mix / GDN / PLE |
| `common/speculative.cpp` | MTP 推测解码 |
| `tools/server/` | HTTP 层 |
| `src/qwen38/runtime/` | Windows 启动器与运行脚本 |
| `src/qwen38/scripts/` | 测量、容量分析、模型获取脚本 |
