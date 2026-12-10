# 关键设计约束

> 根目录 `README.md` 的「关键设计约束」一节列出了。本文解释它们从何而来、
> 为什么有他们、本运行时如何实现，以及与上游 llama.cpp 的差异。
> 以下内容由AI介绍，不保证其准确性，也不保证这些代码改动真的被正确应用了，也不保证其在真实的代码运行路径中被使用了。
> 实际情况请参照代码和你传入的参数，并且你也可以根据约束进行调整。
> 注意，Infra最重要的是How而不是Why，但是某些大语言模型非要知道为什么，所以你可以认为我们在这里编造了一些似是而非的理由，
> 本质上就是这样，以及也许这可以便于他们理解到底为什么要这么调整，给出一些上下文。

## 出发点：一张装不下全部专家权重的显卡

以 Qwen4-35B-A3B（UD-IQ4_XS，29.84 GiB）为例：

| 组成 | 大小 | 去向 |
|---|---|---|
| 专家张量（41 层，418.73 MiB/层） | 16.766 GiB | 36 层锁页在主机（14.62 GiB）+ 5 层在显存 |
| `per_layer_token_embd.weight`（PLE，IQ4_NL） | 10.73 GiB | 查表访问，不每 token 全读 |
| 其余非专家权重 | 2.33 GiB | 显存 |

16 GB 显存装不下 16.766 GiB 专家，所以必须一边算一边搬。
**搬的方式决定整个设计**——而 prefill 与 decode 的访问模式完全不同，
所以需要两条互斥的路径，由此引出下面四条约束。

---

## 约束 1：prefill 采用类 FSDP ZeRO-3 的权重卸载，slot 轮转调度

### 为什么

prefill 是大批量（ubatch 可到 16384 token）。token 一多，每层的专家几乎必然全被用到——
此时「按需挑选专家」没有意义，挑选本身的开销已经和整层传输相当。

### 目前怎么做的

整层专家一次 DMA 上传、用完即释放：不做挑选，整层传上去，算完就扔。
3 槽 staging ring 让「上传第 L+1 层」与「计算第 L 层」重叠。

### 代码位置

| 位置 | 内容 |
|---|---|
| `src/llama-context.cpp:534` | prefill 走 staging ring（FSDP/ZeRO-3 式），不读 cache banks |
| `src/llama-context.cpp:546` | 3-slot staging ring |
| `src/llama-context.cpp:3084` | `sched_copy_experts` 入口 |
| `src/llama-context.cpp:3146` | `LLAMA_MOE_UPLOAD_MIN_TOKENS`（默认 256，≥256 token 走整层上传） |
| `src/llama-moe-cache.cpp:2619` | prefill 流式走 staging ring，从不读 banks |

---

## 约束 2：decode 采用 MoE cache 方案

### 为什么

decode 是小 batch（1 token 或几个 token）。每层只激活少数专家，
此时整层上传是浪费——只有用到的才值得搬，而热专家会反复出现。

### 目前怎么做的

- 热专家缓存在显存（MoE cache banks）
- 冷专家以锁页形式常驻主机内存（`cudaMallocHost`，实测 26.71 GB/s，对比 mmap 的 5–16 GB/s）
- 需要时临时读取，**读取与热专家的计算 overlap**（stream 异步下发，不串行等待）

### 代码位置

| 位置 | 内容 |
|---|---|
| `src/llama-moe-cache.cpp:2172` | `copy_experts`：命中专家走 D2D，miss 才上传 |
| `src/llama-moe-cache.cpp:2465` | `pin_host_experts_for_model`（`locked` 走 `cudaMallocHost`） |
| `src/llama-model-loader.cpp:37` | `LLAMA_MOE_PRIVATE_EXPERTS`：不设则专家保持 mmap，不真正锁页 |

---

## 约束 3：只关注单并发，prefill 与 decode 互不拖累

### 为什么

单并发没有别的请求来掩盖资源竞争，两条路径的显存需求必须各自独立：
prefill 的 staging slot 不该挤掉 decode 的 banks，
decode 的 KV cache 和 banks 也不该让 prefill 装不下大 ubatch。
显存的优先级是 dense > KV cache > compute buffer > MoE cache >> 常驻专家，
依据是每 token访问率和边际收益（ub 512→16384 让 prefill 翻倍，而 banks 3.5→4.1 GiB 提速为 0）。
prefill 前把 banks 卸空给 compute buffer 让路，decode 前再按空闲显存长回来。

### 目前怎么做的

- prefill 用 staging ring（独立显存区域），decode 用 MoE cache banks（另一块）
- prefill 前 `moe_cache_resize(0, want_res)` 把 LRU banks 缩到 0，
  给 compute buffer 让路——这是主动让路，不是互相拖累，否则显存可能会爆炸
- decode 开始前 banks 按空闲显存重新长回来

### 注意事项

LLAMA_MOE_RESIDENT 是实验开关，但是在 16 GB 卡上，挤掉 compute buffer 降 ubatch 的代价，远大于省 PCIe 的收益。
如果显存更大的话，也许可以考虑打开，这部分可以进行权衡和讨论。

### 代码位置

| 位置 | 内容 |
|---|---|
| `src/llama-context.cpp:948` | `moe_cache_resize(size, resident)` |
| `src/llama-context.cpp:2142` | prefill 前 `moe_cache_resize(0, want_res)` |
| `src/llama-context.cpp:1018` | `moe_cache_fit_to_free`（decode 前 banks 长回来） |

---

## 约束 4：ngram 全部放进 SSD

### 为什么

PLE（`per_layer_token_embd.weight`，10.73 GiB）是按 token 查表的，
实测工作集仅 1.15 KB/token。全放显存不划算，放主机内存又会挤掉锁页专家的预算。

### 目前怎么做的

PLE 留在 SSD 上，按 token 查表时触发页面预取。

### 代码位置

| 位置 | 内容 |
|---|---|
| `src/llama-impl.cpp:23` | `llama_prefetch_rows`：按行预取 |
| `src/llama-mmap.cpp:987` | `llama_prefetch_touch_page`：并发触发页面加载 |
| `src/llama-arch.cpp:319` | `LLM_KV_PLE_NGRAM_SIZE` / `PLE_HEADS_PER_NGRAM` |

---

## 约束 5：在内存不够，无法锁页放下所有专家的时候，常驻一部分专家在显存

moe cache的目的是尽量少降速的情况下省显存。
条件允许时专家应该全部在内存里，显存只留 MoE cache。
因为常驻专家不参与 cache 的 LRU，所以 decode 时它占的显存不能被 cache 用，等于把显存花在访问率最低的字节上。
「不在内存里再放一份」是减少冗余存储原则的直接推论：跨层冗余是 cache 的必要代价，同层冗余是浪费。

> 准确的说，Window下如果不把页锁死的话，就跑不满 pcie ——这只是一个约束下的条件，
> 如果你的显存和内存同构，或者你的显存够大，那就是另一个故事了。

## 与上游 llama.cpp 的差异

举一个例子：
上游 PR **#33963**（`moe-cache : look up and fill the cache within the graph`，
作者 am17an，2026-12-09 合并）把 lookup 和 fill 搬进了图内的 device 侧：

| | 上游 | 本运行时 |
|---|---|---|
| slot 分配 | device kernel `ggml_internal_cache_assign` | host 数组 `g.lru.slot_map[il]` |
| LRU 更新 | device kernel `ggml_internal_cache_book`，in place | host 侧 |
| 填充 | device kernel `ggml_internal_cache_fill` | `copy_experts`（D2D / H2D） |
| 状态存储 | device tensors（`map` / `lru` / `crf` / `last_use` / `clock` / `decay`） | host 数组 + device banks |
| 缩容 / 释放 | **无** | `moe_cache_resize(0, want_res)` |

上游的 cache 状态全在 device tensors 上，且**没有任何 resize / release / evict 机制**——
cache 常驻不卸。带来两个后果：

- KV cache 小的时候（4k 档）上游 decode 更快（97.1 vs 91.0 t/s），
  因为消除了每层 split 和主机往返
- 但上游 `-ub 16384` 需要 9.3–9.8 GiB compute buffer，在 16 GB 卡上直接 OOM，
  只能降到 `-ub 4096`；本运行时靠 prefill 前卸空 banks 让 `-ub 16384` 装得下

## 实测依据

四档上下文（4096 / 16384 / 65535 / 129407 token），每档 `n_predict=512`，热态第二遍：

| 档 | 上游 prefill | 本运行时 | 倍数 | 上游 gen | 本运行时 | 倍数 |
|---|---|---|---|---|---|---|
| 4k | 478.8 | **3775.1** | **7.9×** | **97.1** | 91.0 | 0.94× |
| 16k | 243.1 | **4163.1** | **17.1×** | 34.5 | **88.5** | **2.57×** |
| 64k | 150.0 | **3985.1** | **26.6×** | 37.9 | **85.9** | **2.27×** |
| 128k | 179.2 | **3772.3** | **21.1×** | 73.2 | **80.9** | **1.11×** |

完整条件、参数逐项依据与踩过的坑见 `docs/README-qwen4-35b-a3b.md`。
