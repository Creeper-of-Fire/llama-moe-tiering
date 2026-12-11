# 实验分支：MTP 优化 + dense 轮转

> 这个分支上的改动**不在 main 上，也不建议合并**。这里只记录做过什么、实测结果如何、以及为什么最后没进 main。

## 为什么是实验分支

这些改动机制上都成立，但收益是**有边界的**，边界之外的负载会变慢。放进 main 会让人误以为"打开就赚"。

## 改动清单

### 1. MTP 推测解码配套（`common/speculative.cpp`，+122）

| 开关 | 作用 | 不开会怎样 |
|---|---|---|
| `LLAMA_MTP_LAZY_CATCHUP=1` | prefill 期间的 catch-up 攒到 `draft()` 一次做 | catch-up 的 compute buffer（16k 档 3.9 GiB）和主模型 prefill 的（9.3-9.8 GiB）同时存在，16 GB 卡被压到极限 |
| `LLAMA_SPEC_DRAFT_UBATCH=2048` | draft context 自己的 n_ubatch | 继承主模型 n_ubatch=16384，reserve pp buffer 要 16 GiB 直接 OOM |
| （无开关）verify_h 收窄 | 只保留 `n_max+1` 行 | prefill 阶段整块拷 n_rows 行，256 MB resize+memcpy，~500 ms/请求 |

这三个不是"让 MTP 更快"，是"让 MTP 能跑"。**默认全关。**

### 2. dense 权重参与类 FSDP 轮转（`src/llama-context.cpp`，+53）

`LLAMA_DENSE_STAGE=1` 把 dense 权重（attention / norm / HC / router / output / token_embd）放上专家的 staging ring。

机制验证过：886 个 dense 拷贝 / 1603 MiB 自动进 3 槽 ring，slot 没有暴涨（144 MiB × 3 不变）；poison 实验（把上传后的 dst 覆盖成 0）让 top-1 从 `让他`（−1.809293）变成 `Occup`（−4.619761），证明数据真在计算路径上。

### 3. layer input HC mean（`src/models/qwen4exp.cpp`，+19）

仅当 `embeddings_layer_inp[il]` 打开时对 hc 维取平均，给 DFlash 从指定层取 n_embd 维 input 用（否则 `row_floats = n_embd * hc` 会撞上 `GGML_ASSERT(row_floats == n_embd)`）。不影响正常推理。

## 实测（16k prompt，ub 8192，RTX 4080 SUPER 16 GB + 31 GB DDR5）

### MTP 总账：IQ3_XXS

| | base | MTP | 差 |
|---|---:|---:|---:|
| prefill 16k | 3753.9 ms | 4192.0 ms | **+439 ms** |
| decode 512 | 5602 ms | 5226 ms | **−376 ms** |
| **合计** | **9356 ms** | **9418 ms** | **净亏 62 ms** |

acceptance 62.33%（454 draft / 283 accepted）。

**decode 每 token 省 0.73 ms，prefill 亏 439 ms → 要生成 601 token 才回本。**

### 锁页额度是 MTP 收益的分水岭

| 模型 | 专家锁页 | output buffer | MTP decode 收益 |
|---|---:|---|---:|
| IQ4_XS | 14.62 GiB（吃满 14.60 额度） | 256.95 MiB 拿不到 pinned | +2.4% |
| IQ3_XXS | 10.02 GiB（留 4.58 GiB） | 拿得到 pinned | **+7.2%** |

IQ4_XS 上 output buffer 的 `cudaMallocHost` 报 out of memory，`ggml_backend_cuda_host_buffer_type_alloc_buffer` 静默回退到 pageable CPU buffer（只打 DEBUG 日志），`cudaMemcpyAsync` 对 pageable 内存退化成同步：verify 每次阻塞 2.651 ms，512 token 累计 4737 ms。

### dense 轮转

只覆盖 `blk.*` 时 −1536 MiB 换 prefill −24~31%（mmap 未锁页，5–16 GB/s）；锁页版本因预算耗尽会净亏 2.12 GiB。锁页有余量（64 GB+）时才是纯赚。

## 适用边界

- **MTP 赚**：一次生成 ≥600 token（轻小说续写、代码生成、长文翻译）
- **MTP 亏**：短问答、工具调用、单轮对话；prompt 越长越难回本（64k 要 2400+ token）
- **dense 轮转赚**：锁页内存有 64 GB+ 余量
- **dense 轮转亏**：本机（31 GB，锁页上限 14.60 GiB）

## 为什么没进 main

bs=1 场景下 MTP 的整体账是亏的，dense 轮转在本机不划算。放进 main 会让后来的人以为"打开就赚"，而实际大多数负载会变慢。

修复类的改动已经单独进了 main（`db8ae8f` 修 `graph_mtp` 在上游打包布局下拿到空权重导致段错误），那个和"要不要用 MTP"无关。
