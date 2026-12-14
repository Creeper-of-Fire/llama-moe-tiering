# Qwen4-35B-A3B 上的验证记录

> 本文件是**模型专属**内容，记录这套运行时在 Qwen4-35B-A3B（激活 3B 的稀疏 MoE）上的
> 验证环境、启动参数、实测数据与踩过的坑。运行时本身与具体模型无关，
> 机制说明见根目录 `README.md`，设计推导见 `docs/DESIGN.md`。

## 验证环境

| 项 | 配置 |
|---|---|
| 模型 | Qwen4-35B-A3B，UD-IQ4_XS 档（29.84 GiB） |
| GPU | RTX 4080 SUPER（16 GB，sm_89 / Ada） |
| 主机内存 | 31 GB（2×16 GB DDR5 5200） |
| 系统 | Windows 11 原生（10.0.22631） |
| 工具链 | CUDA 13.5.79（nvcc）+ MSVC 19.44.35215 + CMake 4.4 + Ninja |
| 驱动 | NVIDIA 616.56 |
| PCIe | Gen 4 **x16**（见下方「PCIe 链路宽度」） |

## 硬件要求

| 项 | 要求 | 说明 |
|---|---|---|
| GPU | 单张 16 GB 显存的 NVIDIA 卡 | 实测 RTX 4080 SUPER（sm_89）；编译时 `CMAKE_CUDA_ARCHITECTURES=89` |
| **主机内存** | **≥ 31 GB** | 锁页专家副本要常驻物理内存，不可换页。**16 GB 卡上能锁多少由内存决定，不由显存决定** |
| 磁盘 | 模型 29.84 GiB | 放在 NVMe 上 |
| 工具链 | 同根目录 README | |

**这个模型上的容量算式**（与 Qwen3.8-Flash-Next 的 68% 专家占比不同）：

| 组成 | 大小 | 去向 |
|---|---|---|
| 专家张量（41 层，418.73 MiB/层） | 16.766 GiB | 36 层锁页在主机（14.62 GiB）+ 5 层在显存 |
| `per_layer_token_embd.weight`（PLE，IQ4_NL） | 10.73 GiB | 查表访问，不每 token 全读 |
| 其余非专家权重（attention / output / token_embd） | 2.33 GiB | 显存 |

PLE 占非专家权重的 82%，但它是**按 token 查表**的（实测工作集 1.15 KB/token），
所以 decode 的每 token 读取量远小于「非专家权重全读」的直觉估算。

## 模型来源（不在包内）

| 文件 | 大小 | 说明 |
|---|---|---|
| `Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf` | 19.11 GiB | 主模型 |
| `Qwen4-35B-A3B-PLE-IQ4_NL.gguf` | 10.73 GiB | PLE 分片，用 `--ple` 挂载 |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` | 585.7 MiB | 视觉 projector，用 `--mmproj` 挂载（可选） |

**两种打包方式都实测过**（底层同一份权重）：

| 方式 | 用法 | 适用 |
|---|---|---|
| 分片 + `--ple` | `-m <主模型> --ple <PLE> -ot per_layer_token_embd=CPU` | 上游 llama.cpp |
| 合并单文件 | `-m <fork-native.gguf>`（19.11 + 10.73 = 29.84 GiB） | 本运行时 |

## 启动

完整启动器见 qwen4-35b-a3b/runtime/start-fork.bat：路径已参数化
（QWEN4_CUDA_DIR 默认取 %CUDA_PATH%，QWEN4_BIN 默认取本仓库的构建产物），
各开关的注释与实测依据都在脚本里。

```bat
REM 模型不在包内，必须显式指定；其余路径与开关见脚本注释
set "QWEN4_MODEL=X:\path\to\Qwen4-35B-A3B-UD-IQ4_XS-fork-native.gguf"
qwen4-35b-a3b\runtime\start-fork.bat
```

### 每个参数为什么是这个值

| 参数 | 值 | 理由（实测） |
|---|---|---|
| `LLAMA_MOE_PRIVATE_EXPERTS` | **36** | 锁页 36 层专家 = 14.62 GiB。**N=37 需要 15.03 GiB 必然失败**（撞 14.60 GiB 上限）。不设这个变量则专家不锁页，prefill 掉到 5–16 GB/s 传输 |
| `-ncmoe` | 36 | 与上面配套：36 层专家在主机，4 层在显存免 PCIe。`-ncmoe 0`（全放显存）会让 MoE cache banks 永远为 0，大 ubatch 直接崩 |
| `-ub` / `-b` | **8192** / 16384 | 16384 是天花板（`mmid.cu:145` 在 ubatch ≥32768 时触发共享内存断言），但不是最快的。热态四档扫描：ub 8192 在 16k 档比 16384 快 10.4%、64k 快 2.3%、4k 快 2.4%、128k 持平，还省 2929 MiB 显存。**这是推荐值不是最优值**，见「坑点 2」 |
| `--moe-cache-mib-max` | 8192 | banks **硬上限**。实测 3.5 → 4.1 GiB 对 decode 提速为 **0**，说明当前命中率下已饱和 |
| `--ctx-checkpoints` | 0 | 不加会为每个 prompt 建 32×63 MiB 的 KV 拷贝（约 2 GB）。16k prompt 实测 2733.1 → 3188.4 t/s（**+16.7%**） |
| `-ctk/-ctv` | q8_0 | 量化 KV，−1.3% 速度换 −42% 上下文占用 |
| `--spec-type` | **draft-mtp** | 必须配 `--spec-draft-sampling probabilistic --spec-draft-p-min 0 --spec-draft-n-max 1`。12 条真实改写请求 decode 均值：默认的 greedy + n_max 3 是 93.96，spec=none 是 109.43，配齐这三个参数是 **118.48**。draft head 每草一个 token 就要一次 forward，而这里每次 forward 都要跨 PCIe 搬专家，所以草 1 个 token + 概率采样才能让接受的 token 挣回这次 forward 的成本 |
| `--parallel` | 1 | 单 slot。多 slot 会把 KV cache 切成多份，挤掉专家 |

#### 关于 `-ncmoe` 的设置方式

根据我们的第五条约束“在内存不够，无法锁页放下所有专家的时候，常驻一部分专家在显存，不参与moe cache，也不在内存里再放一份”。
结论：
- 对于 `Qwen4-35B-A3B-UD-IQ4_XS`，如果条件允许，内存48G及以上显然无脑全开moe cache锁页，内存32G以下，尽力开moe cache，锁页内存不够用的就常驻在显存里。
- 对于 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` 这种体积更小的模型，把它全部放入内存，对于32GB来说是可行的。
- 其他情况以类似的方式进行调整即可，即优先把专家放入内存。

### 多模态（图片 / 视频，可选）

`start-fork.bat` 支持读图，用环境变量开启（projector 不在包内）：

```bat
set "QWEN4_MMPROJ=X:\path\to\mmproj-Qwen4-35B-A3B-Q8_0.gguf"
qwen4-35b-a3b\runtime\start-fork.bat
```

设了 `QWEN4_MMPROJ` 且文件存在才挂 `--mmproj`，否则打 WARN 照常启动纯文本（行为与未改之前一致）。
默认把 projector 留在主机内存（`--no-mmproj-offload`）；设 `QWEN4_MMPROJ_GPU=1` 才 offload 到 GPU。

projector 取自 `ggml-org/Qwen4-35B-A3B-GGUF` 的 `mmproj-Qwen4-35B-A3B-Q8_0.gguf`。
它的视觉塔是未修改的 Qwen3-VL ViT（`clip.projector_type = qwen3vl_merger`，
27 层 / 1152 维 / 768 px / 334 张量），本仓库的 clip 已支持该类型，无需改动。

| 参数 | 作用 |
|---|---|
| `--mmproj <file>` | 挂载 projector |
| `--no-mmproj-offload` | mmproj 留在 CPU，省约 0.9 GB 显存 |
| `--image-min-tokens` / `--image-max-tokens` | 每张图的 token 数上下限 |
| `--video-fps` / `--video-ffmpeg-dir` | 视频抽帧率（默认 4.0）与 ffmpeg 位置 |

三次实测（原配置 128k + ub 16384 + cache 8192 直接加 `--mmproj`，单张 121 KB jpeg；第三列额外加 `--no-mmproj-offload`）：

| 项 | 短提问 + 图 | 4k 语料 + 图 | 4k 语料 + 图（mmproj 塞内存） |
|---|---|---|---|
| prompt tokens | 330（图像约 300） | 4435（文本约 4096 + 图像约 300） | 4435（同左） |
| prefill | 1873.17 ms = **176.2 t/s** | 3153.00 ms = **1406.6 t/s** | 6422.51 ms = **690.5 t/s** |
| decode | 669.81 ms / 48 tok = **70.2 t/s** | 851.03 ms / 64 tok = **74.0 t/s** | 859.80 ms / 64 tok = **73.3 t/s** |
| 显存 | 15582 / 16376（剩 794 MiB） | 15737 / 16376（剩 639 MiB） | 15337 / 16376（剩 1039 MiB） |
| 空闲内存 | 0.96 GB | 0.91 GB | 1.06 GB |

三次都准确读出了图片（1969-07-21《纽约时报》登月头版），输出逐字一致。

可能和单shot的体量太低也有关系：token 数从 330 涨到 4435（13 倍），prefill 从 176.2 提到 1406.6 t/s（8 倍），
decode 基本没变（70.2 → 74.0）。330 个 token 喂不饱 `-ub 16384`，4435 个就接近纯文本 128k 的 3772 t/s，
剩余差距是 mtmd 图像编码开销。效果不算很好，我们的项目在这方面也没做啥优化。

推荐mmproj 塞内存（`--no-mmproj-offload`）：prefill 1406.6 → 690.5 t/s，差的 3.3 s 全是 clip 在 CPU 上编码图像；
decode 74.0 → 73.3 t/s 完全不受影响（decode 阶段不碰视觉编码器），显存省 400 MiB、内存多 0.15 GB。
反正读图是一次性的——图像只在 prefill 编码一次，decode 不再付这个代价，所以 `start-fork.bat` 默认就这么配。

> 可以自己测试一下放在哪里性能最好，如果显存比较多的话，放在显存也无非就是降点缓存率，但我们本身缓存命中率就挺高。
> 放在内存好像也没啥问题。这是一个很简单的开关，就自己优化吧。

**这里没做太充分的测试**：只跑了三组、单张图、单一量化档，多图 / 视频 / 更长上下文都没验证。

### 不要用的配置

| 配置 | 后果 |
|---|---|
| `--no-kv-offload` / `-nkvo 1` | 触发 `llama-moe-cache.cpp:2229` 断言 |
| `-b 1` | `get_sub_batch: failed to add token 0 at index 1` |
| ubatch ≥ 32768 | `mmid.cu:145` 共享内存断言 |
| `--load-mode dio` | 旧结论「direct I/O 无收益」已被推翻：PLE 直读（`LLAMA_PLE_DIRECT_IO=1`）实测省 5.2 GiB 驻留，代价 decode −2.3%、TTFT 持平，见下节 |

### PLE 直读（`LLAMA_PLE_DIRECT_IO=1`，推荐）

PLE 表 10.73 GiB。走 mmap 时 Windows 会把约 **5.2 GiB** 的页留在进程工作集里
（`Cache Bytes` 计数器显示只有 ~39 MiB，那是错的——它不统计 mapped file pages，工作集才对）。
31 GB 的机器上，这 5.2 GiB 可以拿去做任何别的事。

直读（并发 unbuffered read，完全不建 mmap）把它降到 0：

| | decode 均值 | decode 中位 | prefill | TTFT | PLE 驻留 |
|---|---|---|---|---|---|
| mmap | 118.32 | 118.16 | 1616.7 | 830.2 ms | 5.2 GiB |
| **直读** | 115.60 | 116.54 | 1625.2 | 827.3 ms | **0** |

12 条真实改写请求，seed 20261213，逐条配对：decode −2.72 t/s（CI −4.05..−1.39，11 对里 1 对更快），
TTFT −2.87 ms（CI −23.98..18.24，不显著）。

**两个必要条件**，都是实测踩出来的：

1. **整个文件不能有 mmap section**。进程里只要存在 section，所有 OVERLAPPED 并发读都被串行化，
   连读另一个不相干的文件也一样（47.8 → 92.4 μs/read）。所以全开档下 PLE 既不映射也不加载。
2. **submit 走常驻线程池**。每批新建 4 个线程反而更慢（27k 行 prefill：827 ms vs 常驻池 87 ms）。

可调项：`LLAMA_PLE_DIRECT_QD`（默认 512）、`LLAMA_PLE_DIRECT_THREADS`（默认 4）、
`LLAMA_PLE_DIRECT_STAGE_MIB`（默认 128）、`LLAMA_PLE_DIRECT_UBATCH`（默认 0 = 不拆 ubatch；
实测拆成 512 会让 TTFT 从 1147 ms 恶化到 3100–4000 ms，因为 MTP 的 catch-up 按 ubatch 触发）。
`LLAMA_PLE_DIRECT_LOG=1` 打印每次 gather 的微时序（submit/collect 拆分、unique 行数、提前提交覆盖）。

> mmap 这条路之后大概率会砍掉，换成我们自己的缓存机制——能控制驻留量，而不是交给 OS 决定。
> 在那之前 `R4F_PLE_DIRECT=0` 仍可回退到 mmap。

## 实测 bench

**方法**：四档上下文（4096 / 16384 / 65535 / 129407 token），每档 `n_predict=512`，
`temperature=0`，`cache_prompt=false`，含一次 4k warmup。语料为同一份长文本按 token 数切分。

### 本运行时（热态，第二遍）

| 档 | n | prefill ms | **prefill t/s** | gen n | **gen t/s** |
|---|---|---|---|---|---|
| 4k | 4096 | 1085 | **3775.1** | 512 | **91.0** |
| 16k | 16384 | 3936 | **4163.1** | 512 | **88.5** |
| 64k | 65535 | 16445 | **3985.1** | 512 | **85.9** |
| 128k | 129407 | 34304 | **3772.3** | 512 | **80.9** |

**冷启动第一遍会低 12–26%**（4k 3719 / 16k 3313 / 64k 3398 / 128k 3535），
因为 MoE cache banks 还没建立，prefill 走 fast-upload 整层上传路径。
**不要用第一遍的数字当基线。**

### 与上游 llama.cpp b13151 对比

上游跑同一模型、同一组参数（仅去掉 `LLAMA_MOE_PRIVATE_EXPERTS`，因为上游没有这个开关）。
上游必须降到 `-ub 4096`，原因见下方「compute buffer」一节。

| 档 | 上游 prefill | 本运行时 | 倍数 | 上游 gen | 本运行时 | 倍数 |
|---|---|---|---|---|---|---|
| 4k | 478.8 | **3775.1** | **7.9×** | **97.1** | 91.0 | 0.94× |
| 16k | 243.1 | **4163.1** | **17.1×** | 34.5 | **88.5** | **2.57×** |
| 64k | 150.0 | **3985.1** | **26.6×** | 37.9 | **85.9** | **2.27×** |
| 128k | 179.2 | **3772.3** | **21.1×** | 73.2 | **80.9** | **1.11×** |

prefill 绝对耗时：4k 8.6 s vs 1.1 s，16k 67 s vs 3.9 s，64k 437 s vs 16 s，128k 722 s vs 34 s。

**赢在三处**：(1) `cudaMallocHost` 锁页专家，实测 26.71 GB/s vs mmap 的 5–16 GB/s；
(2) prefill 前卸空 banks，让 `-ub 16384` 装得下；(3) decode 随 ctx 平滑递减，上游剧烈波动
（97.1 → 34.5 → 37.9 → 73.2）。

**输在一处**：4k decode 97.1 vs 91.0（快 6.7%）。上游 PR #33963 把 lookup 和 fill 搬到
device 侧、消除每层 split 和主机往返，在 KV cache 小的时候有收益。

## 踩过的坑

### 1. 锁页上限 = 物理内存的 47%

31 GB 内存最多锁 **14.60 GiB**。三条独立 CUDA 路径撞同一面墙：
`cudaMallocHost` 单次分配（14.70 GiB FAIL）、256 MiB 分块累加 58 次（停在 14.50 GiB）、
`cuMemCreate` VMM（15.00 GiB FAIL）。`cudaHostRegister` 也一样（14 GiB OK / 16 GiB FAIL）。

已排除 8 项：单次分配上限、显存挤占、可用物理内存、工作集配额（`SetProcessWorkingSetSizeEx`
提到 29.41 GiB）、commit limit、API 路径、多适配器分摊（禁用两个虚拟显示器后纹丝不动）、
`cudaHostRegister`。根因在 WDDM↔CUDA interop（NVIDIA 论坛确认 50% 规则）。

第三方数据点一致：stratat PR #6096（32 GB → ~15 GB）、project-maya issue #147（192 GB → 84–91 GB）。

> **未解**：DESIGN/FINDINGS 记录的是在 96 GB 机器上锁过 60.94 GiB（63.5%），
> 我们不知道为什么，也许是它没有锁页（`cudaMallocHost`那里也有一个巨坑的fallback），而我们的收益说不定主要来自于prefill加速。

### 2. `-ub 16384` 要 9.3–9.8 GiB compute buffer，且与模型档位无关

上游在这个模型上 `-ub 16384` 直接 `cudaMalloc failed: out of memory`。
换更小的 IQ3_XXS 档也一样：

| 模型 | 主模型权重 | `-ub 16384` 的 compute buffer | 结果 |
|---|---|---|---|
| UD-IQ4_XS | 19.11 GiB | 9819.13 MiB | OOM |
| GSQ-RCO-IQ3_XXS | 14.47 GiB | 9307.13 MiB | OOM |

权重少 4.64 GiB，compute buffer 只少 512 MiB（5.2%）——它由 `ubatch × hidden size` 决定，
跟量化档位几乎无关。本运行时能开 16384 是因为 prefill 前会 `moe_cache_resize(0, want_res)`
把 banks 卸空让路。

但是用默认配置（banks 8192、`--spec-type none`）做的热态四档扫描：

| ub | idle VRAM | 4k | 16k | 64k | 128k |
|---|---:|---:|---:|---:|---:|
| 16384 | 13210 MiB | 3607.1 | 3833.8 | 3997.9 | 3835.8 |
| **8192** | 10281 | 3695.0 | **4232.8** | **4089.7** | 3833.6 |
| 4096 | 9149 | **3797.4** | 3802.6 | 3663.5 | 3475.4 |
| 2048 | 8501 | 2866.4 | 2889.4 | — | — |
| 1024 | 8212 | 1608.1 | 1616.0 | — | — |

（prefill t/s，热态第二遍；decode 全部落在 80–92 t/s，不受 ubatch 影响）

8192 相对 16384：16k 快 10.4%、64k 快 2.3%、4k 快 2.4%、128k 持平，还省 2929 MiB 显存。
所以默认配置设置为 `-ub 8192`。

这是推荐值，不是最优值。4096 在 4k 档反而更快（+2.8%）；换模型 / 换卡 / 换量化档，
这个结论可能不成立——建议自己扫一遍 ubatch 再定，别直接照抄。

### 3. PCIe 链路曾经跑在 x8

某段时间 `nvidia-smi` 报 Gen 4 **x8**，持续 DMA 只有 13.25 GB/s。恢复 x16 后 26.71 GB/s
（翻倍），Replay 计数 0。带宽曲线从 4 MiB 到 2 GiB 全钉在同一数值，与传输大小无关；
D2D 290.55 GB/s 正常，说明瓶颈 100% 在 PCIe。

成因未定：BIOS `PCIEX16 Bifurcation = Auto`、CPU 24 条通道（x16+x4+x4）够用、
无 USB4/扩展卡抢通道、显卡支持 x16、Replay 0。可能是物理层信号完整性，
或一次性的降级状态被重训练纠正。

### 4. fast-upload 日志有 300 条上限，会误导人

`src/llama-context.cpp:3171` 的 `if (upload_dbg || fast_calls <= 300)` 只打印前 300 次。
天哪，怎么会有这么坑的代码？改天改吧。

### 5. PLE 是查表，不是每 token 全读

我曾把 13.06 GiB 非专家权重全算作每 token 必读，得出「decode 瓶颈是显存带宽」的结论。
实际 `per_layer_token_embd.weight`（10.73 GiB）按 token 查表，真实每 token 读取量：

| 成分 | 16k ctx | 128k ctx |
|---|---|---|
| attention + output 权重 | ~2.0 GiB | ~2.0 GiB |
| MoE 激活专家（288 × 1.625 MiB） | 0.47 GiB | 0.47 GiB |
| PLE 查表 | ~47 KB | ~47 KB |
| KV cache | ~0.38 GiB | ~3.02 GiB |
| **合计** | **~2.85 GiB** | **~5.49 GiB** |

对应显存带宽利用率仅 **24%–46%**，PCIe 约 38%，**两者都不是瓶颈，瓶颈在计算本身**。
MoE 激活专家占每 token 读取量的 16%，所以 MoE cache 的理论收益上限是 16%，
且实测 banks 3.5→4.1 GiB 提速为 0，说明在当前命中率下已经饱和。

### 6. 编译必须加 `-DLLAMA_USE_PREBUILT_UI=OFF`

不加会从 HF 拉 b71 版 UI 资源（`_app/immutable/` 新结构），与本仓库 `scripts/ui-assets.cmake`
校验脚本要的 `bundle[hash].js` / `workbox[hash].js` 对不上，报 `UI: missing required asset(s)`。
只用 HTTP API 不需要 Web UI。