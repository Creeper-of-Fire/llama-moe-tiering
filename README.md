# llama.cpp MoE 分层运行时

**一句话**：让一张消费级显卡跑起装不下的稀疏 MoE 模型——一套 llama.cpp 魔改运行时，
权重按访问模式分三层存放（热专家在显存、冷专家锁页在主机内存、ngram 在 SSD），
prefill 和 decode 走两条互斥的搬运路径。

机制本身与具体模型无关。**各模型上的验证环境、启动参数与实测数据见「模型专属文档」**。

---

## 坑点

本项目的主要代码、实现来自于Flash级别的低级AI，其能力有限。
本项目是实验性质代码，目前比较屎山，所以有大量实验性开关，效果和用法请参照其注释。
但是，由于具体情况、测试环境、大模型幻觉，这些注释也不一定是真的，包括本项目中的文档。
很多开关甚至需要参数和环境变量互相配合才能够正确地使用，还请注意。
大部分所谓的开关和优化，只是“尝试进行优化”，很多情况下只会拖累运行结果。
部分开关在打开后会直接回退到原版行为，另外，很多在本项目中做的正确优化却是默认关闭的，如果不手动打开也会回退到原版行为。
而且很多的试验性开关也应该在测试了之后再尝试打开，不要自以为是的认为什么东西可以进行优化。

> 我们的项目中有大量不会被调用的废弃分支，所以调研的时候还请注意。

因此，对于本期项目文档给出的推荐配置，可以做调整，但是不要去做太多调整。

## 关键设计约束（必须严格遵守）

以下四条是本运行时的核心设计约束，任何改动都不得破坏它们，必须牢牢地记入你的上下文：

> 如果你认为本项目没有做到其中的某一点，这要么说明某些改动不小心把它破坏了，要么说明某些参数把它破坏了，要么说明你对这四条核心设计约束的理解有问题。

1. prefill采用类fsdp zero3的权重卸载，slot轮转调度方案。

2. decode采用moe cache方案，在显存上缓存一部分热专家，冷专家锁页放进内存，需要时临时读取。读取要和热专家的计算overlap

3. 我们只关注单并发的情况，这种情况下prefill和decode绝对不该互相拖累。比如prefile的slot显存不该影响decode，decode的kv cache，moe cache不该影响prefill。

4. ngram 全部放进 SSD。

## 包里有什么 / 没有什么

| | |
|---|---|
| **有** | 已打好补丁的 llama.cpp 完整源码（71 个提交，保留完整历史）、Windows 启动脚本与运行脚本、测量/分析脚本、设计文档、实测日志 |
| **没有** | 模型权重、任何密钥（HF token / API key）、编译产物（`build/`）、预编译二进制 |

> 注：`llama.cpp/models/` 下有 19 个 `ggml-vocab-*.gguf`（共约 74 MB），
> 那是**上游 llama.cpp 仓库自带**的词表测试文件（给 tests / llama-bench 用），不是模型权重。

> **可执行位提醒**：`llama.cpp/` 里有 125 个脚本（`ci/run.sh`、`.devops/tools.sh`、
> `examples/llama.android/gradlew`、`examples/model-conversion/scripts/**/*.sh` 等）
> 在 Windows 环境重放时丢了可执行位（`100755` → `100644`）。
> **Windows 上没有任何影响**；Linux / macOS 下需要先 `chmod +x` 才能直接执行它们。
> 核心构建路径（cmake + ninja）不受影响。

体积：源码快照约 170 MB。

---

## 快速上手

### 0. 硬件

显存与内存要求**取决于模型**：专家权重要一份 page-locked 副本常驻物理内存，
不可换页、不可回收，所以主机内存是硬约束。具体数字见对应模型的文档。

工具链：CUDA Toolkit（nvcc 在 PATH）、MSVC 2022、CMake ≥ 3.22、Ninja、Python 3.9+。

### 1. 编译

```powershell
cd llama.cpp
cmake -B build -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DGGML_CUDA=ON ^
      -DCMAKE_CUDA_ARCHITECTURES=89 ^
      -DGGML_NATIVE=ON ^
      -DLLAMA_CURL=OFF ^
      -DLLAMA_BUILD_UI=OFF ^
      -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --config Release -j
```

- `CMAKE_CUDA_ARCHITECTURES` 按显卡改：**89 = Ada（RTX 40 系）**，120 = Blackwell（RTX 50 系），
  90 = Hopper，40 = Ampere，86 = Ampere 消费级。
- `LLAMA_CURL=OFF`：不需要 libcurl，少一个依赖。
- `LLAMA_USE_PREBUILT_UI=OFF` **必须加**：不加会从 HF 拉 UI 资源，
  与本仓库 `scripts/ui-assets.cmake` 校验脚本要的 `bundle[hash].js` / `workbox[hash].js` 对不上，
  报 `UI: missing required asset(s)`。只用 HTTP API 就不需要 Web UI。
- 产物：`build/bin/llama-server.exe`

### 2. 拿模型 / 3. 启动 / 4. 验证

模型不在包内，启动参数与验证方式随模型而变，见「模型专属文档」。
Qwen4-35B-A3B 的启动器见 `qwen4-35b-a3b/runtime/start-fork.bat`（路径参数化，注释说明各开关）；
逐项参数的实测依据、四档 bench 与踩过的坑见 `docs/README-qwen4-35b-a3b.md`。

---

## 一分钟版原理

整张卡装不下全部专家权重，所以要一边算一边从内存往显存搬。
本项目的做法是**两条互斥的搬运路径**：

- **prefill 路径**（大批量）：**按层整层预取、用完即释放**，FSDP / ZeRO-3 式。
  token 一多，每层专家几乎必然全被用到，所以干脆整层一次 DMA 传上去，
  算完就扔；3 槽 staging ring 让「上传第 L+1 层」与「计算第 L 层」重叠。
- **cache 路径**（decode，小 batch）：专家 id 在 GPU 侧查 slot map，
  **命中的专家根本不用搬**，只有 miss 的才上传。

走哪条路由「上一次 forward 的未命中率」预测（`LLAMA_MOE_MISS_THRESHOLD=16`），
所以多轮对话不会每轮都把 cache 洗空。

三个让这套东西跑得动的关键改动：

1. **专家权重必须真锁页**：`cudaHostRegister` 并不真的锁页（上传只有 5~16 GB/s），
   必须用 `cudaMallocHost` 分配的 buffer（实测 26.71 GB/s）。
2. **resident 层是 prefill 专用**：prefill 时这些层走 device-to-device 不碰 PCIe，
   decode 前默认释放，把显存预算让给动态 cache。
3. **cache 预算跟随空闲内存**，而不是写死。

完整推导、代码位置、实测数字见 **`docs/DESIGN.md`**。

---

## 模型专属文档

| 文件 | 内容 |
|---|---|
| `docs/README-qwen38-flash-next.md` | Qwen3.8-Flash-Next（120.8 B）上的验证环境、模型来源、启动与实测 |
| `docs/README-qwen4-35b-a3b.md` | Qwen4-35B-A3B（激活 3B）上的验证环境、启动参数、实测 bench 与踩过的坑 |

## 文档索引

| 文件 | 内容 |
|---|---|
| **`docs/DESIGN.md`** | **设计文档（先读这个）**：架构、两条搬运路径、关键机制、取舍、容量模型、实测、部署要点、已知限制 |
| **`docs/DESIGN-CONSTRAINTS.md`** | **四条关键设计约束**：为什么是这四条、怎么做到的、与上游 #33963 的差异 |
| `docs/SETUP.md` | 部署手册：前置条件、编译、下载、启动、客户端接入、常见问题 |
| `docs/FINDINGS.md` | 实测与研究日志（127 KB）：从零开始的每一轮实验、被推翻的假设、原始数据 |
| `docs/ANALYSIS.md` | 早期分析笔记 |
| `qwen38/runtime/README.md` | Windows GUI 启动器（Launcher.cs）的说明 |
| `NOTICE.md` | 许可与出处 |

## 目录结构

```
llama-moe-tiering/
├── README.md / NOTICE.md
├── docs/       DESIGN.md  SETUP.md  FINDINGS.md  ANALYSIS.md  README-*.md
├── qwen38/
│   ├── runtime/   启动器与运行脚本
│   ├── scripts/   下载、校验、容量分析、测量脚本
│   └── prompts/   测量用 prompt
├── qwen4-35b-a3b/
│   └── runtime/   启动器（推荐参数集，路径参数化）
└── llama.cpp/     已打好补丁的完整源码（可直接编译，保留完整历史）
```

## 许可

llama.cpp 为 MIT 许可（原始 `LICENSE` 保留在 `llama.cpp/LICENSE`）。
第三方组件许可保留在各自目录。**模型权重不在包内**，
各 checkpoint 的许可以其发布页为准。详见 **`NOTICE.md`**。
