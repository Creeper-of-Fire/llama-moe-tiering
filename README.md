# Qwen3.8-Flash-Next 单卡推理运行时

**一句话**：让 120.8 B 参数的稀疏 MoE（Qwen3.8-Flash-Next）在一张 **32 GB 显卡 + 96 GB 内存**的
Windows 机器上跑起来的一整套东西——已打好补丁的 llama.cpp 源码、补丁序列、启动脚本、
测量脚本，以及设计文档和全部实测记录。

---

## 包里有什么 / 没有什么

| | |
|---|---|
| **有** | 已打好补丁的 llama.cpp 完整源码（66 个提交）、66 个补丁文件、完整 git 历史（bundle）、Windows 启动脚本与运行脚本、25 个测量/分析脚本、设计文档、实测日志 |
| **没有** | 模型权重（90 GB 起，且部分仓库 gated）、任何密钥（HF token / API key）、编译产物（`build/`）、预编译二进制 |

> 注：`src/llama.cpp/models/` 下有 19 个 `ggml-vocab-*.gguf`（共约 74 MB），
> 那是**上游 llama.cpp 仓库自带**的词表测试文件（给 tests / llama-bench 用），不是模型权重。

体积：源码快照约 168 MB，git bundle 约 35 MB，补丁约 1.1 MB。

---

## 快速上手

### 0. 先确认硬件够不够

| 项 | 要求 | 说明 |
|---|---|---|
| GPU | 单张 ≥ 24 GB 显存的 NVIDIA 卡 | 实测 RTX 5090（32 GB，sm_120） |
| **主机内存** | **≥ 64 GB，建议 ≥ 96 GB** | **硬约束**：专家权重要一份 page-locked 副本常驻物理内存，不可换页、不可回收 |
| 磁盘 | 额外 ≥ 110 GB | 模型 90.8 GiB + mmproj 0.9 GiB + 下载临时块 |
| 工具链 | CUDA Toolkit（nvcc 在 PATH）、MSVC 2022 (v14.44)、CMake ≥ 3.22、Ninja、Python 3.9+ | |

> **为什么内存是硬约束**：专家权重占全模型 68%，必须以锁页副本放进物理内存。
> 由此推出**专家有效位宽上限 ≈ 4.7 bpw**——Q4_K_S 起就放不下了。
> 详见 DESIGN.md §6.1。

### 1. 编译

```powershell
cd src/llama.cpp
cmake -B build -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DGGML_CUDA=ON ^
      -DCMAKE_CUDA_ARCHITECTURES=120 ^
      -DGGML_NATIVE=ON ^
      -DLLAMA_CURL=OFF
cmake --build build --config Release -j
```

- `CMAKE_CUDA_ARCHITECTURES=120` 对应 Blackwell（RTX 50 系）。
  其它卡改成对应值：40 = Ampere，89 = Ada，90 = Hopper。
- `LLAMA_CURL=OFF`：不需要 libcurl，少一个依赖。
- 产物：`build/bin/llama-server.exe`

想先审阅改动再编译，见 SETUP.md §2.2（从官方仓库打补丁 / 从 bundle clone）。

### 2. 拿模型（不在包里）

本项目实测使用的两个来源：

| 仓库 | 档位 | 大小 | 说明 |
|---|---|---|---|
| `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` | IQ4_XS | 90.78 GiB（3 分片） | **gated，需要 HF token**；uncensored；实测 16.4 ms/tok |
| `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` | IQ3_XXS | 76.1 GB（2 分片） | 较省内存；实测 13.0 ms/tok |

视觉模态另需匹配的 projector：`mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf`（0.9 GiB）。

**下载要点**（都踩过坑，细节见 SETUP.md §3.3）：

- 走镜像 `https://hf-mirror.com`，**必须加 `--location-trusted`**，否则 308 跳转后 Authorization 头丢失 → 401。
- 大 Range 请求会卡死 ⇒ **32 MB 小块 × 16 并发**。
- 下载进程要脱离任务生命周期（CI / agent 的后台任务被回收时进程会被一起杀掉），
  用 `Start-Process` 拉起来并重定向日志。

```powershell
python src/qwen38/scripts/_dl_orca.py      # 需要 C:\src\qwen38\logs\hf-token.txt
python src/qwen38/scripts/verify_orca.py   # sha256 校验
```

### 3. 启动

```powershell
powershell -File src\qwen38\runtime\start-local.ps1 ^
  -Model "F:\models\qwen38-fn-uncensored-orca\IQ4_XS\Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf" ^
  -Ctx 262144 -Mode IQ4_XS -WaitSec 900
```

- llama.cpp 会**自动发现同目录的另外两个分片**（按 `-0000X-of-0000Y` 命名），只需指第一片。
- 换机器时改这三个环境变量之一即可：
  `QWEN38_BIN`（llama-server.exe 路径）、`QWEN38_WORKDIR`（工作目录）、
  `QWEN38_MODEL_ROOT`（模型根目录）。
- 其它开关：`-Stop` / `-Status` / `-DisableVision` / `-PrivateLayers 48` /
  `-CacheMiB 8000` / `-MarginMiB 4096` / `-MissThreshold 16`。

### 4. 验证

```powershell
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -H "Authorization: Bearer <logs/api-key.txt 里的 key>" ^
  -d "{\"model\":\"qwen38-flash-next\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":64}"
```

**一个必须知道的坑**：`reasoning_effort` 的取值被 chat template 硬校验，
不在白名单里会**让每一个请求返回 HTTP 500**。两个 checkpoint 的安全交集是
**`low` / `medium` / `xhigh`**，客户端配置里必须正好是这三个。
细节见 DESIGN.md §9。

---

## 一分钟版原理

整张卡装不下 120.8 B 的专家权重（占全模型 68%），所以要一边算一边从内存往显存搬。
本项目的做法是**两条互斥的搬运路径**：

- **prefill 路径**（大批量）：**按层整层预取、用完即释放**，FSDP / ZeRO-3 式。
  token 一多，每层 512 个专家几乎必然全被用到，所以干脆整层一次 DMA 传上去，
  算完就扔；3 槽 staging ring 让「上传第 L+1 层」与「计算第 L 层」重叠。
- **cache 路径**（decode，小 batch）：专家 id 在 GPU 侧查 slot map，
  **命中的专家根本不用搬**，只有 miss 的才上传。

走哪条路由「上一次 forward 的未命中率」预测（`LLAMA_MOE_MISS_THRESHOLD=16`），
所以多轮对话不会每轮都把 cache 洗空。

三个让这套东西跑得动的关键改动：

1. **专家权重必须真锁页**：`cudaHostRegister` 并不真的锁页（上传只有 5~16 GB/s），
   必须用 `cudaMallocHost` 分配的 buffer（28 GB/s）。
2. **resident 层是 prefill 专用**：prefill 时这些层走 device-to-device 不碰 PCIe，
   decode 前默认释放，把显存预算让给动态 cache。
3. **cache 预算跟随空闲内存**，而不是写死。

完整推导、代码位置、实测数字见 **DESIGN.md**。

---

## 文档索引

| 文件 | 内容 |
|---|---|
| **docs/DESIGN.md** | **设计文档（先读这个）**：架构、两条搬运路径、关键机制、取舍、容量模型、实测、部署要点、已知限制 |
| **docs/SETUP.md** | 部署手册：前置条件、编译、下载、启动、客户端接入、常见问题 |
| **docs/FINDINGS.md** | 实测与研究日志（127 KB）：从零开始的每一轮实验、被推翻的假设、原始数据 |
| **docs/ANALYSIS.md** | 早期分析笔记 |
| **src/qwen38/runtime/README.md** | Windows GUI 启动器（Launcher.cs）的说明 |
| **NOTICE.md** | 许可与出处 |

## 目录结构

```
qwen38-flash-next-runtime/
├── README.md / NOTICE.md
├── docs/       DESIGN.md  SETUP.md  FINDINGS.md  ANALYSIS.md
├── patches/    0001..0066-*.patch + llama-fork-history.bundle
└── src/
    ├── llama.cpp/     已打好补丁的完整源码（可直接编译）
    └── qwen38/
        ├── runtime/   启动器与运行脚本
        ├── scripts/   下载、校验、容量分析、测量脚本（25 个）
        └── prompts/   测量用 prompt
```

## 许可

llama.cpp 为 MIT 许可（原始 `LICENSE` 保留在 `src/llama.cpp/LICENSE`）。
本包的第三方组件许可保留在各自目录。**模型权重不在包内**，
各 checkpoint 的许可以其发布页为准。详见 **NOTICE.md**。
