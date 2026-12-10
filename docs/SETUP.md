# 部署手册

从零到跑起来，本机实测过的完整步骤。

---

## 0. 前置条件

| 项 | 要求 | 备注 |
|---|---|---|
| 操作系统 | Windows 10/11 x64 | 主目标平台；Linux / macOS 可编译，但 MoE cache 路径的调优是按 Windows 做的 |
| GPU | 单张 >= 24 GB 显存的 NVIDIA 卡 | 实测 RTX 5090（32 GB，sm_120）；>= 24 GB 才能装下 KV + 常驻层 |
| 主机内存 | **>= 64 GB，强烈建议 >= 96 GB** | 专家权重的锁页副本常驻物理内存且不可换页，这是硬约束 |
| CUDA | 与显卡匹配的 Toolkit | 需要 nvcc 在 PATH |
| 编译器 | MSVC 2022 Build Tools (v14.44) | |
| 构建工具 | Ninja + CMake >= 3.22 | |
| Python | 3.9+ | 仅用于下载/校验/测量脚本 |
| 磁盘 | 额外 >= 110 GB | 模型 90.8 GiB + mmproj 0.9 GiB + 下载临时块 ~91 GiB |

> **内存是这套东西的第一约束**：见 DESIGN.md §6.1。
> 专家有效位宽上限约 4.7 bpw，超过就放不进物理内存。

---

## 1. 目录布局

```
qwen38-flash-next-runtime/
├── README.md                 本文件的上级索引
├── NOTICE.md                 许可与出处
├── docs/
│   ├── DESIGN.md             设计文档（先读这个）
│   ├── SETUP.md              本文件
│   ├── FINDINGS.md           实测与研究日志（127 KB，全部实验记录）
│   └── ANALYSIS.md           早期分析笔记
├── patches/
│   ├── 0001-...0066-*.patch  66 个补丁，按提交顺序
│   └── llama-fork-history.bundle  完整 git 历史（单文件，可 git clone）
└── src/
    ├── llama.cpp/            已打好补丁的完整源码（可直接编译）
    └── qwen38/
        ├── runtime/          启动器与运行脚本
        ├── scripts/          下载、校验、容量分析、测量脚本
        └── prompts/          测试用 prompt
```

**包里没有**：模型权重（太大且部分仓库是 gated）、任何密钥、编译产物。

---

## 2. 编译

### 2.1 直接用打包好的源码

```
cd src/llama.cpp
cmake -B build -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DGGML_CUDA=ON ^
      -DCMAKE_CUDA_ARCHITECTURES=120 ^
      -DGGML_NATIVE=ON ^
      -DLLAMA_CURL=OFF
cmake --build build --config Release -j
```

- CMAKE_CUDA_ARCHITECTURES=120 对应 Blackwell（RTX 50 系）。
  其它卡请改成对应值（40 = Ampere，89 = Ada，90 = Hopper）。
- LLAMA_CURL=OFF：不需要 libcurl，能省掉一个依赖。
- 产物：build/bin/llama-server.exe

### 2.2 从官方 llama.cpp 打补丁（想审阅改动时用）

```
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 781dbc5                # 本 fork 的基线
git am ../../patches/*.patch         # 66 个补丁
cmake -B build -G Ninja ...          # 同上
```

或者直接用 bundle：

```
git clone llama-fork-history.bundle llama.cpp
cd llama.cpp && git log --oneline | head -70
```

---

## 3. 获取模型

模型**不在包里**。两个可用来源：

### 3.1 orcarouter（本部署使用，uncensored + 高精度）

```
仓库：orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF
档位：IQ4_XS（90.78 GiB，3 分片）
文件：
  Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf
  Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00002-of-00003.gguf
  Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00003-of-00003.gguf
  mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf      (0.9 GiB，视觉投影)
```

该仓库是 **gated**，需要 HuggingFace token（read 权限即可）。

### 3.2 SC117（另一个作者，IQ3_XXS 档）

```
仓库：SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF
档位：IQ3_XXS（76 GB，2 分片），PLE 为 IQ4_NL
```

### 3.3 下载（重要：大文件不要用单条 Range）

镜像 CDN 在 **500 MB 以上**的 Range 请求上会卡死；**32 MB 小块 + 16 并发**实测 40+ MB/s。

```
# 1) 放 token
#    %SRC_ROOT%\qwen38\logs\hf-token.txt，内容是 hf_xxx（纯文本，无 BOM）
# 2) 下载（脚本会自动带 Authorization 头）
python src/qwen38/scripts/_dl_orca.py
# 3) 校验 sha256
python src/qwen38/scripts/verify_orca.py
```

- 脚本走 https://hf-mirror.com。**必须加 --location-trusted**，
  否则镜像 308 跳转到 huggingface.co 时 Authorization 头会被丢掉（表现为 401）。
- 镜像的 resolve/main/ 地址需要 token 时，curl -sI -L --location-trusted 才能拿到
  X-Linked-ETag（就是 LFS sha256）。
- **下载进程要脱离任务生命周期**：如果用 CI / agent 的后台任务跑，
  任务被回收时进程会被一起杀掉。稳妥做法是自己 @Start-Process@ 拉起来，日志重定向到文件。

---

## 4. 启动

### 4.1 命令行

```
# 目录约定（默认值是开发机上的路径，按需改）
set QWEN38_BIN=%SRC_ROOT%\llama.cpp\build\bin\llama-server.exe
set QWEN38_WORKDIR=%SRC_ROOT%\qwen38
set QWEN38_MODEL_ROOT=%MODEL_ROOT%
```

启动：

```
powershell -File src\qwen38\runtime\start-local.ps1 ^
  -Model "%MODEL_ROOT%\qwen38-fn-uncensored-orca\IQ4_XS\Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf" ^
  -Ctx 262144 -Mode IQ4_XS -WaitSec 900
```

llama.cpp 会**自动发现同目录的另外两个分片**（按 -0000X-of-0000Y 命名），
所以只需要指第一个分片。

常用开关：

| 开关 | 作用 |
|---|---|
| -Stop | 停服务 |
| -Status | 只看状态，不动服务 |
| -Ctx 262144 | 上下文长度 |
| -Model <path> | 换权重档位 |
| -Mode <tag> | 写进 logs/current-run.txt 的标签 |
| -DisableVision | 不挂 mmproj（省 1.1 GB VRAM） |
| -PrivateLayers 48 | 前 N 层用锁页 host 副本 |
| -CacheMiB 8000 | MoE cache 初始预算（会随空闲内存增长） |
| -MarginMiB 4096 | cache 生长时保留的空闲内存 |

### 4.2 GUI 启动器（可选）

```
cd src\qwen38\runtime
..\..\..\..\src\llama.cpp\build\bin\llama-server.exe   # 先编译好 llama.cpp
cmd /c build-launcher.bat
Qwen38Launcher.exe
```

启动器只是 start-local.ps1 的图形壳：下拉框选「下次启动加载哪个权重」，
横幅显示「实际在跑哪个」。它会实时刷新 commit / 空闲内存 / VRAM。

编译前要先关掉正在运行的 Qwen38Launcher.exe（文件被占用会编译失败）。

---

## 5. 客户端接入

服务是 **OpenAI 兼容**的：

```
POST http://127.0.0.1:8080/v1/chat/completions
Authorization: Bearer <logs/api-key.txt 里的 key>
{"model":"qwen38-flash-next","messages":[...],"max_tokens":512}
```

### 5.1 reasoning

服务端默认 --reasoning on，响应里会带 reasoning_content。
客户端可以传 reasoning_effort，但**取值只能是**：

```
low / medium / xhigh
```

其它值（default / high / minimal / max / off）会让
**每一个请求都返回 HTTP 500**。细节见 DESIGN.md §9。

### 5.2 图片模态

服务端挂了 --mmproj，请求里带 OpenAI 风格的 image_url data URL 即可：

```
{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}
```

### 5.3 MCode / DSH 接入示例

MCode（config.yaml 的 custom_provider）：

```
qwen38-local:
  api: openai-completions
  options:
    baseURL: "http://127.0.0.1:8080/v1"
    apiKey: "<你的 key>"
    authMode: api-key
  models:
    qwen38-flash-next:
      attachment: true
      reasoning: true
      modalities:
        input: [text, image]
      thinking:
        effortOptions: [low, medium, xhigh]
        defaultEffort: xhigh
```

DSH（cordis.patch.yml 的 llm-pi-ai）：

```
local:
  apiKeyEnv: LOCAL_API_KEY
  api: openai-completions
  baseURL: http://127.0.0.1:8080/v1
  models:
    - id: qwen38-flash-next
      name: qwen38-flash-next
      input: [text, image]
      reasoningEfforts:
        low: low
        medium: medium
        xhigh: xhigh
      compat:
        supportsDeveloperRole: false
```

supportsDeveloperRole: false 是因为 llama.cpp 用 chat template 渲染 system prompt，
不认 OpenAI 的 developer 角色。

---

## 6. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 每个请求都 500，错误里有 "Unexpected reasoning effort" | effort 值不在模板白名单 | 只用 low/medium/xhigh |
| 启动时 OOM / cudaMallocHost 失败 | 物理内存不够放锁页专家副本 | 降档位（见 §6.1 的 bpw 表）或减少 -PrivateLayers |
| 加载很慢（> 2 分钟） | 磁盘慢 / 页面缓存冷 | 第一次加载要读满 90 GB；之后有页缓存会快 |
| decode 只有 ~10 t/s | 走了 prefill 路径（cache 命中率低） | 看日志里 "the cache path" / "the prefill path" |
| 端口 8080 被占 | 上一个实例还在 | start-local.ps1 -Stop |
| 启动器编译失败 | Qwen38Launcher.exe 还在运行 | 先结束该进程 |
| 客户端连不上 | 用了旧 api key | key 在 logs/api-key.txt，重启后会复用同一个 |

---

## 7. 测量与分析脚本

都在 src/qwen38/scripts/：

| 脚本 | 作用 |
|---|---|
| ab_probe.py <label> | 跑 15 题固定题集，存 JSON（质量 + 速度） |
| ab_compare.py <a> <b> | 对比两份 ab_probe 结果 |
| vision_probe.py [model] [max_tokens] | 图片模态端到端 |
| _effort_probe.py | 逐个测模板接受哪些 effort 值 |
| _size_model.py <gguf> | 逐张量分类统计（专家 / PLE / attention / embed） |
| _fit_model.py | 容量可行性模型 |
| _local_hdr.py <file> | 只解析 GGUF 头（支持分片/未下载完的文件） |
| _resid.py <pid> | 进程内存区域分布 |
| _sysmem.py | commit limit / 页缓存 / 可用内存 |
| verify_orca.py | sha256 校验 |

FINDINGS.md 里有这些数字的完整来源。
