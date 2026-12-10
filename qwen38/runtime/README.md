# Qwen3.8-Flash-Next (125B MoE, uncensored) — 原生 Windows 高速混合推理

本机部署完成记录。**全部原生 Windows 11，不使用 WSL / 虚拟机 / 双系统。**

---

## 1. 结论先说

`LLAMA_MOE_CACHE_FETCH=1`（GPU 侧零拷贝取专家）在干净环境下**工作正常**，实测数据：

| 指标（热缓存，实测本机） | FETCH=1（最终配置） | FETCH=0（旧） |
|---|---:|---:|
| 代码生成 decode | **152.5 t/s** | 121.9 |
| 长文生成 decode | **151.0 t/s** | 133.4 |
| 3.1K 上下文 decode | **174.8 t/s** | 168.2 |
| 3.1K 上下文 prefill | 362.7 t/s | 407.4 |
| 冷启动到可服务 | 11 s | 10 s |
| 显存占用 | 29.6 / 32.6 GB | 31.1 |
| 空闲物理内存 | 36.6 GB（专家被页锁定 40GB） | 67 GB |

对比社区参考机（RTX **4090 24GB** + 128GB，同款 fork，代码 97.9 / 文章 93.4 t/s）：
**本机快 1.6 倍**。对比 Basalt 在 5090 上的 187 t/s，已达其 **75–93%**，而且是原生 Windows。

> **注意**：`FETCH=1` 不改善 prefill。源码里 `fetch_enabled()` 要求 `n_tokens <= 8`，
> GPU 侧查表只服务 decode；prefill 走大 batch 路径，仍受限于同步专家上传。
> prefill 的天花板在 ~400 t/s，这是设计使然，不是配置问题。

---

## 2. 为什么选这个方案（以及为什么不是 Basalt）

Qwen3.8-Flash-Next 的推理速度几乎完全由**引擎**决定，不是显卡。社区 7 引擎横评
（单卡 5090 @400W + 128GB）给出的 decode 排名：

| 引擎 | 5090 decode | 原生 Windows |
|---|---:|---|
| Basalt（Strata fork，Blackwell 专用） | ~187 t/s | ❌ Linux only |
| Infernix | 174 t/s | ❌ |
| capy-flash | 143 t/s | ❌ |
| Strata | 123 t/s | ❌ |
| llama.cpp + **moe-on-a-desk patch** | — | ✅ **本方案** |
| 原版 llama.cpp | 36 t/s | ✅ |

Basalt 没有 Windows 二进制，且社区反馈 W11 自身吃掉显存/内存会导致**专家溢出**掉到 CPU
—— 有 RTX 5090 + 64GB 用户为它专门换到了 CachyOS（256K 上下文 ~200 t/s）。

本方案用 [`hokar3361/moe-on-a-desk`](https://github.com/hokar3361/moe-on-a-desk) 的
**`windows/` 原生 Windows 版**：llama.cpp `781dbc5` + **65 个 patch**
（55 Mac + 3 WSL + 7 Windows），相对原版 **+35%**，且量化未改动、代码输出逐字相同。

核心机制：
1. **GPU 侧专家缓存命中**（`GGML_OP_MOE_FETCH`）：缺哪个专家由 GPU 判断并从页锁定内存直接 DMA。
2. **Hyper-connection 混合算子融合**（`GGML_OP_HC_MIX`）：每层两次 4 流混合，十几个小 kernel 合为 3 个。
3. **小 batch graph 缓存**（`LLAMA_GRAPH_CACHE=16`）：草稿宽度变化时不重建 CUDA graph。
4. **输入拷贝异步化**：消除每次推理 ~30 次「拷贝→同步」，GPU 原本每次空等 ~0.35ms。
5. **MTP 草稿头**（`--spec-type draft-mtp`）：一次预测多 token，主模型逐 token 验证，输出不变。

---

## 3. 权重

**[`SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF`](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)**（424 万下载，同类最高）

| 文件 | 大小 | 字节数（已校验） |
|---|---:|---:|
| `IQ3_XXS/…-00001-of-00002.gguf` | 44.09 GiB | 47,342,144,896 ✅ |
| `IQ3_XXS/…-00002-of-00002.gguf` | 26.82 GiB | 28,800,138,432 ✅ |
| `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | 3.85 GiB | 用于 MTP 草稿 |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 0.845 GiB | 视觉，可选 |

- **GSQ-RCO** = 这条加速链路专用的 ~3bit 格式（ISTA-DASLab），**不是**普通 K-quant。
- **abliterated** = 去除拒答层，即 uncensored。
- 第 2 分片 26.82GB 主要是 51B N-gram 嵌入表，走 `mmap` 按需读取，**不常驻**。
- 未选 NVIDIA 官方 NVFP4：那是 135GB，给 128GB 统一内存的 GB10 设计；本机 32+93.7=125.7GB 放不下。

---

## 4. 使用

```powershell
C:\src\qwen38\run-qwen38.bat start      # 启动（默认 cache 21500MiB, ctx 16384）
C:\src\qwen38\run-qwen38.bat stop       # 停止
C:\src\qwen38\run-qwen38.bat bench      # 跑基准
C:\src\qwen38\run-qwen38.bat chat       # 打开 Web UI

# 调参
$env:MOE_CACHE=20000; $env:CTX=32768; C:\src\qwen38\run-qwen38.bat start
```

OpenAI 兼容：`POST http://127.0.0.1:8091/v1/chat/completions`

```bash
curl http://127.0.0.1:8091/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model":"qwen3.8-flash-next",
  "messages":[{"role":"user","content":"你好"}],
  "max_tokens":256
}'
```

### 显存 / 提交预算（最终配置 `--moe-cache-mib 20000`）

```
显存 32.6 GB
├─ 固定    ~9.6 GB   非专家权重 + MTP 头 + KV + 计算缓冲 + 桌面显示
├─ 专家缓存 20.0 GB  ← 40GB 专家里约 50% 常驻
└─ 余量     ~3.0 GB

系统 commit 99.7 GB（干净开机）
├─ 基线    ~14 GB    Windows + 其他程序
├─ 服务    ~72 GB    ≈ 显存占用 + FETCH 的页锁定开销
└─ 余量    ~14 GB    ← 低于 45GB 就别开 FETCH=1
```

`--moe-cache-mib` 决定多少专家常驻显存。**这个参数对速度极其敏感**：
实测 20000 时 decode 152 t/s，降到 16000 直接腰斩到 57 t/s（命中率 50%→40%，
缺失走同步上传路径）。显存允许的话尽量给足。

---

## 5. ⚠️ 一个真坑 + 一个我最初踩错的地方

### ① `FETCH=1` 报 CUDA OOM 时，先查 **commit**，别信显存（真坑）

`FETCH=1` 需要比 `FETCH=0` 多约 **45GB 的系统 commit**。commit 不足时，报错长这样：

```
pin_host_experts: page-locked 39.97 GiB of host experts in 144 ranges
CUDA error: out of memory
  in function ggml_backend_cuda_buffer_set_tensor ... cudaStreamSynchronize
```

而那一刻 `nvidia-smi` 只用了 **16.5 / 32.6 GB** —— 显存还剩一半。这是 WDDM 的经典陷阱：
每块显存分配都要系统 commit 背书（因为驱动可以把显存换页到内存），**commit 上限 = 物理内存 + 页面文件**。

排查命令：

```powershell
(Get-Counter '\Memory\Committed Bytes').CounterSamples.CookedValue / 1GB
(Get-Counter '\Memory\Commit Limit').CounterSamples.CookedValue   / 1GB
```

余量要 ≥ 45GB 才够 `FETCH=1`。干净开机约 `14 / 100 GB`（85GB 余量，够）。

### ② 崩溃会留下「幻影 commit」，只有重启能清

**正常启停绝对不泄漏**（实测两轮 cycle：119.6 → 107.9 GB，精确回落，僵尸数 0 增长）。

但进程**死在 CUDA 驱动内部**时（`GGML_ABORT` 从 CUDA 错误里直接 abort，context 没销毁），
会留下 `threads=0 / handles=0` 的僵尸进程，仍被记着 commit：

| 清理方式 | 结果 |
|---|---|
| `Stop-Process -Force` / `taskkill /F` | Access denied（已死进程杀不掉） |
| WMI `Terminate` | ReturnValue=2 |
| **`Win+Ctrl+Shift+B` 重置显卡驱动** | ❌ 实测无效（5→5，commit 纹丝不动） |
| 设备管理器禁用/启用显卡 | 需管理员 |
| **重启** | ✅ 唯一有效 |

诊断特征：committed 数字和物理内存/页面文件对不上 ——
`committed - 已用物理 > 页面文件大小` 就说明有幻影记账。

### ③ `-lm mmap+mlock` 会炸 MTP 头

mlock 整个 70GB 文件撞 commit 上限（默认页面文件仅 6GB），
MTP 头加载时报 `VirtualLock ... 页面文件太小`，随后
`GGML_ASSERT(ctx->mem_buffer != NULL) failed`。

→ **用 `-lm mmap`**（纯 mmap，靠 OS 页缓存）。模型 70.9GB < 93.7GB 内存，
热身后全在页缓存里，实测 11 秒冷启动。

---

## 6. 构建（已完成，供复现）

```powershell
# patch 包（GitHub git 协议在本机被重置，用 codeload）
Invoke-WebRequest "https://codeload.github.com/hokar3361/moe-on-a-desk/zip/refs/heads/main" -OutFile moe.zip
# llama.cpp 指定 commit —— 不要用最新版，patch 是按 781dbc5 做的
Invoke-WebRequest "https://codeload.github.com/ggml-org/llama.cpp/zip/781dbc5ac98921dbdb5e5b2ec5b7a50960e937d4" -OutFile llama.zip

# 建仓 + 顺次应用 65 个 patch
git init; git config core.autocrlf false; git add -A; git commit -m base
Get-ChildItem mac125b\patches\*.patch, wsl\patches\*.patch, windows\patches\*.patch | Sort-Object Name |
  ForEach-Object { git -c core.autocrlf=false am $_.FullName }

# 编译：SM120 = RTX 50 系。JOBS 保持 4（8+ 时 nvcc/ptxas 会随机崩）
$env:VCVARS    = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
$env:JOBS = "4"
windows\tools\build-win.bat C:\src\llama.cpp 120 build
```

产物：`C:\src\llama.cpp\build\bin\llama-server.exe`（`0.6.0-dev, build 66, commit 5597bf4`，MSVC 19.44）

### 下载权重（本机网络备忘）
- 本地代理 `127.0.0.1:17890`（WinINET）。**curl 必须显式 `--proxy`，且并发连接会被限流**。
- 代理中途挂掉后，`hf-mirror.com` 直连可用（31–64 MB/s）。
- `huggingface_hub` 的 `.incomplete` 在本机不落盘，改 `curl` 直写目标文件。
- `curl -C -` 对 **0 字节文件会卡死**；先用 `-o` 裸下，再续传。

---

## 7. 文件清单

| 路径 | 作用 |
|---|---|
| `C:\src\qwen38\run-qwen38.bat` | 启动/停止/基准/Web UI |
| `C:\src\qwen38\start-server.ps1` | 带健康检查的启动器 |
| `C:\src\qwen38\try-server.ps1` | 参数试错探测器（起一下、看结果、自动关） |
| `C:\src\qwen38\bench.ps1` | 冷/热两轮吞吐基准 |
| `C:\src\qwen38\gguf_tensors.py` | GGUF 张量表解析（含自定义 quant type） |
| `C:\src\llama.cpp` | 已打 65 个 patch 的源码树（66 commits） |
| `F:\models\qwen38-fn-uncensored` | 权重 |
