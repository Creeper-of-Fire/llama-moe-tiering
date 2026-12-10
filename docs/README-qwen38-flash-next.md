# Qwen3.8-Flash-Next 上的验证记录

> 本文件是从早期 README 提取出来的**模型专属**内容，记录的是这套运行时在
> Qwen3.8-Flash-Next（120.8 B 稀疏 MoE）上的验证环境与实测数据。
> 运行时本身与具体模型无关，机制说明见根目录 `README.md`。

## 验证环境

| 项 | 配置 |
|---|---|
| 模型 | Qwen3.8-Flash-Next（120.8 B 稀疏 MoE） |
| GPU | RTX 5090（32 GB，sm_120 / Blackwell） |
| 主机内存 | 96 GB |
| 系统 | Windows 原生 |

## 硬件要求

| 项 | 要求 | 说明 |
|---|---|---|
| GPU | 单张 ≥ 24 GB 显存的 NVIDIA 卡 | 实测 RTX 5090（32 GB，sm_120） |
| **主机内存** | **≥ 64 GB，建议 ≥ 96 GB** | **硬约束**：专家权重要一份 page-locked 副本常驻物理内存，不可换页、不可回收 |
| 磁盘 | 额外 ≥ 110 GB | 模型 90.8 GiB + mmproj 0.9 GiB + 下载临时块 |
| 工具链 | CUDA Toolkit（nvcc 在 PATH）、MSVC 2022 (v14.44)、CMake ≥ 3.22、Ninja、Python 3.9+ | |

> **为什么内存是硬约束**：专家权重占全模型 68%，必须以锁页副本放进物理内存。
> 由此推出**专家有效位宽上限 ≈ 4.7 bpw**——Q4_K_S 起就放不下了。
> 详见 `docs/DESIGN.md` §6.1。

## 模型来源（不在包内）

| 仓库 | 档位 | 大小 | 说明 |
|---|---|---|---|
| `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` | IQ4_XS | 90.78 GiB（3 分片） | **gated，需要 HF token**；uncensored；实测 16.4 ms/tok |
| `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` | IQ3_XXS | 76.1 GB（2 分片） | 较省内存；实测 13.0 ms/tok |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` | — | — | 上游 GSQ-RCO 量化，非 uncensored |

视觉模态另需匹配的 projector：`mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf`（0.9 GiB）。

**下载要点**（都踩过坑，细节见 `docs/SETUP.md` §3.3）：

- 走镜像 `https://hf-mirror.com`，**必须加 `--location-trusted`**，否则 308 跳转后 Authorization 头丢失 → 401。
- 大 Range 请求会卡死 ⇒ **32 MB 小块 × 16 并发**。
- 下载进程要脱离任务生命周期（CI / agent 的后台任务被回收时进程会被一起杀掉），
  用 `Start-Process` 拉起来并重定向日志。

```powershell
python qwen38/scripts/_dl_orca.py      # 需要 %SRC_ROOT%\qwen38\logs\hf-token.txt
python qwen38/scripts/verify_orca.py   # sha256 校验
```

## 启动

```powershell
powershell -File qwen38\runtime\start-local.ps1 ^
  -Model "%MODEL_ROOT%\qwen38-fn-uncensored-orca\IQ4_XS\Qwen3.8-Flash-Next-Uncensored-IQ4_XS-00001-of-00003.gguf" ^
  -Ctx 262144 -Mode IQ4_XS -WaitSec 900
```

- llama.cpp 会**自动发现同目录的另外两个分片**（按 `-0000X-of-0000Y` 命名），只需指第一片。
- 换机器时改这三个环境变量之一即可：
  `QWEN38_BIN`（llama-server.exe 路径）、`QWEN38_WORKDIR`（工作目录）、
  `QWEN38_MODEL_ROOT`（模型根目录）。
- 其它开关：`-Stop` / `-Status` / `-DisableVision` / `-PrivateLayers 48` /
  `-CacheMiB 8000` / `-MarginMiB 4096` / `-MissThreshold 16`。

## 验证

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
细节见 `docs/DESIGN.md` §9。

## 这个模型上的容量前提

整张卡装不下 120.8 B 的专家权重（占全模型 68%），所以要一边算一边从内存往显存搬。
专家权重必须以锁页副本放进物理内存，由此推出专家有效位宽上限 ≈ 4.7 bpw。
