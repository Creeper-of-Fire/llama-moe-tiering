# 许可与出处

本包是一个**推理运行时**（源码 + 脚本 + 文档），**不含任何模型权重，也不含任何凭据**。

---

## 1. llama.cpp（本包源码的来源）

- **上游项目**：llama.cpp — https://github.com/ggml-org/llama.cpp
- **许可**：MIT。原始许可文件原样保留在本包中：`src/llama.cpp/LICENSE`
- **上游基线 commit**：`781dbc5`
  （本 fork 以它为起点，单次导入成一个 root commit：`c7dfe08`）
- **本 fork 的提交数**：66（= 65 个上游同步/实验提交 + 1 个 Windows 原生落地提交
  `718b241`「Windows native: page-locked host experts, resizable MoE cache, miss-rate path split」）
- **完整历史**：`patches/llama-fork-history.bundle`（可用 `git clone` 直接还原整个仓库）

MIT 许可全文见 `src/llama.cpp/LICENSE`。本包对上游代码的所有改动，
都以上游 MIT 许可分发。

## 2. 第三方组件

`src/llama.cpp` 快照里保留了上游 vendored 依赖的原始许可文件，例如：

| 路径 | 组件 |
|---|---|
| `vendor/cpp-httplib/LICENSE` | cpp-httplib |
| `vendor/hash/sha256/LICENSE` | sha256 |
| `vendor/hash/xxhash/LICENSE` | xxHash |
| `vendor/hash/rotate-bits/LICENSE.md` | rotate-bits |
| `gguf-py/LICENSE` | gguf-py |
| `licenses/LICENSE-jsonhpp` | jsonhpp |

各组件的许可条款以这些文件为准。

## 3. 模型权重（**不在本包内**）

模型必须自行从发布方获取。**本包不包含、不再分发任何 GGUF 权重**。
下列仓库的许可以其各自的发布页 / 模型卡为准：

| 仓库 | 内容 | 备注 |
|---|---|---|
| `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` | IQ4_XS（3 分片，90.78 GiB）+ F16 mmproj | **gated 仓库**，需要 HuggingFace token（read 权限即可） |
| `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` | IQ3_XXS（2 分片，76.1 GB） | 较省内存的档位 |
| `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` | 上游 GSQ-RCO 量化 | 上游来源，非 uncensored |

- 两个第三方 GGUF 仓库中的权重是 **abliterated / uncensored** 版本——
  即对拒答方向做过消融改写。**是否使用、以及由此产生的一切后果，由使用者自行判断与承担。**
- GGUF 头部里带 `general.license` 等元数据字段，可用本包的
  `src/qwen38/scripts/gguf_meta_dump.py` 读取，以文件里的声明为准。
- 本包的脚本、文档与实测数据**不含任何模型权重**。

## 4. 凭据

- 本包**不含**任何 HuggingFace token、API key、Cookie 或密码。
- 下载脚本 `src/qwen38/scripts/_dl_orca.py` 从**包外**的
  `C:\src\qwen38\logs\hf-token.txt` 读取 token（纯文本，无 BOM），
  运行服务的 api key 由 `start-local.ps1` 写在运行目录的
  `logs/api-key.txt`。这两个文件都**不在**本包内。
- 如果你看到本包里有任何看起来像密钥的内容，那一定是误放，请立刻报告并删除。

## 5. 免责与适用性

- 本包里的**性能数字全部来自单台机器**（RTX 5090 + 96 GB RAM + Windows 原生），
  换硬件会显著不同；数字的来源与口径见 `docs/FINDINGS.md`。
- 部分 Metal 后端改动处于实验阶段，其中若干 kernel **比上游更慢**
  （上游提交信息里已注明），不保证在 Apple Silicon 上有收益。
- 模型输出由权重与推理实现共同决定。本包的改动会改变数值结果
  （例如切换搬运路径会改变 batch 形状，从而让 logits 位移约 1 nat）。
  请不要在未经回归测试的情况下把它用于需要逐位可复现的场景。

## 6. 引用格式

如果这份运行时或它的设计文档对你的工作有帮助，可以这样引用：

```
Qwen3.8-Flash-Next on a single consumer GPU:
a llama.cpp fork with page-locked host experts, an FSDP/ZeRO-3-style
prefill path (per-layer whole-layer prefetch and release) and a
miss-rate-predicted MoE cache path.
Baseline: ggml-org/llama.cpp @ 781dbc5 (MIT).
```
