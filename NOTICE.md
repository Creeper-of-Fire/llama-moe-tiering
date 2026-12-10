# 许可与出处

本包是一个**推理运行时**（源码 + 脚本 + 文档），**不含任何模型权重，也不含任何凭据**。

---

## 1. llama.cpp（本包源码的来源）

- **上游项目**：llama.cpp — https://github.com/ggml-org/llama.cpp
- **许可**：MIT。原始许可文件原样保留在本包中：`llama.cpp/LICENSE`
- **上游基线 commit**：`781dbc5`（2026-10-10）
  本 fork 以它为起点，单次导入成一个 root commit，不挂在上游历史链上。
- **本 fork 的提交数**：71
  = 1 个上游基线导入 + 65 个上游同步/实验提交 + 1 个 Windows 原生落地提交
  （page-locked host experts、resizable MoE cache、miss-rate path split）
  + 4 个本仓库自己的提交（Qwen4-35B-A3B 适配、量化 KV cache 修复、
  to_fp16_rows 移植、MoE cache type 分区改造）
- **完整历史**：全部保留在 `llama.cpp/` 的 git 历史中，可直接 `git log` 追溯。

MIT 许可全文见 `llama.cpp/LICENSE`。本包对上游代码的所有改动，
都以上游 MIT 许可分发。

## 2. 第三方组件

`llama.cpp/` 快照里保留了上游 vendored 依赖的原始许可文件，例如：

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
各 checkpoint 的许可以其各自的发布页 / 模型卡为准；
本仓库验证过的模型与来源见 `docs/README-*.md`。

- 部分第三方 GGUF 仓库中的权重是 **abliterated / uncensored** 版本——
  即对拒答方向做过消融改写。**是否使用、以及由此产生的一切后果，由使用者自行判断与承担。**
- GGUF 头部里带 `general.license` 等元数据字段，可用本包的
  `qwen38/scripts/gguf_meta_dump.py` 读取，以文件里的声明为准。
- 本包的脚本、文档与实测数据**不含任何模型权重**。

## 4. 凭据

- 本包**不含**任何 HuggingFace token、API key、Cookie 或密码。
- 下载脚本 `qwen38/scripts/_dl_orca.py` 从**包外**的
  `%SRC_ROOT%\qwen38\logs\hf-token.txt` 读取 token（纯文本，无 BOM），
  运行服务的 api key 由 `start-local.ps1` 写在运行目录的
  `logs/api-key.txt`。这两个文件都**不在**本包内。
- 如果你看到本包里有任何看起来像密钥的内容，那一定是误放，请立刻报告并删除。

## 5. 免责与适用性

- 本包里的**性能数字全部来自单台机器的实测**，换硬件会显著不同；
  每个数字对应的具体模型与硬件见 `docs/README-*.md` 与 `docs/FINDINGS.md`。
- 部分 Metal 后端改动处于实验阶段，其中若干 kernel **比上游更慢**
  （上游提交信息里已注明），不保证在 Apple Silicon 上有收益。
- 模型输出由权重与推理实现共同决定。本包的改动会改变数值结果
  （例如切换搬运路径会改变 batch 形状，从而让 logits 位移约 1 nat）。
  请不要在未经回归测试的情况下把它用于需要逐位可复现的场景。

## 6. 引用格式

如果这份运行时或它的设计文档对你的工作有帮助，可以这样引用：

```
A llama.cpp fork for running sparse MoE models that do not fit in VRAM:
page-locked host experts, an FSDP/ZeRO-3-style prefill path
(per-layer whole-layer prefetch and release) and a
miss-rate-predicted MoE cache path.
Baseline: ggml-org/llama.cpp @ 781dbc5 (MIT).
```
