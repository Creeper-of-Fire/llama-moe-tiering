@echo off
title Qwen4-35B-A3B fork 128K cmoe
cd /d "%~dp0"

REM ---- deploy-time paths ----
REM QWEN4_CUDA_DIR : CUDA Toolkit root. Defaults to the system CUDA_PATH.
REM QWEN4_BIN      : llama-server.exe. Defaults to this repo's build output.
REM QWEN4_MODEL    : FIRST split of the GGUF (-m). NOT in the repo -- you MUST set it.
REM QWEN4_PLE      : external PLE table (--ple, alias of --shard). NOT in the repo -- you MUST set it.
REM                  PLE stays on SSD and is looked up per token (working set 1.15 KB/token),
REM                  so it must NOT be page-locked -- it would eat the expert budget.
REM                  See docs/DESIGN-CONSTRAINTS.md.

if not defined QWEN4_CUDA_DIR set "QWEN4_CUDA_DIR=%CUDA_PATH%"
if not defined QWEN4_BIN      set "QWEN4_BIN=%~dp0..\..\llama.cpp\build\bin\llama-server.exe"
if not defined QWEN4_MODEL    set "QWEN4_MODEL=X:\path\to\Qwen4-35B-A3B-UD-IQ4_XS-abliterated-00001-of-00002.gguf"
if not defined QWEN4_PLE      set "QWEN4_PLE=X:\path\to\Qwen4-35B-A3B-PLE-IQ4_NL.gguf"

if not exist "%QWEN4_MODEL%" (
    echo [ERROR] model not found at "%QWEN4_MODEL%".
    echo         Set QWEN4_MODEL to the FIRST split of your GGUF
    exit /b 1
)

if not exist "%QWEN4_BIN%" (
    echo [ERROR] llama-server.exe not found at "%QWEN4_BIN%".
    echo         Build it first -- see README, or set QWEN4_BIN.
    exit /b 1
)

set CUDA_VISIBLE_DEVICES=0

set http_proxy=
set https_proxy=
set all_proxy=
set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=

if defined QWEN4_CUDA_DIR set "PATH=%QWEN4_CUDA_DIR%\bin;%QWEN4_CUDA_DIR%\bin\x64;%PATH%"

REM MoE cache hit-rate logging, every 240 lookups.
set LLAMA_MOE_CACHE_LOG=240

REM LLAMA_MOE_PRIVATE_EXPERTS >= 1000000 = all layers. Without it the loader keeps the experts
REM mmap'd from the GGUF file (llama-model-loader.cpp:1343), so they are never really page-locked
REM and the uploads run at 5..16 GB/s instead of the full PCIe bandwidth. It also disables the
REM GPU-side MoE cache lookup (init_fetch) and with it the "mismatched hits" detector.
REM Measured at 16k, warm: prefill 2912.6 -> 3128-3353 t/s, decode 55.5 -> 71.3-72.2 t/s.
set LLAMA_MOE_PRIVATE_EXPERTS=36

REM ---- optional vision ----
REM QWEN4_MMPROJ : absolute path to the mmproj projector. NOT in the repo.
REM                 Vision input is enabled only when it is set and the file exists.
REM QWEN4_MMPROJ_GPU : set to 1 to offload the projector to the GPU. By default it stays in
REM                 host memory (--no-mmproj-offload). Measured on a 4k prompt + one image:
REM                 prefill 1406.6 -> 690.5 t/s, decode 74.0 -> 73.3 t/s (unchanged),
REM                 VRAM 15737 -> 15337 MiB, and the decoded image is identical.

set "QWEN4_VISION_ARGS="
if not defined QWEN4_MMPROJ goto :no_vision
if not exist "%QWEN4_MMPROJ%" (
    echo [WARN] QWEN4_MMPROJ not found: "%QWEN4_MMPROJ%" -- starting without vision
    goto :no_vision
)
set "QWEN4_VISION_ARGS=--mmproj "%QWEN4_MMPROJ%""
if not defined QWEN4_MMPROJ_GPU set "QWEN4_VISION_ARGS=%QWEN4_VISION_ARGS% --no-mmproj-offload"
:no_vision

REM ---- external PLE table ----
REM QWEN4_PLE is passed as --ple (alias --shard). A PLE-only GGUF holds just
REM per_layer_token_embd.weight and replaces the table inside the model, so the split
REM numbering is ignored. If the file is missing the server still starts, but the model
REM has no per-layer embedding table.
set "QWEN4_SHARD_ARGS="
if not defined QWEN4_PLE goto :no_ple
if not exist "%QWEN4_PLE%" (
    echo [WARN] QWEN4_PLE not found: "%QWEN4_PLE%" -- starting without the external PLE table
    goto :no_ple
)
set "QWEN4_SHARD_ARGS=--ple "%QWEN4_PLE%""
:no_ple

REM NOTE: the Chinese REM lines below are UTF-8. cmd reads this file with the OEM code page
REM       (936 on this box), where a three-byte UTF-8 character splits into two bytes plus a
REM       stray trailing byte that pairs with the 0x0A line ending and swallows the newline, so
REM       the next line gets glued on. That is harmless while every Chinese line is followed by
REM       another REM line, but it breaks a set statement or a caret continuation. Prefer
REM       ASCII-only comments here; if a parse error shows up, this is the first thing to check.

REM -ncmoe 36 : 36 层专家锁页在主机（14.62 GiB），剩下 4 层在显存。
REM         这是约束 5 的产物。
REM -b 16384 -ub 8192 : with -ncmoe 36, prefill releases the banks, so a big ubatch fits.
REM         16384 是天花板（mmid.cu:145 在 ubatch >= 32768 时断言——这个机制可能本身也是不靠谱的），但可能不是最快的。
REM         我的测试结果是，8192 相对 16384：16k 快 10.4%、64k 快 2.3%、4k 快 2.4%、128k 持平，还省 2929 MiB。
REM         这只是本机本模型本量化档的推荐值，不是最优值：4096 在 4k 档更快（+2.8%），
REM         换模型 / 换卡 / 换量化档结论可能变，建议自己扫一遍再定，别直接照抄。
REM --ctx-checkpoints 0 : the server otherwise builds 32 x 63 MiB context checkpoints per
REM         prompt (~2 GB of extra KV copies). Measured on a 16k prompt: 2733.1 t/s with
REM         checkpoints, 3188.4 t/s without (+16.7%).
REM --parallel 1 : single slot, multi-slot multiplies KV cache.
REM -ctk/-ctv q8_0 : quantized KV, -1.3% cost, context -42%.
REM --spec-type none : ngram x5 and draft-mtp all measured net negative.

"%QWEN4_BIN%" ^
  -m "%QWEN4_MODEL%" ^
  %QWEN4_SHARD_ARGS% ^
  -ngl 99 -ncmoe 36 ^
  -c 131072 -ctk q8_0 -ctv q8_0 ^
  -b 16384 -ub 8192 ^
  --moe-cache-mib-max 8192 ^
  --spec-type none ^
  --ctx-checkpoints 0 ^
  --parallel 1 ^
  --jinja ^
  --host 127.0.0.1 --port 8081 ^
  %QWEN4_VISION_ARGS%

if errorlevel 1 pause
