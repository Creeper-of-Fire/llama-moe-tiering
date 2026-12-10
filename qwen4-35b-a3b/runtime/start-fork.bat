@echo off
title Qwen4-35B-A3B fork 128K cmoe
cd /d "%~dp0"

REM ---- deploy-time paths ----
REM QWEN4_CUDA_DIR : CUDA Toolkit root. Defaults to the system CUDA_PATH.
REM QWEN4_BIN      : llama-server.exe. Defaults to this repo's build output.
REM QWEN4_MODEL    : absolute path to the GGUF. NOT in the repo -- you MUST set it.

if not defined QWEN4_CUDA_DIR set "QWEN4_CUDA_DIR=%CUDA_PATH%"
if not defined QWEN4_BIN      set "QWEN4_BIN=%~dp0..\..\llama.cpp\build\bin\llama-server.exe"

if not defined QWEN4_MODEL (
    echo [ERROR] QWEN4_MODEL is not set. Point it at your Qwen4-35B-A3B GGUF, for example:
    echo         set "QWEN4_MODEL=X:\path\to\Qwen4-35B-A3B-UD-IQ4_XS-fork-native.gguf"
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

REM -cmoe : all MoE experts stay page-locked in host memory (11.28 GiB).
REM         This is the fork design: GPU holds non-expert weights + MoE cache of hot experts.
REM         With -ncmoe 0 the 13.4 GB of experts on the GPU left no room for the cache
REM         (banks stayed at 0.00 MiB) and no room for a big ubatch compute buffer
REM         (ub 8192 collapsed to 91 t/s, ub 16384 never finished).
REM -b 16384 -ub 16384 : with -cmoe, prefill releases the banks, so a big ubatch fits.
REM         Measured at 16k: ub 2048 1447.9 t/s, 4096 2028.0, 8192 2509.6, 16384 2926.6.
REM --ctx-checkpoints 0 : the server otherwise builds 32 x 63 MiB context checkpoints per
REM         prompt (~2 GB of extra KV copies). Measured on a 16k prompt: 2733.1 t/s with
REM         checkpoints, 3188.4 t/s without (+16.7%).
REM --parallel 1 : single slot, multi-slot multiplies KV cache.
REM -ctk/-ctv q8_0 : quantized KV, -1.3% cost, context -42%.
REM --spec-type none : ngram x5 and draft-mtp all measured net negative.

"%QWEN4_BIN%" ^
  -m "%QWEN4_MODEL%" ^
  -ngl 99 -ncmoe 36 ^
  -c 131072 -ctk q8_0 -ctv q8_0 ^
  -b 16384 -ub 16384 ^
  --moe-cache-mib 8192 ^
  --spec-type none ^
  --ctx-checkpoints 0 ^
  --parallel 1 ^
  --jinja ^
  --host 127.0.0.1 --port 8081 ^
  %QWEN4_VISION_ARGS%

if errorlevel 1 pause
