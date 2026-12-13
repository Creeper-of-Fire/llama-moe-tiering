@echo off
title rewrite4-flash fork cmoe
cd /d "%~dp0"

REM ---- deploy-time paths ----
REM R4F_CUDA_DIR : CUDA Toolkit root. Defaults to the local CUDA 13.5.79 toolchain.
REM R4F_BIN      : llama-server.exe. Defaults to this repo's build output.
REM R4F_MODEL    : the GGUF (-m). NOT in the repo -- you MUST set it.
REM                 rewrite4-flash-early-q4km ships one file with the 20.5B PLE table (IQ4_NL)
REM                 and the nextn MTP head already embedded, so there is no --ple shard to mount.

REM The CUDA default is hard-coded on purpose. The machine-level CUDA_PATH is unset, and
REM the v13.5 tree under Program Files has been stripped down to extras/ + version.json, so the
REM two CUDA bin entries still sitting in PATH are dead paths. D:\ML\cuda-13.5 is the whole
REM toolchain: bin\nvcc.exe (13.5.79) plus bin\x64 with the cudart / cublas / cublasLt / nvrtc
REM DLLs that ggml-cuda.dll links against. Point this elsewhere if you move the toolkit.
if not defined R4F_CUDA_DIR set "R4F_CUDA_DIR=D:\ML\cuda-13.5"
if not defined R4F_BIN      set "R4F_BIN=%~dp0..\..\llama.cpp\build\bin\llama-server.exe"
if not defined R4F_MODEL    set "R4F_MODEL=X:\path\to\rewrite4-flash-early-Q4_K_M.gguf"

if not exist "%R4F_MODEL%" (
    echo [ERROR] model not found at "%R4F_MODEL%".
    echo         Set R4F_MODEL to your rewrite4-flash GGUF.
    exit /b 1
)

if not exist "%R4F_BIN%" (
    echo [ERROR] llama-server.exe not found at "%R4F_BIN%".
    echo         Build it first -- see README, or set R4F_BIN.
    exit /b 1
)

if not exist "%R4F_CUDA_DIR%\bin\nvcc.exe" (
    echo [ERROR] CUDA Toolkit not found at "%R4F_CUDA_DIR%".
    echo         ggml-cuda.dll needs bin\x64\cudart64_13.dll and friends from that root.
    echo         Set R4F_CUDA_DIR to a full CUDA install.
    exit /b 1
)

set CUDA_VISIBLE_DEVICES=0

REM ---- tunables: override from the environment, the bench sweeps these ----
REM R4F_PRIVATE : layers of experts page-locked in host RAM, also passed as -ncmoe.
REM R4F_CTX     : context size. Real rewrite traffic peaks near 10k tokens.
REM R4F_BATCH   : logical batch.
REM R4F_UB      : physical batch (ubatch).
REM R4F_SPEC    : speculative decoding type, none / draft-mtp.
REM R4F_KV_ARGS : extra KV quantisation switches, empty means f16.
REM
REM NOTE: keep this file ASCII-only. cmd reads it with the OEM code page (936 here), and a
REM UTF-8 three-byte Chinese character splits into two bytes plus a stray trailing byte that
REM pairs with the 0x0A line ending -- the newline is swallowed and the next line is glued on,
REM so REM prefixes and set statements stop being parsed.
if not defined R4F_PRIVATE set "R4F_PRIVATE=31"
if not defined R4F_CTX     set "R4F_CTX=16384"
if not defined R4F_BATCH   set "R4F_BATCH=8192"
if not defined R4F_UB      set "R4F_UB=4096"
if not defined R4F_SPEC    set "R4F_SPEC=none"
if not defined R4F_KV_ARGS set "R4F_KV_ARGS="

set http_proxy=
set https_proxy=
set all_proxy=
set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=

if defined R4F_CUDA_DIR set "PATH=%R4F_CUDA_DIR%\bin;%R4F_CUDA_DIR%\bin\x64;%PATH%"

REM MoE cache hit-rate logging, every 240 lookups.
set LLAMA_MOE_CACHE_LOG=240

REM LLAMA_MOE_PRIVATE_EXPERTS >= 1000000 = all layers. Without it the loader keeps the experts
REM mmap'd from the GGUF file (llama-model-loader.cpp:1343), so they are never really page-locked
REM and the uploads run at 5..16 GB/s instead of the full PCIe bandwidth. It also disables the
REM GPU-side MoE cache lookup (init_fetch) and with it the "mismatched hits" detector.
set LLAMA_MOE_PRIVATE_EXPERTS=%R4F_PRIVATE%

REM Sampling lives in the client, not here. The model card is emphatic that top_p / top_k are
REM what trigger the occasional grammar faults on this base: send temperature 0.90, min_p 0.08,
REM top_p 1.0, top_k -1, repetition_penalty 1.0. rewrite3/config.json currently sends
REM top_p 0.95 + repetition_penalty 1.05, which is exactly what the card warns against.

REM ---- why these values: rewrite-v18 real-traffic profile (val.jsonl, 1145 rows) ----
REM prompt (instruction+input) median 1605 chars / p90 2683 / max 3970
REM output (cot+target)        median 6347 chars / p90 8355 / max 10884
REM At ~1.5 chars/token: prompt 1.1k-2.7k tokens, output 4.2k-7.3k tokens, output/input ~3.5:1.
REM Peak total context is about 10k tokens (the model card evaluates at 14336, same ballpark).
REM Decode is 99% of the wall clock and prefill 1% -- the opposite of the 4k-128k prompt plus
REM 512-token-output profile that bench/ has been using.
REM
REM -c 16384 : 1.6x headroom over the 10k peak. q8_0 KV costs 3.02 GiB at 128k but only
REM         0.38 GiB at 16k, and everything saved goes to resident experts and the MoE cache.
REM -b 8192 -ub 4096 : MEASURED. A 1.1k-2.7k prompt fits in one ubatch, and the compute buffer
REM         scales with ubatch x hidden size, so 4096 saves about 1.1 GiB over 8192.
REM         12-request decode mean, spec=none: ub 2048 -> 106.59, ub 4096 -> 109.29. With
REM         spec=draft-mtp: 2048 -> 94.72, 4096 -> 93.96, 8192 -> 92.51, so the small ubatch
REM         only wins while speculation is on. 4096 is the better value for the shipped config.
REM         Look-ahead only fires when one decode() holds two or more ubatches, and a real
REM         prompt never fills even one, so it would not fire anyway. -b stays above -ub only
REM         so that a long chapter (prompt 4k-8k) can still trigger it.
REM KV left at f16 : MEASURED. q8_0 costs 2.1% decode (91.96 vs 93.96 t/s, 12-request mean,
REM         everything else equal) and buys -42% context. At 16k the KV is only about 0.67 GiB,
REM         so quantising saves 0.29 GiB and costs 2.1% of decode -- a bad trade when decode is
REM         99% of the load. Set R4F_KV_ARGS="-ctk q8_0 -ctv q8_0" to compare.
REM --spec-type none : MEASURED, not assumed. The model card advertises a native MTP k=2 head
REM         with an acceptance of about 2.0, and that number holds here (mean len 1.99-2.14 over
REM         12 real rewrite requests). It is still a net loss on this runtime: with 31 expert
REM         layers pinned and the rest streaming over PCIe, the draft head's own forward costs
REM         more than the speculation saves. 12-request decode mean, everything else equal:
REM         draft-mtp 93.96 t/s vs none 109.29 t/s, i.e. +16.3% for turning it OFF.
REM         MTP also needs 0.25 GiB of page-locked memory for its draft context, which is what
REM         pushes ncmoe 32 over the 14.60 GiB wall.
REM -ncmoe 31 : MEASURED optimum. Page-locking caps at 14.60 GiB on a 31 GB box (WDDM to
REM         CUDA interop, about 47% of RAM), and the MTP draft context takes another 0.25 GiB
REM         of it when speculation is on. Swept over 12 real requests each, decode mean:
REM           28 -> 89.33   29 -> 90.22   30 -> 90.70   31 -> 93.96   32 -> hits the wall
REM         32 is not a lock failure: the trunk pins 14.40 GiB fine, then the draft context
REM         asks for 0.25 GiB more and cudaMallocHost gives up. 31 leaves 13.92 + 0.25 GiB.
REM --ctx-checkpoints 0 : otherwise every prompt builds 32 x 63 MiB of KV copies (~2 GB).
REM         Measured on a 16k prompt: 2733.1 to 3188.4 t/s (+16.7%).
REM --parallel 1 : single slot, multi-slot splits the KV cache and squeezes the experts.
REM --port 8082 : 8080 is rewrite3, 8081 is the qwen4-35b-a3b launcher.
REM
REM All of the above is what looks right on paper, not measured. Sweep R4F_UB / R4F_SPEC /
REM R4F_PRIVATE / R4F_KV_ARGS with bench/scripts/run_bench_realload.py before trusting it.

"%R4F_BIN%" ^
  -m "%R4F_MODEL%" ^
  -ngl 99 -ncmoe %R4F_PRIVATE% ^
  -c %R4F_CTX% %R4F_KV_ARGS% ^
  -b %R4F_BATCH% -ub %R4F_UB% ^
  --moe-cache-mib 8192 ^
  --spec-type %R4F_SPEC% ^
  --ctx-checkpoints 0 ^
  --parallel 1 ^
  --jinja ^
  --host 127.0.0.1 --port 8082

if errorlevel 1 pause
