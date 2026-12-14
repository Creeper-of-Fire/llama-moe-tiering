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
REM R4F_SPEC_ARGS : extra speculative switches, empty means the llama.cpp defaults.
REM R4F_KV_ARGS : extra KV quantisation switches, empty means f16.
REM R4F_PLE_DIRECT : legacy knob, kept only so old scripts still run. The PLE table has one
REM                 path now (concurrent unbuffered direct read); =0 has no effect, it only logs a
REM                 WARN and the table is still read directly.
REM
REM NOTE: keep this file ASCII-only. cmd reads it with the OEM code page (936 here), and a
REM UTF-8 three-byte Chinese character splits into two bytes plus a stray trailing byte that
REM pairs with the 0x0A line ending -- the newline is swallowed and the next line is glued on,
REM so REM prefixes and set statements stop being parsed.
if not defined R4F_PRIVATE set "R4F_PRIVATE=31"
if not defined R4F_CTX     set "R4F_CTX=16384"
if not defined R4F_BATCH   set "R4F_BATCH=8192"
if not defined R4F_UB      set "R4F_UB=4096"
if not defined R4F_SPEC    set "R4F_SPEC=draft-mtp"
if not defined R4F_SPEC_ARGS set "R4F_SPEC_ARGS=--spec-draft-sampling probabilistic --spec-draft-p-min 0 --spec-draft-n-max 1"
if not defined R4F_KV_ARGS set "R4F_KV_ARGS="
if not defined R4F_PLE_DIRECT set "R4F_PLE_DIRECT=1"

set http_proxy=
set https_proxy=
set all_proxy=
set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=

if defined R4F_CUDA_DIR set "PATH=%R4F_CUDA_DIR%\bin;%R4F_CUDA_DIR%\bin\x64;%PATH%"

REM MoE cache hit-rate logging, every 240 lookups.
set LLAMA_MOE_CACHE_LOG=240

REM LLAMA_MOE_PRIVATE_EXPERTS = N keeps the experts of the first N layers page-locked in host
REM RAM (cudaMallocHost); >= 1000000 = all layers, and it mirrors -ncmoe. NOTE: the mmap era is
REM over -- the loader has no file-backed branch any more, so leaving this unset (or 0) no longer
REM keeps the experts mapped from the GGUF: they go to the pinned host buffer type as well. The
REM old "never really page-locked, uploads at 5..16 GB/s, GPU-side MoE cache lookup (init_fetch)
REM and mismatched hits detector off" outcome belonged to the removed mmap path, not to this
REM variable, and llama-model-loader.cpp:1343 no longer points at that code.
set LLAMA_MOE_PRIVATE_EXPERTS=%R4F_PRIVATE%

REM PLE n-gram table: always read with the concurrent unbuffered reader straight from the
REM GGUF -- the mmap fallback was removed, so there is nothing left to select. LLAMA_PLE_DIRECT_IO
REM is still exported for old scripts, but its value switches nothing: =0 only logs a WARN.
REM See the measured rationale further down. LLAMA_PLE_DIRECT_LOG=1 prints the per-gather
REM micro-timings (submit / collect split, unique row count, early-submit coverage).
set LLAMA_PLE_DIRECT_IO=%R4F_PLE_DIRECT%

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
REM         NOTE: those spec=draft-mtp numbers predate the draft switches below (they were
REM         measured with greedy + n_max 3). Re-sweep R4F_UB with speculation on before
REM         trusting the small-ubatch conclusion.
REM KV left at f16 : MEASURED. q8_0 costs 2.1% decode (91.96 vs 93.96 t/s, 12-request mean,
REM         everything else equal) and buys -42% context. At 16k the KV is only about 0.67 GiB,
REM         so quantising saves 0.29 GiB and costs 2.1% of decode -- a bad trade when decode is
REM         99% of the load. Set R4F_KV_ARGS="-ctk q8_0 -ctv q8_0" to compare.
REM --spec-type draft-mtp : MEASURED, not assumed. The model card advertises a native MTP
REM         k=2 head with an acceptance of about 2.0, and that number holds here (mean len
REM         1.99-2.14 over 12 real rewrite requests). It is a net loss only with llama.cpp's
REM         default draft settings, which are greedy sampling with n_max 3. 12-request decode
REM         mean, everything else equal:
REM           spec=none                                             109.43
REM           spec=draft-mtp, defaults (greedy, n_max 3)            93.96
REM           spec=draft-mtp, probabilistic + p-min 0 + n-max 1     118.48   <- shipped
REM         The draft head costs one forward per drafted token, and on this runtime every
REM         forward streams experts over PCIe. Drafting 1 token instead of 3, and sampling it
REM         probabilistically, is what makes the accepted tokens pay for that forward.
REM         MTP needs 0.25 GiB of page-locked memory for its draft context, which is what
REM         pushes ncmoe 32 over the 14.60 GiB wall.
REM R4F_PLE_DIRECT=1 : MEASURED, and since the mmap loading path was removed it is the only
REM         path left -- the mmap arm below is historical reference data measured BEFORE that
REM         removal, it can no longer be selected. The PLE table is 10.73 GiB; over mmap Windows
REM         kept about 5.2 GiB of its pages resident in the process working set.
REM         (Cache Bytes reads ~39 MiB and looks harmless, but it does not count mapped file
REM         pages -- the working set does.) On a 31 GB box that is 5.2 GiB of RAM you could
REM         spend on anything else. Direct read drops it to 0, at no measurable cost:
REM           mmap   : decode 118.32 t/s, TTFT 830.2 ms, 5.2 GiB resident
REM           direct : decode 118.19 t/s, TTFT 814.4 ms, 0 resident
REM         12 real requests, seed 20261213, paired: decode -0.13 t/s (CI -1.63..1.37, 5 of 11
REM         faster), TTFT -15.78 ms (CI -39.2..7.65, 5 of 11 faster) -- neither significant.
REM         Three things make it work. The file must not be mmapped at all: a single section
REM         on it serialises every OVERLAPPED read in the process, even reads of an unrelated
REM         file (measured 47.8 -> 92.4 us/read). Submit runs on a persistent thread pool --
REM         creating 4 threads per batch cost more than the reads (827 vs 87 ms on a 27k-row
REM         prefill). And decode and prefill take separate paths (read_decode / read_prefill),
REM         picked by n_tokens: 4 threads for a 16-row decode, 8 for verify and prefill.
REM         On a slower drive the trade gets worse in absolute terms -- the 18 us mmap gather
REM         of 16 rows becomes ~210 us of real disk reads, i.e. the decode cost scales with
REM         drive latency -- but submit is CPU-bound and fixed, so the pool saves the same
REM         255 ms on a slow drive too. No way back: R4F_PLE_DIRECT / LLAMA_PLE_DIRECT_IO=0
REM         only logs a WARN, the table is still read directly.
REM LLAMA_PLE_CACHE_MIB : page-level cache in front of that direct reader, default 0 = OFF (the
REM         table is then gathered row by row with the concurrent direct reader). MEASURED on this
REM         box (RTX 4080 SUPER + Predator GM7 NVMe) as a net loss: decode -0.99%, CI95
REM         [-1.49, -0.89], 12 of 12 samples slower; prefill and TTFT not significant. Decode is
REM         8.4 ms per token and PLE IO is only 0.21 ms of it, so the hit-rate upside is capped at
REM         2.5% and never pays for the bookkeeping (page lookup, slot allocation, clock eviction,
REM         mutex, 4032 B page copies instead of 72 B rows). On a slow disk (HDD / slow SATA /
REM         entry-level NVMe) that IO grows to milliseconds and the trade flips, so the knob stays:
REM         set LLAMA_PLE_CACHE_MIB=4096. Hit rate is roughly budget / table size (2 GiB -> 17%,
REM         4 GiB -> 35%, 8 GiB -> 70%). Prefill (n_tokens > 1) never uses the cache, by design.
REM -ncmoe 31 : MEASURED optimum. Page-locking caps at 14.60 GiB on a 31 GB box (WDDM to
REM         CUDA interop, about 47% of RAM), and the MTP draft context takes another 0.25 GiB
REM         of it when speculation is on. Swept over 12 real requests each, decode mean:
REM           28 -> 89.33   29 -> 90.22   30 -> 90.70   31 -> 93.96   32 -> hits the wall
REM         32 is not a lock failure: the trunk pins 14.40 GiB fine, then the draft context
REM         asks for 0.25 GiB more and cudaMallocHost gives up. 31 leaves 13.92 + 0.25 GiB.
REM --moe-cache-mib-max 8192 : HARD CAP on the MoE cache banks, not an initial size. The banks grow
REM         into the free VRAM after the first prompt and stop at min(free - margin, cap), so with
REM         the default 1536 MiB margin they land near 6.4 GiB on a 16 GB card and the cap is not
REM         reached here. 0 disables the cache. --moe-cache-mib is a deprecated alias (same field).
REM         The value does NOT need to be a multiple of a power of two: the slots are whole integers
REM         (measured 1.947 / 1.688 MiB each), so MiB granularity is enough and two neighbouring
REM         values can give the same slot count.
REM         The margin itself is --moe-cache-mib-margin (default 1536 MiB, 0 = no margin). The
REM         LLAMA_MOE_CACHE_GROW_MARGIN_MIB env is retired: it no longer drives the margin, it only
REM         logs a WARN.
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
  --moe-cache-mib-max 8192 ^
  --spec-type %R4F_SPEC% %R4F_SPEC_ARGS% ^
  --ctx-checkpoints 0 ^
  --parallel 1 ^
  --jinja ^
  --host 127.0.0.1 --port 8082

if errorlevel 1 pause
