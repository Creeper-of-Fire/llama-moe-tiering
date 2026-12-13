@echo off
REM rewrite4-flash entry point.
REM
REM The launcher itself lives with the model, next to the other model directories:
REM   rewrite4-flash\runtime\start-fork.bat
REM
REM It reads these from the environment:
REM   R4F_MODEL     the GGUF (required, not in the repo)
REM   R4F_CUDA_DIR  CUDA toolkit root (defaults to D:\ML\cuda-13.5)
REM   R4F_BIN       llama-server.exe (defaults to this repo's build output)
REM
REM Every tunable can be overridden from here:
REM   R4F_PRIVATE  R4F_CTX  R4F_BATCH  R4F_UB  R4F_SPEC  R4F_KV_ARGS
REM The measured rationale for each default is in the comments of start-fork.bat.
REM
REM   set R4F_MODEL=X:\path\to\rewrite4-flash-v18-Q4_K_M.gguf
REM   start-rewrite4-flash.bat

call "%~dp0rewrite4-flash\runtime\start-fork.bat" %*
