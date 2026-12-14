# One-click launcher for the local Qwen3.8-Flash-Next server.
#
#   .\start-local.ps1            start (background), print the URL and the API key
#   .\start-local.ps1 -Stop      stop it
#   .\start-local.ps1 -Status    show the state without changing anything
#
# Configuration (the default that was benchmarked on this machine):
#   256k context, fp16 KV, all 48 expert layers page-locked via cudaMallocHost,
#   sparse I32 QSA attention (ub=16384), decode MoE cache auto-fit with a 4 GiB margin.
#   Measured (25k prompt, in-flight): commit 130.7 GB / 162.2, VRAM 27.3 GB / 32.6,
#   min free RAM 31.4 GB, prefill ~3.6k t/s, decode ~13.7 ms/token (72.9 t/s).
param(
  [switch]$Stop,
  [switch]$Status,
  [int]$Port = 8080,
  [string]$ApiKey = "",
  [int]$Ctx = 262144,
  [int]$Ub = 16384,
  [int]$CacheMiB = 8000,
  [int]$MarginMiB = 4096,
  [int]$PrivateLayers = 48,
  [int]$WaitSec = 240,
  [string]$Alias = "qwen38-flash-next",
  [switch]$DisableVision,
  [switch]$NoSchedShrink,
  [int]$ResidentMiB = 0,
  # threshold between the two paths: the new tokens that are allowed to miss the MoE cache.
  # below it the cache is kept and the batch is split into small ubatches that the cache serves
  # (the experts are mixed in the cache); above it the cache is unloaded and the experts are
  # streamed (the expert rotation of the prefill path). 0 = off, the shipped behaviour.
  [int]$MissThreshold = 16,
  [int]$CacheUbatch = 8,
  [int]$CacheMaxTokens = 128,
  # Thinking / reasoning effort.
  #   --reasoning on|off|auto : on/off controls whether the template opens the <think> block.
  #     on  -> the model thinks (the checkpoint template injects the effort instruction)
  #     off -> the template renders an empty <think></think> block, the model does not think
  #     auto -> same as on for this template (it supports enable_thinking)
  #   --reasoning-effort : the effort level passed to the template.
  #     The template of this checkpoint accepts ONLY xhigh (default), medium and low.
  #     'high' is mapped to xhigh by the template. Any other value (minimal, max, ...)
  #     makes the template raise a Jinja exception and every request fails with HTTP 500.
  [ValidateSet('on','off','auto')]
  [string]$Reasoning = 'on',
  [ValidateSet('default','low','medium','high','xhigh')]
  [string]$ReasoningEffort = 'default',
  [int]$ReasoningBudget = -1,
  # model file(s) to serve; empty = the production IQ3_XXS build.
  # a multi-file GGUF is passed as one comma separated string.
  [string]$Model = "",
  # short label of the running build, recorded in logs\current-run.txt so the
  # launcher panel can show which weights are actually loaded.
  [string]$Mode = "IQ3_XXS",
  # --- portable paths -------------------------------------------------------
  # The defaults below are the paths of the machine this was developed on.
  # Override them on another machine, or set the QWEN38_* environment
  # variables before calling the script.
  #   QWEN38_BIN        path of llama-server.exe
  #   QWEN38_WORKDIR    working directory (logs, api key, pid file)
  #   QWEN38_MODEL_ROOT root directory that holds the model checkpoints
  [string]$Bin = "",
  [string]$WorkDir = "",
  [string]$ModelRoot = ""
)
$ErrorActionPreference = 'Stop'

if (-not $Bin)       { $Bin       = if ($env:QWEN38_BIN)       { $env:QWEN38_BIN }       else { "C:\src\llama.cpp\build\bin\llama-server.exe" } }
if (-not $WorkDir)   { $WorkDir   = if ($env:QWEN38_WORKDIR)   { $env:QWEN38_WORKDIR }   else { "C:\src\qwen38" } }
if (-not $ModelRoot) { $ModelRoot = if ($env:QWEN38_MODEL_ROOT) { $env:QWEN38_MODEL_ROOT } else { "F:\models" } }

$bin       = $Bin
$defaultModel = "$ModelRoot\qwen38-fn-uncensored\IQ3_XXS\Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf"
if (-not $Model) { $Model = $defaultModel }
$mmproj    = "$ModelRoot\qwen38-fn-uncensored\mmproj-Qwen3.8-Flash-Next-BF16.gguf"
# the orcarouter uncensored build ships its own projector (F16); use it when it
# is present so the vision path matches the checkpoint that is actually served
$mmprojOrca = "$ModelRoot\qwen38-fn-uncensored-orca\mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"
if ($Model -like '*orca*' -and (Test-Path $mmprojOrca)) { $mmproj = $mmprojOrca }
$logDir    = "$WorkDir\logs"
$keyFile   = "$WorkDir\logs\api-key.txt"
$pidFile   = "$WorkDir\server.pid"
$logTag   = ""
if ($Model -ne $defaultModel) {
  $base = [System.IO.Path]::GetFileNameWithoutExtension($Model)
  $logTag = "-" + ($base -replace '[^A-Za-z0-9]+','_')
  if ($logTag.Length -gt 40) { $logTag = $logTag.Substring(0,40) }
}
$outF      = "$logDir\serve-8080$logTag.log"
$errF      = "$logDir\serve-8080$logTag.err"

function Get-ServerPid {
  if (Test-Path $pidFile) {
    $txt = (Get-Content $pidFile -Raw -ErrorAction SilentlyContinue).Trim()
    if ($txt -match '^\d+$') {
      $p = Get-Process -Id ([int]$txt) -ErrorAction SilentlyContinue
      if ($p -and $p.ProcessName -like '*llama*') { return [int]$txt }
    }
  }
  $p = Get-Process llama-server -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($p) { return $p.Id }
  return 0
}

function Get-SavedKey {
  if (Test-Path $keyFile) {
    $t = (Get-Content $keyFile -Raw -ErrorAction SilentlyContinue).Trim()
    if ($t) { return $t }
  }
  return ""
}

if ($Stop) {
  $pid_ = Get-ServerPid
  if ($pid_ -gt 0) {
    Stop-Process -Id $pid_ -Force -ErrorAction SilentlyContinue
    Write-Host "stopped llama-server (pid $pid_)"
  } else {
    Write-Host "no llama-server running"
  }
  Remove-Item $pidFile -ErrorAction SilentlyContinue
  Remove-Item "$logDir\current-run.txt" -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 3
  $os = Get-CimInstance Win32_OperatingSystem
  Write-Host ("commit {0:N1} GB / {1:N1} GB, free RAM {2:N1} GB" -f (($os.TotalVirtualMemorySize - $os.FreeVirtualMemory)/1MB), ($os.TotalVirtualMemorySize/1MB), ($os.FreePhysicalMemory/1MB))
  return
}

if ($Status) {
  $pid_ = Get-ServerPid
  $key  = Get-SavedKey
  Write-Host ("server  : {0}" -f $(if ($pid_ -gt 0) { "running (pid $pid_)" } else { "not running" }))
  Write-Host ("url    : http://127.0.0.1:$Port")
  Write-Host ("api key: {0}" -f $(if ($key) { $key } else { "(none yet)" }))
  if ($pid_ -gt 0) {
    try {
      $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
      Write-Host ("health : HTTP {0}" -f $h.StatusCode)
    } catch { Write-Host "health : not answering" }
  }
  return
}

# ---- start ------------------------------------------------------------------
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$existing = Get-ServerPid
if ($existing -gt 0) {
  Write-Host ("a llama-server is already running (pid $existing); stopping it first")
  Stop-Process -Id $existing -Force -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 3
}

# the API key: reuse the stored one so the address and the key stay stable across restarts
if (-not $ApiKey) { $ApiKey = Get-SavedKey }
if (-not $ApiKey) {
  $bytes = New-Object byte[] 24
  [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
  $ApiKey = "sk-local-" + ([System.BitConverter]::ToString($bytes) -replace '-','').Substring(0,32).ToLower()
}
Set-Content -Path $keyFile -Value $ApiKey -Encoding ascii -NoNewline

$env:LLAMA_MOE_PRIVATE_EXPERTS        = "$PrivateLayers"
# the margin no longer comes from an env var: LLAMA_MOE_CACHE_GROW_MARGIN_MIB is retired, pass --moe-cache-mib-margin
$env:LLAMA_MOE_CACHE_FETCH            = "1"
$env:LLAMA_MOE_CACHE_PIN              = "1"
$env:LLAMA_MOE_STREAM_UPLOAD          = "1"
$env:LLAMA_SCHED_SHRINK_AFTER_PREFILL = $(if ($NoSchedShrink) { "0" } else { "1" })
$env:LLAMA_GRAPH_CACHE                = "16"
$env:LLAMA_MOE_UPLOAD_MIN_TOKENS      = "256"
$env:LLAMA_MOE_RESIDENT               = "-1"
$env:LLAMA_MOE_RESIDENT_MIB           = "$ResidentMiB"
$env:LLAMA_MOE_MISS_THRESHOLD         = "$MissThreshold"
$env:LLAMA_MOE_CACHE_UBATCH           = "$CacheUbatch"
$env:LLAMA_MOE_CACHE_MAX_TOKENS       = "$CacheMaxTokens"

$a = @('-m', $Model,
       '-c', "$Ctx", '--port', "$Port", '--host', '127.0.0.1', '-np', '1',
       '--reasoning', $Reasoning, '--reasoning-effort', $ReasoningEffort,
       '--reasoning-budget', "$ReasoningBudget",
       '-ngl', '99', '--cpu-moe', '-lm', 'mmap',
       '--moe-cache-mib-max', "$CacheMiB", '--moe-cache-mib-margin', "$MarginMiB",
       '-ub', "$Ub", '-b', "$Ub",
       '-lv', '4', '-fit', 'off',
       '-a', $Alias,
       '--api-key', $ApiKey)

# Multimodal projector: without it the server rejects any request that carries an
# image with HTTP 500, even though the checkpoint ships a matching projector file.
# Costs ~1.1 GiB of VRAM and ~2.4 GB of commit; pass -DisableVision to drop it.
if (-not $DisableVision -and (Test-Path $mmproj)) {
  $a += @('--mmproj', $mmproj)
}

Remove-Item $outF, $errF -Force -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $bin -ArgumentList $a -WindowStyle Hidden -PassThru `
     -RedirectStandardOutput $outF -RedirectStandardError $errF
Set-Content -Path $pidFile -Value $p.Id -Encoding ascii -NoNewline

Write-Host ("llama-server starting (pid {0}), waiting for it to load the model ..." -f $p.Id)
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$ready = $false
while ($sw.Elapsed.TotalSeconds -lt $WaitSec) {
    if ($p.HasExited) {
        Write-Host "SERVER EXITED during startup:"
        Get-Content $errF -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ("  " + $_.Trim()) }
        exit 1
    }
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 500
}

if (-not $ready) {
    Write-Host ("TIMEOUT after {0:N0}s" -f $WaitSec)
    Get-Content $errF -Tail 12 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ("  " + $_.Trim()) }
    exit 1
}

$os = Get-CimInstance Win32_OperatingSystem
$vram = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join ''

# record what is running, so the launcher panel shows the loaded build
Set-Content -Path "$logDir\current-run.txt" -Encoding ascii -Value (
  "mode=$Mode" + [Environment]::NewLine +
  "model=$Model" + [Environment]::NewLine +
  "ctx=$Ctx" + [Environment]::NewLine +
  "reasoning=$Reasoning")
Write-Host ""
Write-Host "=============================================================="
Write-Host ("  READY in {0:N1}s" -f $sw.Elapsed.TotalSeconds)
Write-Host "=============================================================="
Write-Host ("  base url   : http://127.0.0.1:$Port")
Write-Host ("  api key    : $ApiKey")
Write-Host ("  endpoint   : http://127.0.0.1:$Port/v1/chat/completions")
Write-Host ("  model      : {0} (model id for /v1/chat/completions)" -f $Alias)
Write-Host ("  context    : $Ctx tokens, $PrivateLayers private expert layers, margin ${MarginMiB} MiB")
Write-Host ("  moe cache  : $CacheMiB MiB, miss threshold $MissThreshold (0 = off), cache path ubatch $CacheUbatch, max $CacheMaxTokens new tokens")
Write-Host ("  reasoning  : $Reasoning, effort $ReasoningEffort, budget $ReasoningBudget tokens")
Write-Host ("  gpu vram   : $vram MiB / 32607")
Write-Host ("  commit     : {0:N1} GB / {1:N1}   free RAM {2:N1} GB" -f (($os.TotalVirtualMemorySize - $os.FreeVirtualMemory)/1MB), ($os.TotalVirtualMemorySize/1MB), ($os.FreePhysicalMemory/1MB))
Write-Host ("  logs       : $errF")
Write-Host "=============================================================="
Write-Host ""
Write-Host "  test with:"
Write-Host ("    curl.exe -s http://127.0.0.1:$Port/v1/chat/completions -H `"Content-Type: application/json`" -H `"Authorization: Bearer $ApiKey`" -d '{`"model`":`"local`",`"messages`":[{`"role`":`"user`",`"content`":`"hello`"}],`"max_tokens`":64}'")
Write-Host ""
Write-Host "  stop with : .\start-local.ps1 -Stop"
