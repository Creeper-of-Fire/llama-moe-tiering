# PLE n-gram look-ahead benchmark for Qwen4-35B-A3B (qwen4exp).
#
# Starts llama-server with the production switches of start-fork.bat, sends the same long
# prompt Rounds times with cache_prompt=false, and records the server-side prefill time of
# every round. Round 0 is cold (page cache, MoE cache banks not built) and is reported
# separately -- compare the hot rounds only.
#
#   .\ple-bench.ps1 -Tag PB1                          # look-ahead on
#   .\ple-bench.ps1 -Tag PB0 -Lookahead 0             # A/B: synchronous gather only
#   .\ple-bench.ps1 -Tag V1 -Verify -Log -Rounds 1    # both paths gathered and compared
#
# Environment switches of the patch (all inherited by the server):
#   LLAMA_PLE_LOOKAHEAD=0  no worker, every ubatch gathered synchronously (A/B baseline)
#   LLAMA_PLE_LOG=1        one line per ubatch: look-ahead hit or miss, with hit/miss counts
#   LLAMA_PLE_VERIFY=1     both paths gathered and compared element by element (slow, 2x)
#
# The look-ahead only fires when one decode() call holds more than one ubatch, i.e. -b > -ub.
# The production default of this machine is -b 16384 -ub 8192 (2 ubatches per call), so it
# does fire here; with -b == -ub it never would.
#
# NOTE: this file is kept ASCII-only. PowerShell 5.1 reads .ps1 files using the
# system code page, so UTF-8 Chinese in a script file turns into garbage.
param(
  [int]$Ctx = 131072,
  [int]$Target = 65535,
  [int]$NPred = 4,
  [int]$Rounds = 3,
  [string]$Tag = 'ple',
  [int]$BatchSize = 16384,
  [int]$Ub = 8192,
  [int]$Ncmoe = 36,
  [int]$CacheMiB = 8192,
  [int]$Port = 8081,
  [int]$WaitSec = 600,
  [int]$WarmupTokens = 0,
  [string]$Bin = '',
  [string]$Model = '',
  [string]$Ple = '',
  [string]$Mmproj = '',
  [string]$Corpus = '',
  [string]$WorkDir = '',
  [ValidateSet('inherit','0','1')]
  [string]$Lookahead = 'inherit',
  [switch]$Verify,
  [switch]$Log,
  [switch]$KeepServer
)
$ErrorActionPreference = 'Stop'

# repo root = two levels up from qwen4-35b-a3b/runtime/
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = (Resolve-Path (Join-Path $here '..\..')).Path

if (-not $Bin)     { $Bin     = if ($env:QWEN4_BIN) { $env:QWEN4_BIN } else { Join-Path $repo 'llama.cpp\build\bin\llama-server.exe' } }
if (-not $Model)   { $Model   = $env:QWEN4_MODEL }
if (-not $Ple)     { $Ple     = $env:QWEN4_PLE }
if (-not $Mmproj)  { $Mmproj  = $env:QWEN4_MMPROJ }
if (-not $Corpus)  { $Corpus  = Join-Path $repo 'qwen38\prompts\prompt-real.txt' }
if (-not $WorkDir) { $WorkDir = Join-Path $repo 'qwen4-35b-a3b' }

if (-not $Model)              { throw 'QWEN4_MODEL is not set (path of the FIRST gguf split)' }
if (-not (Test-Path $Bin))    { throw "llama-server not found: $Bin" }
if (-not (Test-Path $Model))  { throw "model not found: $Model" }
if (-not (Test-Path $Corpus)) { throw "corpus not found: $Corpus" }
if ($Target + $NPred + 8 -gt $Ctx) { throw "Target($Target) + NPred($NPred) exceeds Ctx($Ctx)" }

$logDir = Join-Path $WorkDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$outF  = Join-Path $logDir "b-$Tag.log"
$errF  = Join-Path $logDir "b-$Tag.err"
$jsonF = Join-Path $logDir "b-$Tag.json"

# the binary must be newer than the patch, otherwise the old code is measured
$pleHdr = Join-Path $repo 'llama.cpp\src\llama-ple.h'
if (Test-Path $pleHdr) {
  if ((Get-Item $Bin).LastWriteTime -lt (Get-Item $pleHdr).LastWriteTime) {
    Write-Host '[WARN] llama-server.exe is older than src/llama-ple.h -- this binary does NOT contain the look-ahead. Rebuild first.'
  }
}

# ---- environment inherited by the server -------------------------------------
$env:CUDA_VISIBLE_DEVICES = '0'
$cudaDir = if ($env:QWEN4_CUDA_DIR) { $env:QWEN4_CUDA_DIR } else { $env:CUDA_PATH }
if ($cudaDir) { $env:PATH = "$cudaDir\bin;$cudaDir\bin\x64;$env:PATH" }

# same MoE cache switches as start-fork.bat
$env:LLAMA_MOE_PRIVATE_EXPERTS = "$Ncmoe"
$env:LLAMA_MOE_CACHE_LOG       = '240'

if ($Lookahead -ne 'inherit') { $env:LLAMA_PLE_LOOKAHEAD = $Lookahead }
if ($Verify) { $env:LLAMA_PLE_VERIFY = '1' }
if ($Log)    { $env:LLAMA_PLE_LOG    = '1' }

# ---- same switches as start-fork.bat, with -b / -ub / -c overridable ----------
$a = @('-m', $Model)
if ($Ple -and (Test-Path $Ple)) {
  $a += @('--ple', $Ple)
} else {
  Write-Host '[WARN] no PLE table given: the model has no per-layer embedding table, the look-ahead never runs'
}
$a += @('-ngl','99','-ncmoe',"$Ncmoe",
        '-c',"$Ctx",'-ctk','q8_0','-ctv','q8_0',
        '-b',"$BatchSize",'-ub',"$Ub",
        '--moe-cache-mib-max',"$CacheMiB",
        '--spec-type','none','--ctx-checkpoints','0','--parallel','1',
        '--jinja','--host','127.0.0.1','--port',"$Port")
if ($Mmproj -and (Test-Path $Mmproj)) { $a += @('--mmproj', $Mmproj, '--no-mmproj-offload') }

# only the process holding our own port is stopped; a llama-server on another port is left alone
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($listener) {
  $op = Get-Process -Id $listener.OwningProcess -ErrorAction SilentlyContinue
  if ($op) {
    Write-Host "port $Port is in use by $($op.ProcessName) (pid $($op.Id)); stopping it"
    Stop-Process -Id $op.Id -Force
    Start-Sleep -Seconds 3
  }
}

function Invoke-Server {
  param([string]$Path, [string]$Body, [int]$TimeoutSec = 3600)
  $bytes = [System.Text.Encoding]::UTF8.GetBytes($Body)
  $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$Port$Path")
  $req.Method = 'POST'
  $req.ContentType = 'application/json'
  $req.ContentLength = $bytes.Length
  $req.Timeout = $TimeoutSec * 1000
  $req.ReadWriteTimeout = $TimeoutSec * 1000
  $req.Proxy = $null
  $s = $req.GetRequestStream()
  $s.Write($bytes, 0, $bytes.Length)
  $s.Close()
  $resp = $req.GetResponse()
  $reader = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
  $text = $reader.ReadToEnd()
  $reader.Close()
  $resp.Close()
  return ($text | ConvertFrom-Json)
}

function Get-TokenCount {
  param([string]$Text)
  $body = @{ content = $Text; add_special = $false } | ConvertTo-Json -Depth 5 -Compress
  return @( (Invoke-Server -Path '/tokenize' -Body $body).tokens ).Count
}

function Invoke-Completion {
  param([string]$Text, [int]$Predict)
  $body = @{ prompt = $Text; n_predict = $Predict; temperature = 0; cache_prompt = $false; stream = $false } |
          ConvertTo-Json -Depth 5 -Compress
  $sw2 = [System.Diagnostics.Stopwatch]::StartNew()
  $r = Invoke-Server -Path '/completion' -Body $body
  $sw2.Stop()
  $t = $r.timings
  return [pscustomobject]@{
    PromptN = [int]$t.prompt_n
    PromptMs = [math]::Round($t.prompt_ms, 1)
    PromptTps = if ($t.prompt_ms -gt 0) { [math]::Round($t.prompt_n / ($t.prompt_ms / 1000.0), 1) } else { 0 }
    CacheN = [int]$t.cache_n
    PredN = [int]$t.predicted_n
    PredMs = [math]::Round($t.predicted_ms, 1)
    WallMs = $sw2.ElapsedMilliseconds
  }
}

Remove-Item $outF, $errF -Force -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $Bin -ArgumentList $a -WindowStyle Hidden -PassThru `
     -RedirectStandardOutput $outF -RedirectStandardError $errF
Write-Host "llama-server starting (pid $($p.Id)), -b $BatchSize -ub $Ub -c $Ctx, waiting for /health ..."

$rows = @()
$promptN = 0
try {
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $ready = $false
  while ($sw.Elapsed.TotalSeconds -lt $WaitSec) {
    if ($p.HasExited) {
      Write-Host 'SERVER EXITED during startup:'
      Get-Content $errF -Tail 20 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ("  " + $_.Trim()) }
      throw 'server failed to start'
    }
    try {
      $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 3 -UseBasicParsing -ErrorAction Stop
      if ($h.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 500
  }
  if (-not $ready) {
    Get-Content $errF -Tail 20 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ("  " + $_.Trim()) }
    throw "TIMEOUT after $WaitSec s"
  }
  Write-Host ("READY in {0:N1}s" -f $sw.Elapsed.TotalSeconds)

  # ---- build a prompt of about Target tokens from the corpus ------------------
  $corpusText = Get-Content $Corpus -Raw
  $baseN = Get-TokenCount -Text $corpusText
  if ($baseN -lt 1) { throw 'tokenize returned no tokens' }
  $reps = [int][math]::Ceiling($Target / $baseN)
  $prompt = $corpusText * $reps
  $promptN = Get-TokenCount -Text $prompt
  if ($promptN + $NPred + 8 -gt $Ctx) {
    throw "prompt is $promptN tokens, too long for Ctx=$Ctx -- lower -Target"
  }
  Write-Host ("corpus {0} tokens x {1} = {2} tokens" -f $baseN, $reps, $promptN)

  if ($WarmupTokens -gt 0) {
    $wuReps = [int][math]::Ceiling($WarmupTokens / $baseN)
    $wu = Invoke-Completion -Text ($corpusText * $wuReps) -Predict 1
    Write-Host ("warmup: {0} tokens, {1} ms" -f $wu.PromptN, $wu.PromptMs)
  }

  for ($i = 0; $i -lt $Rounds; $i++) {
    $r = Invoke-Completion -Text $prompt -Predict $NPred
    $rows += [pscustomobject]@{ Round = $i; PromptN = $r.PromptN; PromptMs = $r.PromptMs; PromptTps = $r.PromptTps; CacheN = $r.CacheN; PredN = $r.PredN; PredMs = $r.PredMs; WallMs = $r.WallMs }
    Write-Host ("round {0}: prefill {1} ms ({2} t/s), n={3}, cache_n={4}" -f $i, $r.PromptMs, $r.PromptTps, $r.PromptN, $r.CacheN)
  }
} finally {
  # never leave a server holding VRAM behind, whatever went wrong above
  if (-not $KeepServer) {
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
  }
}

$hot = @($rows | Where-Object { $_.Round -gt 0 })
$hotMean = if ($hot.Count -gt 0) { [math]::Round((($hot | Measure-Object PromptMs -Average).Average), 1) } else { 0 }

$result = [ordered]@{
  tag    = $Tag
  when   = (Get-Date).ToString('s')
  params = [ordered]@{ ctx = $Ctx; target = $Target; npred = $NPred; rounds = $Rounds; batch = $BatchSize; ub = $Ub; ncmoe = $Ncmoe; cache_mib = $CacheMiB; port = $Port }
  ple_env = [ordered]@{ lookahead = $env:LLAMA_PLE_LOOKAHEAD; verify = $env:LLAMA_PLE_VERIFY; log = $env:LLAMA_PLE_LOG }
  prompt_tokens = $promptN
  cold_prompt_ms = if ($rows.Count -gt 0) { $rows[0].PromptMs } else { 0 }
  hot_mean_prompt_ms = $hotMean
  rounds = $rows
  stderr = $errF
}
$result | ConvertTo-Json -Depth 8 | Set-Content -Path $jsonF -Encoding UTF8

Write-Host ''
Write-Host '=============================================================='
$rows | Format-Table -AutoSize | Out-String | Write-Host
if ($rows.Count -gt 0) { Write-Host ("cold round 0 : {0} ms" -f $rows[0].PromptMs) }
if ($hot.Count -gt 0) { Write-Host ("hot mean (r1..r{0}) : {1} ms" -f ($Rounds - 1), $hotMean) }
Write-Host ("json  : {0}" -f $jsonF)
Write-Host ("stderr: {0}" -f $errF)

$pleLines = @(Select-String -Path $errF -Pattern 'ple-path|ple-verify' -ErrorAction SilentlyContinue)
if ($pleLines.Count -gt 0) {
  Write-Host ''
  Write-Host ("ple lines in stderr: {0}" -f $pleLines.Count)
  $pleLines | Select-Object -Last 4 | ForEach-Object { Write-Host ("  " + $_.Line.Trim()) }
}
Write-Host '=============================================================='