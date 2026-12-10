# Measure TTFT against the local server and split it into:
#   - time to first SSE chunk  (~= prefill of the whole prompt)
#   - time to first real token (~= decode of the first token)
# The server returns per-request timings, which are used as the ground truth.
# NOTE: this file is kept ASCII-only. PowerShell 5.1 reads .ps1 files using the
# system code page, so UTF-8 Chinese in a script file turns into garbage.
$ErrorActionPreference = 'Stop'
$key = (Get-Content 'C:\src\qwen38\logs\api-key.txt' -Raw).Trim()
$url = 'http://127.0.0.1:8080/v1/chat/completions'

function Measure-TTFT {
  param([string]$Text, [string]$Tag, [int]$MaxTokens = 32)

  $payload = @{
    model = 'qwen38-flash-next'
    max_tokens = $MaxTokens
    temperature = 0
    stream = $true
    messages = @(@{ role = 'user'; content = $Text })
  }
  $json = ConvertTo-Json -InputObject $payload -Depth 10 -Compress
  $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)

  $req = [System.Net.HttpWebRequest]::Create($url)
  $req.Method = 'POST'
  $req.ContentType = 'application/json'
  $req.Headers.Add('Authorization', "Bearer $key")
  $req.ContentLength = $bytes.Length
  $req.Timeout = 600000
  $req.ReadWriteTimeout = 600000
  $s = $req.GetRequestStream()
  $s.Write($bytes, 0, $bytes.Length)
  $s.Close()

  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $resp = $req.GetResponse()
  $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
  $firstChunk = $null
  $firstToken = $null
  $last = $null
  while ($true) {
    $line = $reader.ReadLine()
    if ($null -eq $line) { break }
    if (-not $line.StartsWith('data:')) { continue }
    $pt = $line.Substring(5).Trim()
    if ($pt -eq '[DONE]') { break }
    if ($null -eq $firstChunk) { $firstChunk = $sw.ElapsedMilliseconds }
    try {
      $o = $pt | ConvertFrom-Json
      if ($o.choices.Count -gt 0) {
        $c = $o.choices[0].delta.content
        if ($c -and $null -eq $firstToken) { $firstToken = $sw.ElapsedMilliseconds }
        $last = $o
      }
    } catch { }
  }
  $total = $sw.ElapsedMilliseconds
  $reader.Close()
  $resp.Close()

  $t = $last.timings
  [pscustomobject]@{
    Case       = $Tag
    PromptTok  = if ($t) { $t.prompt_n } else { 0 }
    CachedN    = if ($t) { $t.cache_n } else { 0 }
    FirstChunk = $firstChunk
    FirstToken = $firstToken
    Total      = $total
    PromptMs   = if ($t) { [math]::Round($t.prompt_ms, 1) } else { 0 }
    MsPerTok   = if ($t) { [math]::Round($t.prompt_per_token_ms, 3) } else { 0 }
    PredMs     = if ($t) { [math]::Round($t.predicted_ms, 1) } else { 0 }
  }
}

$short = 'Explain what attention is, in one sentence.'
$mid = (1..2000 | ForEach-Object { 'Filler text used to measure prefill throughput.' }) -join "`n"
$long = Get-Content 'C:\src\qwen38\logs\prompt-25k-long.txt' -Raw -ErrorAction SilentlyContinue
if (-not $long) { $long = Get-Content 'C:\src\qwen38\prompt-25k-long.txt' -Raw }

$rows = @()
$rows += Measure-TTFT -Text $short -Tag 'short-1st'
$rows += Measure-TTFT -Text $short -Tag 'short-2nd'
$rows += Measure-TTFT -Text $mid   -Tag 'mid(~4k)'
$rows += Measure-TTFT -Text $long  -Tag 'long(25k)'
$rows += Measure-TTFT -Text $long  -Tag 'long-again'

$rows | Format-Table -AutoSize | Out-String
