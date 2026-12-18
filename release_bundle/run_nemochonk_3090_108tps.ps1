<#
.SYNOPSIS
One-command single-RTX-3090 (24 GB) launcher for NemoChonk-Nano-95B-A7B-Preview
using the verified Arm E++ stack (107.92 tok/s median / 108.26 tok/s replicate max on 4k/128,
99.41 tok/s short-prompt warm median, 21.88 GiB / 22,404 MiB peak dedicated VRAM).

.EXAMPLE
.\run_nemochonk_3090_108tps.ps1 -BinDir ".\bin" -ModelPath "E:\models\nemochonk-nano\q8_trunk_mxfp4\NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf" -DraftPath "E:\models\nemochonk-nano\mtp_quant\mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf"
#>
param(
    [Parameter(Mandatory = $true)][string]$BinDir,
    [Parameter(Mandatory = $true)][string]$ModelPath,
    [string]$DraftPath = "",
    [int]$CacheMiB = 12447,
    [int]$CtxSize = 16384,
    [int]$Port = 8080,
    [int]$FillCtas = 4,
    [switch]$Jinja,
    [switch]$DemoStream20s
)

$ErrorActionPreference = "Stop"
$serverExe = Join-Path $BinDir "llama-server.exe"
if (-not (Test-Path $serverExe)) { throw "Missing llama-server.exe in $BinDir" }
if (-not (Test-Path $ModelPath)) { throw "Missing model GGUF: $ModelPath" }

$env:CUDA_VISIBLE_DEVICES = "0"
$env:LLAMA_NEMOCHONK_GDP3 = "compact"
$env:LLAMA_NEMOCHONK_MOE_PREFETCH = "1"
$env:LLAMA_MOE_CACHE_STATS = "1"
$env:LLAMA_MOE_CACHE_FILL_CTAS = "$FillCtas"
$env:LLAMA_MMVQ_MXFP4_REUSE = "0"
$env:LLAMA_DRAFT_GPU_ARGMAX = "1"
$env:LLAMA_MOE_CACHE_BORROW = "0"

$argsList = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-ngl", "all",
    "-fit", "off",
    "-fa", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-c", "$CtxSize",
    "-np", "1",
    "--no-warmup",
    "-cmoe",
    "-lm", "none",
    "-t", "16",
    "-tb", "16",
    "-ub", "512",
    "-b", "512",
    "--moe-cache-mib", "$CacheMiB",
    "--moe-cache-cpu-share", "0.00"
)
if ($Jinja -or $DemoStream20s) {
    $argsList += "--jinja"
}

if ($DraftPath -ne "") {
    if (-not (Test-Path $DraftPath)) { throw "Missing draft GGUF: $DraftPath" }
    $argsList += @(
        "--spec-type", "draft-mtp",
        "--spec-draft-model", $DraftPath,
        "--spec-draft-n-max", "2",
        "--spec-draft-sampling", "greedy",
        "--spec-draft-ngl", "all",
        "--spec-draft-n-ubatch", "64"
    )
}

Write-Host "Starting NemoChonk-Nano-95B Arm E++ on RTX 3090 (port $Port, cache ${CacheMiB} MiB, CTA=${FillCtas})..."
if (-not $DemoStream20s) {
    & $serverExe @argsList
    exit $LASTEXITCODE
}

$proc = Start-Process -FilePath $serverExe -ArgumentList $argsList -PassThru -NoNewWindow
try {
    for ($i = 0; $i -lt 180; $i++) {
        if ($proc.HasExited) { throw "Server exited early ($($proc.ExitCode))" }
        try {
            $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2
            if ($h.StatusCode -eq 200) { break }
        } catch {}
        Start-Sleep -Seconds 1
    }
    Write-Host "`n=== LIVE SINGLE RTX 3090 STREAM (NemoChonk-Nano-95B Q8_0-MXFP4, Arm E++) ===`n"
    $body = @{
        model = "nemochonk-nano-95b"
        messages = @(
            @{ role = "user"; content = "Write a clean, constant-memory Python streaming parser for large JSONL security audit logs that flags CVE-to-CWE anomalies and prints a summary table. Include unit tests." }
        )
        temperature = 0
        seed = 35028
        max_tokens = 1200
        stream = $true
        reasoning_effort = "low"
    } | ConvertTo-Json -Depth 6

    $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$Port/v1/chat/completions")
    $req.Method = "POST"
    $req.ContentType = "application/json"
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $req.ContentLength = $bytes.Length
    $s = $req.GetRequestStream()
    $s.Write($bytes, 0, $bytes.Length)
    $s.Close()

    $t0 = Get-Date
    $chunkCount = 0
    $resp = $req.GetResponse()
    $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
    while (-not $reader.EndOfStream) {
        $line = $reader.ReadLine()
        if ($line.StartsWith("data: ") -and $line -ne "data: [DONE]") {
            $obj = $line.Substring(6) | ConvertFrom-Json
            $delta = $obj.choices[0].delta
            if ($delta.content) {
                Write-Host -NoNewline $delta.content
                $chunkCount++
            } elseif ($delta.reasoning_content) {
                Write-Host -NoNewline $delta.reasoning_content
                $chunkCount++
            }
        }
    }
    $dt = ((Get-Date) - $t0).TotalSeconds
    Write-Host ("`n`n=== Stream complete: {0} SSE chunks in {1:N2}s ({2:N1} chunks/s) ===" -f $chunkCount, $dt, ($chunkCount / [Math]::Max($dt, 0.01)))
} finally {
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
}
