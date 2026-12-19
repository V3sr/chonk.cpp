<#
.SYNOPSIS
1-line public installer for chonk.cpp prebuilt Windows binaries (CUDA or Vulkan).
.EXAMPLE
irm https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.ps1 | iex
#>
param(
    [ValidateSet("auto", "cuda", "vulkan")][string]$Backend = "auto",
    [string]$Version = "latest",
    [string]$InstallDir = "",
    [string]$Repo = "V3sr/chonk.cpp",
    [double]$VramGib = 0,
    [switch]$DryRun,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Host @"
Usage: install.ps1 [options]

Options:
  -Backend auto|cuda|vulkan   Force backend or auto-detect GPU (default: auto)
  -Version TAG                Release tag or 'latest' (default: latest)
  -InstallDir PATH            Install directory (default: %LOCALAPPDATA%\chonk)
  -Repo OWNER/REPO            GitHub repository (default: V3sr/chonk.cpp)
  -VramGib GIB                Optional VRAM override in GiB
  -DryRun                     Show resolved URLs, backend, and commands without downloading
  -Help                       Show help
"@
    exit 0
}

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    if ($env:LOCALAPPDATA) {
        $InstallDir = Join-Path $env:LOCALAPPDATA "chonk"
    } else {
        $InstallDir = Join-Path $HOME "AppData\Local\chonk"
    }
}

$installMarker = ".chonk-install"

# The install dir is wiped on (re)install, so refuse a drive root, the user
# profile or one of its parents, a file, or a non-empty folder that is not a
# chonk install (marker file, or chonk_launch.py + bin\llama-server.exe from
# installs made before the marker existed).
function Assert-ChonkInstallDir([string]$Dir) {
    if ([string]::IsNullOrWhiteSpace($Dir)) { throw "Install dir is empty." }
    $full = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dir)
    $full = [System.IO.Path]::GetFullPath($full).TrimEnd('\', '/')
    $root = [System.IO.Path]::GetPathRoot($full + '\').TrimEnd('\', '/')
    $homes = @($HOME, $env:USERPROFILE) | Where-Object { $_ } | ForEach-Object { [System.IO.Path]::GetFullPath($_).TrimEnd('\', '/') }
    if ($full -eq "" -or $full -ieq $root) {
        throw "Refusing to use '$Dir' as install dir: it is a drive root."
    }
    foreach ($h in $homes) {
        if ($h -ieq $full -or $h.StartsWith($full + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to use '$Dir' as install dir: it is your user profile folder (or a parent of it)."
        }
    }
    if (Test-Path -LiteralPath $full -PathType Leaf) {
        throw "Install dir '$Dir' exists and is not a directory."
    }
    if (Test-Path -LiteralPath $full -PathType Container) {
        $hasItems = @(Get-ChildItem -LiteralPath $full -Force -ErrorAction SilentlyContinue | Select-Object -First 1).Count -gt 0
        $hasLauncher = (Test-Path -LiteralPath (Join-Path $full "chonk_launch.py")) -and (Test-Path -LiteralPath (Join-Path $full "bin\llama-server.exe"))
        $isChonk = (Test-Path -LiteralPath (Join-Path $full $installMarker)) -or $hasLauncher
        if ($hasItems -and -not $isChonk) {
            throw "Install dir '$Dir' is not empty and does not look like a chonk install; refusing to delete it. Pick another -InstallDir or remove it yourself."
        }
    }
}

Assert-ChonkInstallDir $InstallDir

$effBackend = $Backend.ToLowerInvariant()
$gpuName = "unknown"
$detectedVramGib = $VramGib

if ($effBackend -eq "vulkan") {
    $gpuName = "Vulkan GPU"
    if ($detectedVramGib -le 0) { $detectedVramGib = 12.0 }
} elseif ($DryRun) {
    if ($effBackend -eq "auto") { $effBackend = "cuda" }
    $gpuName = "DryRun-GPU ($effBackend)"
    if ($detectedVramGib -le 0) { $detectedVramGib = 24.0 }
} else {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $smiOut = & $smi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $smiOut) {
            $firstLine = ($smiOut | Select-Object -First 1).ToString()
            $parts = $firstLine.Split(",")
            if ($parts.Count -ge 2) {
                $gpuName = $parts[0].Trim()
                $mib = 0.0
                if ($detectedVramGib -le 0 -and [double]::TryParse($parts[1].Trim(), [ref]$mib)) {
                    $detectedVramGib = [Math]::Round($mib / 1024.0, 1)
                }
                $effBackend = "cuda"
            }
        }
    }
    if ($effBackend -eq "auto") {
        $adapters = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue
        foreach ($ad in $adapters) {
            if ($ad.Name -match "AMD|Radeon|Intel|Arc") {
                $effBackend = "vulkan"
                $gpuName = $ad.Name
                if ($detectedVramGib -le 0) { $detectedVramGib = 12.0 }
                break
            }
        }
    }
    if ($effBackend -eq "auto") {
        throw "Could not detect NVIDIA CUDA (nvidia-smi) or AMD/Intel Vulkan GPU. Re-run with -Backend cuda or -Backend vulkan."
    }
    if ($detectedVramGib -le 0) { $detectedVramGib = 24.0 }
}

if ($Version -eq "latest") {
    $downloadBase = "https://github.com/$Repo/releases/latest/download"
} else {
    $downloadBase = "https://github.com/$Repo/releases/download/$Version"
}

$sumsUrl = "$downloadBase/SHA256SUMS.txt"
$targetSuffix = "windows-x64-$effBackend.zip"
$shimBinDir = Join-Path $InstallDir "bin"
$shimCmdPath = Join-Path $shimBinDir "chonk.cmd"

if ($DryRun) {
    Write-Host "[dry-run] repo=$Repo version=$Version"
    Write-Host "[dry-run] backend=$effBackend gpu='$gpuName' vram_gib=$detectedVramGib"
    Write-Host "[dry-run] sha256sums_url=$sumsUrl"
    Write-Host "[dry-run] asset_pattern=chonk-*-$targetSuffix"
    Write-Host "[dry-run] install_dir=$InstallDir"
    Write-Host "[dry-run] shim_path=$shimCmdPath"
    Write-Host "chonk --model D:\models\NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"
    exit 0
}

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pyCmd) { $pyCmd = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $pyCmd) {
    throw "Python 3 is required on PATH to run chonk_launch.py."
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("chonk_install_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

try {
    $sumsPath = Join-Path $tmpDir "SHA256SUMS.txt"
    Write-Host "Fetching checksum manifest from $sumsUrl..."
    Invoke-WebRequest -Uri $sumsUrl -OutFile $sumsPath -UseBasicParsing

    $pattern = "^([0-9a-fA-F]{64})\s+\*?(chonk-[^\s]*-" + [Regex]::Escape($targetSuffix) + ")$"
    $expectedSha = $null
    $assetName = $null
    foreach ($line in (Get-Content -Path $sumsPath)) {
        if ($line.Trim() -match $pattern) {
            $expectedSha = $Matches[1].ToLowerInvariant()
            $assetName = $Matches[2]
            break
        }
    }
    if (-not $expectedSha -or -not $assetName) {
        throw "No entry matching '*$targetSuffix' found in $sumsUrl"
    }

    $assetUrl = "$downloadBase/$assetName"
    $zipPath = Join-Path $tmpDir $assetName
    Write-Host "Downloading $assetUrl..."
    Invoke-WebRequest -Uri $assetUrl -OutFile $zipPath -UseBasicParsing

    $actualSha = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualSha -ne $expectedSha) {
        throw "SHA256 mismatch for $assetName! expected=$expectedSha actual=$actualSha"
    }
    Write-Host "SHA256 verified: $actualSha"

    $extractDir = Join-Path $tmpDir "extract"
    Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force

    $launcherHit = Get-ChildItem -Path $extractDir -Filter "chonk_launch.py" -Recurse | Select-Object -First 1
    if (-not $launcherHit) {
        throw "Unexpected archive structure in $assetName (missing chonk_launch.py)"
    }
    $bundleRoot = $launcherHit.Directory.FullName
    if (-not (Test-Path (Join-Path $bundleRoot "bin\llama-server.exe"))) {
        throw "Unexpected archive structure in $assetName (missing bin\llama-server.exe)"
    }

    Assert-ChonkInstallDir $InstallDir
    if (Test-Path $InstallDir) {
        Remove-Item -Path $InstallDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Copy-Item -Path (Join-Path $bundleRoot "*") -Destination $InstallDir -Recurse -Force
    Set-Content -Path (Join-Path $InstallDir $installMarker) -Value "chonk.cpp $Version $effBackend" -Encoding ASCII

    $cmdShim = @"
@echo off
setlocal
set "CHONK_HOME=%~dp0.."
python -B "%CHONK_HOME%\chonk_launch.py" --bin-dir "%CHONK_HOME%\bin" --backend $effBackend --os windows %*
exit /b %ERRORLEVEL%
"@
    Set-Content -Path $shimCmdPath -Value $cmdShim -Encoding ASCII

    $userPath = [Environment]::GetEnvironmentVariable("PATH", "User")
    if (-not $userPath) { $userPath = "" }
    $pathParts = $userPath.Split(";") | Where-Object { $_ -ne "" }
    if ($pathParts -notcontains $shimBinDir) {
        $newPath = if ($userPath) { "$userPath;$shimBinDir" } else { $shimBinDir }
        [Environment]::SetEnvironmentVariable("PATH", $newPath, "User")
        $env:PATH = "$env:PATH;$shimBinDir"
        Write-Host "Added $shimBinDir to User PATH (open a new terminal if needed)."
    }

    Write-Host ""
    Write-Host "Installed chonk.cpp ($effBackend, GPU: $gpuName, $detectedVramGib GiB) to $InstallDir"
    Write-Host "CLI shim installed at $shimCmdPath"
    Write-Host ""
    Write-Host "Run with 1 line:"
    Write-Host "chonk --model D:\models\NemoChonk-Nano-95B-Q8_0-MXFP4.gguf"
} finally {
    if (Test-Path $tmpDir) {
        Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
