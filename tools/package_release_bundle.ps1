# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

# Reproducible Windows x86_64 release bundle packer for xe-serve.
# Packages build/xe-serve.exe + required and available optional Xe2 kernel triples
# + LICENSE + NOTICE + SHA256SUMS into xe-serve-v<VER>-windows-x86_64.zip + .sha256.

[CmdletBinding()]
param(
    [string]$Version = "",
    [string]$Binary = "build\xe-serve.exe",
    [string]$KernelsDir = "kernels",
    [string]$OutDir = "dist"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Resolve-FullPath([string]$PathValue) {
    if ([System.IO.Path]::IsPathRooted($PathValue)) {
        return $PathValue
    }
    return (Join-Path $RepoRoot $PathValue)
}

$BinaryPath = Resolve-FullPath $Binary
$KernelsPath = Resolve-FullPath $KernelsDir
$OutPath = Resolve-FullPath $OutDir

# Resolve default version from src/version.hpp.
if ([string]::IsNullOrWhiteSpace($Version)) {
    $verText = Get-Content -Raw -Path (Join-Path $RepoRoot "src\version.hpp")
    $m = [regex]::Match($verText, '(?m)^#define\s+XE_SERVE_VERSION\s+"([^"]+)"')
    if (-not $m.Success) {
        throw "Could not parse XE_SERVE_VERSION from src/version.hpp"
    }
    $Version = "v" + $m.Groups[1].Value.TrimStart('v')
} else {
    $Version = "v" + $Version.TrimStart('v')
}

# Parse required & optional kernel stems from install.sh (single source of truth).
$instText = Get-Content -Raw -Path (Join-Path $RepoRoot "install.sh")
$reqMatch = [regex]::Match($instText, '(?m)^KERNEL_STEMS="([^"]+)"')
if (-not $reqMatch.Success) {
    throw "Could not parse KERNEL_STEMS from install.sh"
}
$reqStems = $reqMatch.Groups[1].Value.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)

$optMatch = [regex]::Match($instText, '(?m)^OPTIONAL_KERNEL_STEMS="([^"]*)"')
$optStems = if ($optMatch.Success -and -not [string]::IsNullOrWhiteSpace($optMatch.Groups[1].Value)) {
    $optMatch.Groups[1].Value.Split(' ', [System.StringSplitOptions]::RemoveEmptyEntries)
} else {
    @()
}

$expectedKernels = New-Object System.Collections.Generic.List[string]
foreach ($stem in $reqStems) {
    $expectedKernels.Add("$stem.spv")
    $expectedKernels.Add("${stem}_bmg_g21.bin")
    $expectedKernels.Add("${stem}_bmg_g31.bin")
}
foreach ($stem in $optStems) {
    $triple = @("$stem.spv", "${stem}_bmg_g21.bin", "${stem}_bmg_g31.bin")
    $anyPresent = $false
    foreach ($f in $triple) {
        if (Test-Path -Path (Join-Path $KernelsPath $f) -PathType Leaf) {
            $anyPresent = $true
            break
        }
    }
    if ($anyPresent) {
        foreach ($f in $triple) { $expectedKernels.Add($f) }
    }
}

if ($expectedKernels.Count -le 0 -or ($expectedKernels.Count % 3) -ne 0) {
    throw "Invalid kernel file count from install.sh: $($expectedKernels.Count)"
}

if (-not (Test-Path -Path $BinaryPath -PathType Leaf)) {
    throw "Windows executable not found at $BinaryPath"
}

foreach ($legal in @("LICENSE", "NOTICE")) {
    $lp = Join-Path $RepoRoot $legal
    if (-not (Test-Path -Path $lp -PathType Leaf)) {
        throw "Required file missing from repo root: $legal"
    }
}

$missing = New-Object System.Collections.Generic.List[string]
foreach ($kf in $expectedKernels) {
    $p = Join-Path $KernelsPath $kf
    if (-not (Test-Path -Path $p -PathType Leaf) -or (Get-Item $p).Length -le 0) {
        $missing.Add($kf)
    }
}
if ($missing.Count -gt 0) {
    throw "Missing or empty $($missing.Count)/$($expectedKernels.Count) kernel files in $KernelsPath (first: $($missing[0]))"
}

# Verify critical xe2_ops symbols (mirrors install.sh --verify-kernel-dir).
$requiredSymbols = @(
    "nh_mamba_conv_silu_step_slots_bf16",
    "nh_mamba_ssm_step_slots_bf16",
    "nh_qkv_rope_store_slots_bf16",
    "attn_gqa_bf16_d128_slots"
)
foreach ($kf in @("xe2_ops.spv", "xe2_ops_bmg_g21.bin", "xe2_ops_bmg_g31.bin")) {
    $bytes = [System.IO.File]::ReadAllBytes((Join-Path $KernelsPath $kf))
    $ascii = [System.Text.Encoding]::ASCII.GetString($bytes)
    foreach ($sym in $requiredSymbols) {
        if (-not $ascii.Contains($sym)) {
            throw "Incompatible kernel pack: $kf missing symbol $sym"
        }
    }
}

$BundleName = "xe-serve-$Version-windows-x86_64"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("xe-serve-win-bundle-" + [System.Guid]::NewGuid().ToString("N"))
$Stage = Join-Path $TmpDir $BundleName

try {
    New-Item -ItemType Directory -Force -Path (Join-Path $Stage "bin") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $Stage "kernels") | Out-Null

    Copy-Item -Path $BinaryPath -Destination (Join-Path $Stage "bin\xe-serve.exe") -Force
    foreach ($kf in $expectedKernels) {
        Copy-Item -Path (Join-Path $KernelsPath $kf) -Destination (Join-Path $Stage "kernels\$kf") -Force
    }
    Copy-Item -Path (Join-Path $RepoRoot "LICENSE") -Destination (Join-Path $Stage "LICENSE") -Force
    Copy-Item -Path (Join-Path $RepoRoot "NOTICE") -Destination (Join-Path $Stage "NOTICE") -Force

    # Generate and verify deterministic SHA256SUMS (LF line endings, forward slashes).
    $relFiles = Get-ChildItem -Path $Stage -Recurse -File | ForEach-Object {
        $_.FullName.Substring($Stage.Length + 1).Replace('\', '/')
    } | Sort-Object { $_ }

    $sumLines = New-Object System.Collections.Generic.List[string]
    foreach ($rel in $relFiles) {
        $full = Join-Path $Stage ($rel.Replace('/', '\'))
        $hash = (Get-FileHash -Path $full -Algorithm SHA256).Hash.ToLowerInvariant()
        $sumLines.Add("$hash  $rel")
    }
    $sumsPath = Join-Path $Stage "SHA256SUMS"
    [System.IO.File]::WriteAllText($sumsPath, (($sumLines -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))

    # Self-verify SHA256SUMS before archiving.
    foreach ($line in $sumLines) {
        $parts = $line -split '  ', 2
        $full = Join-Path $Stage ($parts[1].Replace('/', '\'))
        $got = (Get-FileHash -Path $full -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -ne $parts[0]) {
            throw "SHA256SUMS self-check failed for $($parts[1])"
        }
    }

    New-Item -ItemType Directory -Force -Path $OutPath | Out-Null
    $OutZip = Join-Path $OutPath "$BundleName.zip"
    if (Test-Path $OutZip) { Remove-Item -Force $OutZip }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($TmpDir, $OutZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

    $zipSha = (Get-FileHash -Path $OutZip -Algorithm SHA256).Hash.ToLowerInvariant()
    $zipShaLine = "$zipSha  $BundleName.zip`n"
    [System.IO.File]::WriteAllText("$OutZip.sha256", $zipShaLine, (New-Object System.Text.UTF8Encoding($false)))

    $zipSize = (Get-Item $OutZip).Length
    Write-Host "Packaged Windows release bundle:"
    Write-Host "  zip:    $OutZip ($zipSize bytes)"
    Write-Host "  sha256: $zipSha"
    Write-Host "  files:  1 exe + $($expectedKernels.Count) kernels + LICENSE + NOTICE + SHA256SUMS"
} finally {
    if (Test-Path $TmpDir) {
        Remove-Item -Recurse -Force $TmpDir
    }
}
