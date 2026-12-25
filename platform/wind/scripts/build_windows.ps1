<#
.SYNOPSIS
    Build the Windows WindInput-frontend distribution of tiger-mixed-ime
    (tiger-wind-service.exe + wind_tsf.dll + optional wind_tsf_x86.dll +
    Inno Setup installer + portable ZIP).

.PARAMETER ModelTier
    Model bundle tier to include: "10l" (compact default, ~49.5 MiB),
    "20l" (high-capacity ceiling, ~172 MiB), or "none" (core.tigerdict only).

.PARAMETER Version
    Package version string (default: read from platform/wind/Cargo.toml, e.g. 0.1.0).

.PARAMETER SkipX86
    Skip building the 32-bit wind_tsf_x86.dll helper for 32-bit Windows apps.

.PARAMETER SkipInstaller
    Skip invoking Inno Setup (ISCC.exe).

.PARAMETER SkipPortable
    Skip creating the portable ZIP package.

.PARAMETER Dev
    Build WIND_DEV_VARIANT (separate CLSIDs, registry key, and _dev pipes).

.PARAMETER AllowSse2
    Build tiger-wind-service.exe targeting baseline x86-64 (SSE2) instead of
    +avx2,+fma, and disable the Inno Setup AVX2 CPU preflight check (/DRequireAvx2=0).

.PARAMETER IsccPath
    Optional explicit path to Inno Setup's ISCC.exe.

.PARAMETER PrebuiltDict
    Optional path to a prebuilt v5 core.tigerdict (skips compiling tiger-cli).
#>
[CmdletBinding()]
param(
    [ValidateSet("10l", "20l", "none")]
    [string]$ModelTier = $(if ($env:TIGER_WINDOWS_MODEL_TIER) { $env:TIGER_WINDOWS_MODEL_TIER } else { "10l" }),
    [string]$Version = "",
    [switch]$SkipX86,
    [switch]$SkipInstaller,
    [switch]$SkipPortable,
    [switch]$Dev,
    [switch]$AllowSse2,
    [string]$IsccPath = "",
    [string]$PrebuiltDict = $(if ($env:TIGER_CORE_DICT_PATH) { $env:TIGER_CORE_DICT_PATH } else { "" })
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ScriptDir    = Split-Path -Parent $MyInvocation.MyCommand.Path
$WindDir      = Split-Path -Parent $ScriptDir
$RepoDir      = Split-Path -Parent (Split-Path -Parent $WindDir)
$TsfDir       = Join-Path $WindDir "wind_tsf"
$InstallerDir = Join-Path $WindDir "installer\windows"
$DistDir      = Join-Path $WindDir "dist"
$StageDir     = Join-Path $DistDir "stage-windows"
$BuildDir     = Join-Path $WindDir "target\win-tsf-build"

if (-not $Version) {
    $cargoToml = Get-Content -Path (Join-Path $WindDir "Cargo.toml") -Raw
    if ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        $Version = "0.1.0"
    }
}

$VerClean = ($Version -split '-')[0]
$VerParts = $VerClean.Split('.')
$VerMajor = if ($VerParts.Length -ge 1 -and $VerParts[0] -match '^\d+$') { [int]$VerParts[0] } else { 0 }
$VerMinor = if ($VerParts.Length -ge 2 -and $VerParts[1] -match '^\d+$') { [int]$VerParts[1] } else { 1 }
$VerPatch = if ($VerParts.Length -ge 3 -and $VerParts[2] -match '^\d+$') { [int]$VerParts[2] } else { 0 }

function Invoke-Checked {
    param(
        [string]$Exe,
        [string[]]$Arguments
    )
    Write-Host "    > $Exe $($Arguments -join ' ')"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Exe $($Arguments -join ' ')"
    }
}

function Copy-FirstModel {
    param(
        [string]$Kind,
        [string]$SourceDataDir,
        [string]$DestDataDir,
        [string[]]$Candidates
    )
    foreach ($fname in $Candidates) {
        $src = Join-Path $SourceDataDir $fname
        if ((Test-Path -LiteralPath $src -PathType Leaf) -and ((Get-Item -LiteralPath $src).Length -gt 0)) {
            Copy-Item -LiteralPath $src -Destination (Join-Path $DestDataDir $fname) -Force
            Write-Host "    Bundled $Kind model: $fname"
            return $fname
        }
    }
    Write-Host "    No $Kind model found in $SourceDataDir (skipping)"
    return $null
}

function Find-Iscc {
    param([string]$ExplicitPath)
    if ($ExplicitPath -and (Test-Path -LiteralPath $ExplicitPath -PathType Leaf)) {
        return $ExplicitPath
    }
    $cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )
    foreach ($p in $candidates) {
        if ($p -and (Test-Path -LiteralPath $p -PathType Leaf)) {
            return $p
        }
    }
    return $null
}

function Test-CoreDictV5 {
    param([string]$Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Path).Length -lt 12) { return $false }
    $buf = New-Object byte[] 12
    $fs = [System.IO.File]::OpenRead($Path)
    try {
        $n = $fs.Read($buf, 0, 12)
    } finally {
        $fs.Dispose()
    }
    if ($n -lt 12) { return $false }
    $magic = [System.Text.Encoding]::ASCII.GetString($buf, 0, 8)
    $ver = [System.BitConverter]::ToUInt32($buf, 8)
    return ($magic -eq "TGRDCT01" -and $ver -eq 5)
}

if ($IsccPath) {
    $IsccPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($IsccPath)
}
if ($PrebuiltDict) {
    $PrebuiltDict = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PrebuiltDict)
}

# Ensure Cargo discovers <repo>/.cargo/config.toml regardless of caller cwd.
Push-Location -LiteralPath $RepoDir
try {

$requireAvx2 = if ($AllowSse2) { 0 } else { 1 }
$requiredFeatures = if ($AllowSse2) {
    "-C target-feature=+crt-static -C target-cpu=x86-64"
} else {
    "-C target-feature=+crt-static,+avx2,+fma"
}
$featureDesc = if ($AllowSse2) { "+crt-static, target-cpu=x86-64 (SSE2)" } else { "+crt-static,+avx2,+fma" }
$TsfOutDir = Join-Path $BuildDir "out"
if (Test-Path -LiteralPath $TsfOutDir) {
    Remove-Item -LiteralPath $TsfOutDir -Recurse -Force
}
New-Item -ItemType Directory -Path $TsfOutDir -Force | Out-Null

$devFlag = if ($Dev) { "ON" } else { "OFF" }
$devSuffix = if ($Dev) { "_dev" } else { "" }

# Launch CMake x64 (and optional Win32 x86) TSF DLL builds in parallel with the Rust build
# so C++ compilation overlaps with single-threaded Rust codegen/linking phases.
Write-Host "==> [1-2/6] Building tiger-wind-service.exe (release, $featureDesc) and wind_tsf DLLs in parallel"
$TsfBuildX64 = Join-Path $BuildDir "x64$devSuffix"
$TsfOutX64   = Join-Path $TsfOutDir "x64"
New-Item -ItemType Directory -Path $TsfOutX64 -Force | Out-Null
$tsfX64Job = $null
$tsfX86Job = $null
$TsfX64Dll = $null
$TsfX86Dll = $null
$ServiceExe = $null

try {
    $tsfX64Job = Start-Job -ScriptBlock {
        param($tsfDir, $buildDir, $outDir, $devFlag, $verMajor, $verMinor, $verPatch, $verStr)
        $ErrorActionPreference = "Continue"
        $PSNativeCommandUseErrorActionPreference = $false
        & cmake -S $tsfDir -B $buildDir -A x64 `
            "-DWIND_DEV_VARIANT=$devFlag" `
            "-DAPP_VERSION_MAJOR=$verMajor" `
            "-DAPP_VERSION_MINOR=$verMinor" `
            "-DAPP_VERSION_PATCH=$verPatch" `
            "-DAPP_VERSION_STR=$verStr" `
            "-DWIND_TSF_OUTPUT_DIR=$outDir" 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { throw "cmake configure (x64) failed with exit $LASTEXITCODE" }
        & cmake --build $buildDir --config Release --parallel 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { throw "cmake build (x64) failed with exit $LASTEXITCODE" }
    } -ArgumentList $TsfDir, $TsfBuildX64, $TsfOutX64, $devFlag, $VerMajor, $VerMinor, $VerPatch, $Version

    $TsfOutX86 = Join-Path $TsfOutDir "x86"
    if (-not $SkipX86) {
        $TsfBuildX86 = Join-Path $BuildDir "x86$devSuffix"
        New-Item -ItemType Directory -Path $TsfOutX86 -Force | Out-Null
        $tsfX86Job = Start-Job -ScriptBlock {
            param($tsfDir, $buildDir, $outDir, $devFlag, $verMajor, $verMinor, $verPatch, $verStr)
            $ErrorActionPreference = "Continue"
            $PSNativeCommandUseErrorActionPreference = $false
            & cmake -S $tsfDir -B $buildDir -A Win32 `
                "-DWIND_DEV_VARIANT=$devFlag" `
                "-DAPP_VERSION_MAJOR=$verMajor" `
                "-DAPP_VERSION_MINOR=$verMinor" `
                "-DAPP_VERSION_PATCH=$verPatch" `
                "-DAPP_VERSION_STR=$verStr" `
                "-DWIND_TSF_OUTPUT_DIR=$outDir" 2>&1 | ForEach-Object { "$_" }
            if ($LASTEXITCODE -ne 0) { throw "cmake configure (Win32) failed with exit $LASTEXITCODE" }
            & cmake --build $buildDir --config Release --parallel 2>&1 | ForEach-Object { "$_" }
            if ($LASTEXITCODE -ne 0) { throw "cmake build (Win32) failed with exit $LASTEXITCODE" }
        } -ArgumentList $TsfDir, $TsfBuildX86, $TsfOutX86, $devFlag, $VerMajor, $VerMinor, $VerPatch, $Version
    }

    $prevRustFlags = $env:RUSTFLAGS
    if ([string]::IsNullOrWhiteSpace($prevRustFlags)) {
        $env:RUSTFLAGS = $requiredFeatures
    } elseif ($prevRustFlags -notmatch 'crt-static') {
        $env:RUSTFLAGS = "$prevRustFlags $requiredFeatures"
    }
    try {
        Invoke-Checked -Exe "cargo" -Arguments @(
            "build",
            "--manifest-path", (Join-Path $WindDir "Cargo.toml"),
            "--release",
            "-p", "tiger-wind-service"
        )
    } finally {
        $env:RUSTFLAGS = $prevRustFlags
    }

    $CargoTargetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $WindDir "target" }
    $ServiceExe = Join-Path $CargoTargetDir "release\tiger-wind-service.exe"
    if (-not (Test-Path -LiteralPath $ServiceExe -PathType Leaf)) {
        throw "Expected service binary not found: $ServiceExe"
    }

    Write-Host "==> Waiting for parallel wind_tsf.dll builds..."
    Receive-Job -Job $tsfX64Job -Wait -ErrorAction Stop
    Remove-Job -Job $tsfX64Job -Force -ErrorAction SilentlyContinue
    $tsfX64Job = $null
    $TsfX64Dll = Join-Path $TsfOutX64 "wind_tsf$devSuffix.dll"
    if (-not (Test-Path -LiteralPath $TsfX64Dll -PathType Leaf)) {
        throw "Expected x64 TSF DLL not found: $TsfX64Dll"
    }

    if ($tsfX86Job) {
        try {
            Receive-Job -Job $tsfX86Job -Wait -ErrorAction Stop
            $candX86 = Join-Path $TsfOutX86 "wind_tsf_x86$devSuffix.dll"
            if (Test-Path -LiteralPath $candX86 -PathType Leaf) {
                $TsfX86Dll = $candX86
                Write-Host "    Built 32-bit TSF DLL: $TsfX86Dll"
            }
        } catch {
            Write-Warning "Win32 (x86) wind_tsf build failed ($($_.Exception.Message)); continuing with x64 only (pass -SkipX86 to suppress)."
        } finally {
            Remove-Job -Job $tsfX86Job -Force -ErrorAction SilentlyContinue
            $tsfX86Job = $null
        }
    }
} finally {
    foreach ($j in @($tsfX64Job, $tsfX86Job) | Where-Object { $_ }) {
        Stop-Job -Job $j -ErrorAction SilentlyContinue
        Remove-Job -Job $j -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "==> [3/6] Assembling staging directory ($StageDir)"
if (Test-Path -LiteralPath $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}
$StageDataDir   = Join-Path $StageDir "data"
$StageThemesDir = Join-Path $StageDir "themes"
New-Item -ItemType Directory -Path $StageDataDir, $StageThemesDir -Force | Out-Null

Copy-Item -LiteralPath $ServiceExe -Destination (Join-Path $StageDir "tiger-wind-service.exe") -Force
Copy-Item -LiteralPath $TsfX64Dll  -Destination (Join-Path $StageDir (Split-Path -Leaf $TsfX64Dll)) -Force
if ($TsfX86Dll) {
    Copy-Item -LiteralPath $TsfX86Dll -Destination (Join-Path $StageDir (Split-Path -Leaf $TsfX86Dll)) -Force
}
Copy-Item -LiteralPath (Join-Path $WindDir "LICENSE")   -Destination (Join-Path $StageDir "LICENSE")   -Force
Copy-Item -LiteralPath (Join-Path $WindDir "NOTICE.md") -Destination (Join-Path $StageDir "NOTICE.md") -Force
Copy-Item -Path (Join-Path $WindDir "data\themes\*") -Destination $StageThemesDir -Recurse -Force

Write-Host "==> [4/6] Compiling core.tigerdict and bundling data/models (tier=$ModelTier)"
$RepoDataDir = Join-Path $RepoDir "data"
$HasSourceTsvs = (Test-Path -LiteralPath (Join-Path $RepoDataDir "tigress.dict.yaml") -PathType Leaf) -or
                 (Test-Path -LiteralPath (Join-Path $RepoDataDir "tiger.dict.yaml") -PathType Leaf) -or
                 (Test-Path -LiteralPath (Join-Path $RepoDataDir "zh_lm.tsv") -PathType Leaf)

if ($PrebuiltDict -and (Test-CoreDictV5 -Path $PrebuiltDict)) {
    Write-Host "    Using prebuilt v5 core.tigerdict: $PrebuiltDict"
    Copy-Item -LiteralPath $PrebuiltDict -Destination (Join-Path $StageDataDir "core.tigerdict") -Force
} elseif ($HasSourceTsvs) {
    Write-Host "    Compiling fresh core.tigerdict via tiger-cli dict-compile"
    $prevFivegram = $env:TIGER_FIVEGRAM_BIN
    $prevNeural   = $env:TIGER_NEURAL_BIN
    $env:TIGER_FIVEGRAM_BIN = "/nonexistent"
    $env:TIGER_NEURAL_BIN   = ""
    try {
        Invoke-Checked -Exe "cargo" -Arguments @(
            "run",
            "--manifest-path", (Join-Path $RepoDir "Cargo.toml"),
            "--release",
            "-p", "tiger-cli",
            "--",
            "dict-compile",
            "--data-dir", $RepoDataDir,
            "--out", (Join-Path $StageDataDir "core.tigerdict")
        )
    } finally {
        $env:TIGER_FIVEGRAM_BIN = $prevFivegram
        $env:TIGER_NEURAL_BIN   = $prevNeural
    }
} elseif (Test-Path -LiteralPath (Join-Path $RepoDataDir "core.tigerdict") -PathType Leaf) {
    Copy-Item -LiteralPath (Join-Path $RepoDataDir "core.tigerdict") -Destination (Join-Path $StageDataDir "core.tigerdict") -Force
} else {
    throw "Neither source TSVs nor $RepoDataDir\core.tigerdict found."
}

# Companion tables (pinyin_lookup.tsv, tiger_roots.tsv, quick_symbols.tsv) are embedded
# directly in core.tigerdict v5, so only opt-in domain packs need separate staging.
$PacksSrc = Join-Path $RepoDataDir "packs"
if (Test-Path -LiteralPath $PacksSrc -PathType Container) {
    Copy-Item -LiteralPath $PacksSrc -Destination (Join-Path $StageDataDir "packs") -Recurse -Force
}

$MohuDictSrc = Join-Path $RepoDataDir "mohu_zrm.dict.yaml"
if (Test-Path -LiteralPath $MohuDictSrc -PathType Leaf) {
    Copy-Item -LiteralPath $MohuDictSrc -Destination (Join-Path $StageDataDir "mohu_zrm.dict.yaml") -Force
}

if ($ModelTier -eq "20l") {
    Copy-FirstModel -Kind "fivegram" -SourceDataDir $RepoDataDir -DestDataDir $StageDataDir -Candidates @(
        "tiger-fivegram-tgrlm06-max.bin",
        "tiger-fivegram-trie98m.bin",
        "tiger-fivegram-trie48m.bin",
        "tiger-fivegram-tgrlm06-25m.bin",
        "tiger-fivegram-tgrlm06-21m.bin",
        "tiger-fivegram-trie25m.bin",
        "sentence-fivegram-mobile.bin"
    ) | Out-Null
    Copy-FirstModel -Kind "neural" -SourceDataDir $RepoDataDir -DestDataDir $StageDataDir -Candidates @(
        "tiger-qwen3-tgrnn03-20l.tgrnn",
        "tiger-qwen3-tgrnn03-12l.tgrnn",
        "tiger-qwen3-tgrnn03-10l.tgrnn",
        "tiger-qwen-bpe-8l-v3.tgrnn",
        "tiger-micro-6l.tgrnn"
    ) | Out-Null
} elseif ($ModelTier -eq "10l") {
    Copy-FirstModel -Kind "fivegram" -SourceDataDir $RepoDataDir -DestDataDir $StageDataDir -Candidates @(
        "tiger-fivegram-tgrlm06-max.bin",
        "tiger-fivegram-tgrlm06-25m.bin",
        "tiger-fivegram-tgrlm06-21m.bin",
        "tiger-fivegram-trie25m.bin",
        "tiger-fivegram-trie48m.bin",
        "tiger-fivegram-trie98m.bin",
        "sentence-fivegram-mobile.bin"
    ) | Out-Null
    Copy-FirstModel -Kind "neural" -SourceDataDir $RepoDataDir -DestDataDir $StageDataDir -Candidates @(
        "tiger-qwen3-tgrnn03-10l.tgrnn",
        "tiger-qwen3-tgrnn03-12l.tgrnn",
        "tiger-qwen3-tgrnn03-20l.tgrnn",
        "tiger-qwen-bpe-8l-v3.tgrnn",
        "tiger-micro-6l.tgrnn"
    ) | Out-Null
}

Write-Host "==> [5/6] Building Inno Setup installer (setup.exe)"
if (-not $SkipInstaller -and -not $Dev) {
    $iscc = Find-Iscc -ExplicitPath $IsccPath
    if ($iscc) {
        $issFile = Join-Path $InstallerDir "tiger-mixed-ime-wind.iss"
        $isccArgs = @(
            "/DMyAppVersion=$Version",
            "/DStageDir=$StageDir",
            "/DOutDir=$DistDir",
            "/DModelTier=$ModelTier",
            "/DRequireAvx2=$requireAvx2"
        )
        if ($TsfX86Dll) {
            $isccArgs += "/DHasX86=1"
        }
        $isccArgs += $issFile
        Invoke-Checked -Exe $iscc -Arguments $isccArgs
    } else {
        Write-Warning "ISCC.exe (Inno Setup 6) not found; skipping setup.exe (install Inno Setup 6 or pass -IsccPath / -SkipInstaller)."
    }
} else {
    Write-Host "    Skipping Inno Setup installer (-SkipInstaller or -Dev)"
}

Write-Host "==> [6/6] Building portable ZIP package"
if (-not $SkipPortable) {
    $PortableStage = Join-Path $DistDir "portable-windows"
    if (Test-Path -LiteralPath $PortableStage) {
        Remove-Item -LiteralPath $PortableStage -Recurse -Force
    }
    Copy-Item -LiteralPath $StageDir -Destination $PortableStage -Recurse -Force
    Set-Content -LiteralPath (Join-Path $PortableStage "portable_mode") -Value "" -Encoding Ascii -NoNewline
    Copy-Item -LiteralPath (Join-Path $InstallerDir "install.bat")   -Destination (Join-Path $PortableStage "install.bat")   -Force
    Copy-Item -LiteralPath (Join-Path $InstallerDir "uninstall.bat") -Destination (Join-Path $PortableStage "uninstall.bat") -Force

    $TierTag = if ($ModelTier -eq "none") { "core" } else { $ModelTier }
    $ZipName = "TigerMixedIME-Wind-$Version-$TierTag$devSuffix-portable.zip"
    $ZipPath = Join-Path $DistDir $ZipName
    if (Test-Path -LiteralPath $ZipPath) {
        Remove-Item -LiteralPath $ZipPath -Force
    }
    $sevenZip = Get-Command "7z.exe" -ErrorAction SilentlyContinue
    if (-not $sevenZip) {
        $sevenZip = Get-Command "7z" -ErrorAction SilentlyContinue
    }
    if ($sevenZip) {
        Invoke-Checked -Exe $sevenZip.Source -Arguments @("a", "-tzip", "-mx=3", "-mmt=on", $ZipPath, (Join-Path $PortableStage "*"))
    } else {
        Compress-Archive -Path (Join-Path $PortableStage "*") -DestinationPath $ZipPath -CompressionLevel Optimal -Force
    }
    Remove-Item -LiteralPath $PortableStage -Recurse -Force
    Write-Host "    Portable archive ready: $ZipPath"
} else {
    Write-Host "    Skipping portable ZIP (-SkipPortable)"
}

Write-Host "==> Done! Artifacts in: $DistDir"

} finally {
    Pop-Location
}
