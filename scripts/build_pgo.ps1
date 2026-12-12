<#
.SYNOPSIS
    Reproducible Fat LTO + PGO (x86-64-v3) build of larp.exe.
.DESCRIPTION
    Prerequisite (once):
        rustup component add llvm-tools-preview

    Usage:
        # Step 1: build the instrumented larp.exe and install it in dist\
        .\scripts\build_pgo.ps1 -Phase Generate

        # Step 2: play for one or two minutes in representative scenes, then close the game

        # Step 3: merge the profiles and build the final binary into dist\
        .\scripts\build_pgo.ps1 -Phase Use

    Both phases also copy target\shader-replace-clean\ into dist\shader-replace-clean\.
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Generate", "Use")]
    [string]$Phase,

    # Folder that receives the profiles. Override it with -PgoDir when this path contains spaces.
    [string]$PgoDir = (Join-Path $env:TEMP "larp-pgo"),

    # Where larp.exe is installed. Defaults to dist\larp.exe inside this repository.
    [string]$DistExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($DistExe)) {
    $DistExe = Join-Path $RepoRoot "dist\larp.exe"
}
if ($PgoDir -match '\s') {
    throw "The profile folder '$PgoDir' contains spaces, which cargo's RUSTFLAGS cannot hold as one value. Pass -PgoDir with a path that has none."
}
Push-Location $RepoRoot

function Install-Exe {
    $distFolder = Split-Path -Parent $DistExe
    if (-not (Test-Path -LiteralPath $distFolder)) {
        New-Item -ItemType Directory -Force -Path $distFolder | Out-Null
    }
    Copy-Item -Force (Join-Path $RepoRoot "target\release\larp.exe") $DistExe
    $shaders = Join-Path $RepoRoot "target\shader-replace-clean"
    if (Test-Path -LiteralPath $shaders) {
        $shadersOut = Join-Path $distFolder "shader-replace-clean"
        New-Item -ItemType Directory -Force -Path $shadersOut | Out-Null
        Copy-Item -Force (Join-Path $shaders "*") $shadersOut
    }
    $hash = (Get-FileHash -LiteralPath $DistExe -Algorithm SHA256).Hash
    Write-Host "[PGO] Installed $DistExe (SHA256: $hash)"
}

try {
    if ($Phase -eq "Generate") {
        if (Test-Path -LiteralPath $PgoDir) { Remove-Item -Recurse -Force -LiteralPath $PgoDir }
        New-Item -ItemType Directory -Force -Path $PgoDir | Out-Null

        Write-Host "[PGO 1/2] Building the instrumented binary (x86-64-v3 + Fat LTO + profile-generate)..."
        $env:RUSTFLAGS = "-C target-cpu=x86-64-v3 -C profile-generate=$PgoDir"
        cargo build --release -p larp --bin larp
        if ($LASTEXITCODE -ne 0) { throw "PGO Generate build failed" }

        Install-Exe
        Write-Host "[PGO 1/2] Now play for one or two minutes, close the game, then run: .\scripts\build_pgo.ps1 -Phase Use"
    }
    else {
        $sysroot = (rustc --print sysroot).Trim()
        $profdata = Get-ChildItem $sysroot -Recurse -Filter "llvm-profdata.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $profdata) {
            throw "llvm-profdata.exe not found in $sysroot. Run: rustup component add llvm-tools-preview"
        }

        $rawFiles = @(Get-ChildItem $PgoDir -Filter "*.profraw" -ErrorAction SilentlyContinue)
        if ($rawFiles.Count -eq 0) {
            throw "No .profraw files found in $PgoDir. Run gameplay with the instrumented build first."
        }

        $merged = Join-Path $PgoDir "merged.profdata"
        Write-Host "[PGO 2/2] Merging $($rawFiles.Count) profile files with $($profdata.FullName)..."
        & $profdata.FullName merge -o $merged ($rawFiles | ForEach-Object { $_.FullName })
        if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }

        Write-Host "[PGO 2/2] Building the final PGO + Fat LTO + x86-64-v3 binary..."
        $env:RUSTFLAGS = "-C target-cpu=x86-64-v3 -C profile-use=$merged -C llvm-args=-pgo-warn-missing-function=false"
        cargo build --release -p larp --bin larp
        if ($LASTEXITCODE -ne 0) { throw "PGO Use build failed" }

        Install-Exe
    }
}
finally {
    Pop-Location
}
