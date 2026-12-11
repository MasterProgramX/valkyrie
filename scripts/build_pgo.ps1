<#
.SYNOPSIS
    Reproducible Fat LTO + PGO (x86-64-v3) build pipeline for `larp.exe`.
    Preserves `shader-replace-clean\` and all protected DLLs in `Valkyrie\dist`.

.DESCRIPTION
    Prerequisite (one-time):
        rustup component add llvm-tools-preview

    Usage:
        # Step 1: Build instrumented binary and deploy to Valkyrie\dist\larp.exe
        .\scripts\build_pgo.ps1 -Phase Generate

        # Step 2: Run the game for 60-120 seconds of representative gameplay, then exit cleanly.

        # Step 3: Merge .profraw profiles and build final Fat-LTO + PGO x86-64-v3 binary
        .\scripts\build_pgo.ps1 -Phase Use
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Generate", "Use")]
    [string]$Phase,

    [string]$PgoDir = "C:\Users\teddy\AppData\Local\Temp\opencode\larp-pgo",
    [string]$DistExe = "E:\GTA VI\Motores\Valkyrie\dist\larp.exe"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    if ($Phase -eq "Generate") {
        if (Test-Path $PgoDir) { Remove-Item -Recurse -Force $PgoDir }
        New-Item -ItemType Directory -Force -Path $PgoDir | Out-Null

        Write-Host "[PGO 1/2] Building instrumented binary (x86-64-v3 + Fat LTO + profile-generate)..."
        $env:RUSTFLAGS = "-C target-cpu=x86-64-v3 -C profile-generate=$PgoDir"
        cargo build --release -p larp --bin larp
        if ($LASTEXITCODE -ne 0) { throw "PGO Generate build failed" }

        Copy-Item -Force "$RepoRoot\target\release\larp.exe" $DistExe
        Write-Host "[PGO 1/2] Deployed instrumented larp.exe to $DistExe"
        Write-Host "Now run gameplay for 60-120s, exit cleanly, then run: .\scripts\build_pgo.ps1 -Phase Use"
    }
    elseif ($Phase -eq "Use") {
        $sysroot = (rustc --print sysroot).Trim()
        $profdata = Get-ChildItem $sysroot -Recurse -Filter "llvm-profdata.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $profdata) {
            throw "llvm-profdata.exe not found in $sysroot. Run: rustup component add llvm-tools-preview"
        }

        $rawFiles = Get-ChildItem $PgoDir -Filter "*.profraw" -ErrorAction SilentlyContinue
        if (-not $rawFiles) {
            throw "No .profraw files found in $PgoDir. Run gameplay with the instrumented build first."
        }

        $merged = Join-Path $PgoDir "merged.profdata"
        Write-Host "[PGO 2/2] Merging $($rawFiles.Count) profile files with $($profdata.FullName)..."
        & $profdata.FullName merge -o $merged ($rawFiles | ForEach-Object { $_.FullName })
        if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }

        Write-Host "[PGO 2/2] Building final PGO + Fat LTO + x86-64-v3 binary..."
        $env:RUSTFLAGS = "-C target-cpu=x86-64-v3 -C profile-use=$merged -C llvm-args=-pgo-warn-missing-function=false"
        cargo build --release -p larp --bin larp
        if ($LASTEXITCODE -ne 0) { throw "PGO Use build failed" }

        Copy-Item -Force "$RepoRoot\target\release\larp.exe" $DistExe
        $hash = (Get-FileHash $DistExe -Algorithm SHA256).Hash
        Write-Host "[PGO 2/2] Deployed final PGO larp.exe to $DistExe (SHA256: $hash)"
    }
}
finally {
    Pop-Location
}
