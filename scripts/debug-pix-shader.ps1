<#
.SYNOPSIS
    Compiles a replacement HLSL shader (debug -Zi -Qembed_debug + release -O3 -Qstrip_reflect),
    validates it with `larp.exe translate --validate --pipelines`, and updates ONLY that `.dxil`
    in the target deployment folder (default: `<repo>\dist\shader-replace-fast\`).
.EXAMPLE
    .\scripts\debug-pix-shader.ps1 -Shader 456f02b52910aabc.pixel.hlsl
    .\scripts\debug-pix-shader.ps1 -Shader 456f02b52910aabc.pixel -LaunchPix
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Shader,
    [ValidateSet('auto', 'replace-fast', 'replace')][string]$Folder = 'auto',
    [string]$Cdxil = $(if ($env:LARP_CACHE_DIR) { Join-Path $env:LARP_CACHE_DIR 'pipelines\created-shaders.bin' } else { Join-Path (Split-Path -Parent $PSScriptRoot) 'Cache\pipelines\created-shaders.bin' }),
    [string]$DeployDir = $(Join-Path (Split-Path -Parent $PSScriptRoot) 'dist'),
    [switch]$LaunchPix
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot

# Locate Microsoft PIX if installed locally.
function Find-PixBinary {
    $candidates = @()
    foreach ($root in @(
        'E:\Tools\PIX',
        'C:\Program Files\Microsoft PIX',
        'C:\Program Files (x86)\Microsoft PIX',
        (Join-Path $env:LOCALAPPDATA 'Microsoft\PIX')
    )) {
        if ($root -and (Test-Path -LiteralPath $root -PathType Container)) {
            $candidates += Get-ChildItem -Path $root -Recurse -Depth 3 -Include 'WinPix.exe', 'pixtool.exe' -ErrorAction SilentlyContinue
        }
    }
    $winPix = $candidates | Where-Object { $_.Name -ieq 'WinPix.exe' } | Sort-Object FullName | Select-Object -Last 1
    if ($winPix) { return $winPix }
    return ($candidates | Sort-Object FullName | Select-Object -Last 1)
}

function Find-Dxc {
    if (-not [string]::IsNullOrWhiteSpace($env:DXC) -and (Test-Path -LiteralPath $env:DXC -PathType Leaf)) {
        return $env:DXC
    }
    $kits = 'C:\Program Files (x86)\Windows Kits\10\bin'
    if (Test-Path -LiteralPath $kits -PathType Container) {
        $found = Get-ChildItem -Path $kits -Directory -ErrorAction SilentlyContinue |
            ForEach-Object { Join-Path $_.FullName 'x64\dxc.exe' } |
            Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
            Sort-Object
        if ($found) {
            return ($found | Select-Object -Last 1)
        }
    }
    $cmd = Get-Command 'dxc.exe' -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    throw 'dxc.exe not found; install Windows 10/11 SDK or set $env:DXC.'
}

# Resolve source .hlsl path.
$sourcePath = $null
if (Test-Path -LiteralPath $Shader -PathType Leaf) {
    $sourcePath = (Resolve-Path -LiteralPath $Shader).Path
} else {
    $normName = if ($Shader -match '\.hlsl$') { $Shader } else { "$Shader.hlsl" }
    $searchFolders = switch ($Folder) {
        'replace-fast' { @('replace-fast') }
        'replace'      { @('replace') }
        default        { @('replace-fast', 'replace') }
    }
    foreach ($sub in $searchFolders) {
        $tryPath = Join-Path $repoRoot ("shaders\$sub\$normName")
        if (Test-Path -LiteralPath $tryPath -PathType Leaf) {
            $sourcePath = $tryPath
            break
        }
    }
}
if (-not $sourcePath) {
    throw "Replacement HLSL source not found for '$Shader' (Folder=$Folder)."
}

$fileName = Split-Path -Leaf $sourcePath
if ($fileName -notmatch '^([0-9a-f]{16})\.(compute|pixel|vertex|mesh)\.hlsl$') {
    throw "Shader filename must match <16 lowercase hex>.<compute|pixel|vertex|mesh>.hlsl (got '$fileName')."
}
$hash  = $Matches[1]
$stage = $Matches[2]
$stem  = "$hash.$stage"
$profileMap = @{
    compute = 'cs_6_6'
    pixel   = 'ps_6_6'
    vertex  = 'vs_6_6'
    mesh    = 'ms_6_6'
}
$profile = $profileMap[$stage]

$parentDirName = Split-Path -Leaf (Split-Path -Parent $sourcePath)
$isFast = ($parentDirName -eq 'replace-fast') -or ($Folder -eq 'replace-fast')
$outSubdir = if ($isFast) { 'shader-replace-fast' } else { 'shader-replace' }

$dxc = Find-Dxc
$dxilDll = Join-Path (Split-Path -Parent $dxc) 'dxil.dll'
if (-not (Test-Path -LiteralPath $dxilDll -PathType Leaf)) {
    Write-Warning "dxil.dll was not found beside dxc.exe ($dxc); DXIL signing/validation in dxc may be skipped."
}

$targetShaderDir     = Join-Path $repoRoot "target\shader-replace"
$targetShaderFastDir = Join-Path $repoRoot "target\shader-replace-fast"
$releaseOutDir       = if ($isFast) { $targetShaderFastDir } else { $targetShaderDir }
$debugOutDir         = Join-Path $repoRoot "target\shader-debug\$outSubdir"
$deploySubdir        = Join-Path $DeployDir $outSubdir

New-Item -ItemType Directory -Force -Path $releaseOutDir | Out-Null
New-Item -ItemType Directory -Force -Path $debugOutDir | Out-Null

$debugDxil   = Join-Path $debugOutDir "$stem.debug.dxil"
$debugPdb    = Join-Path $debugOutDir "$stem.pdb"
$releaseDxil = Join-Path $releaseOutDir "$stem.dxil"
$releasePart = "$releaseDxil.part"
$dumpLl      = Join-Path $debugOutDir "$stem.ll"

$baseArgs = @('-nologo', '-T', $profile, '-E', 'main', '-HV', '2021')
if ($isFast) {
    $baseArgs += '-enable-16bit-types'
}

Write-Host "[PIX Shader] Source  : $sourcePath ($profile, fast=$isFast)" -ForegroundColor Cyan
Write-Host "[PIX Shader] DXC     : $dxc" -ForegroundColor DarkGray

# 1. Debug build for PIX (-Zi -Qembed_debug -Od) + PDB
$debugArgs = $baseArgs + @('-Zi', '-Qembed_debug', '-Od', $sourcePath, '-Fd', $debugPdb, '-Fo', $debugDxil)
& $dxc @debugArgs
if ($LASTEXITCODE -ne 0) {
    throw "Debug DXC compile failed (exit $LASTEXITCODE) for $sourcePath"
}

# 2. Release build (-O3 -Qstrip_reflect)
$releaseArgs = $baseArgs + @('-O3', '-Qstrip_reflect', $sourcePath, '-Fo', $releasePart)
& $dxc @releaseArgs
if ($LASTEXITCODE -ne 0) {
    Remove-Item -LiteralPath $releasePart -Force -ErrorAction SilentlyContinue
    throw "Release DXC compile failed (exit $LASTEXITCODE) for $sourcePath"
}
Move-Item -LiteralPath $releasePart -Destination $releaseDxil -Force

# Sync .interface / .views sidecars cleanly into build target folder.
$sourceDir = Split-Path -Parent $sourcePath
$copiedSidecars = @()
foreach ($ext in @('.interface', '.views')) {
    $srcSidecar = Join-Path $sourceDir "$stem$ext"
    if (Test-Path -LiteralPath $srcSidecar -PathType Leaf) {
        $dstSidecar = Join-Path $releaseOutDir "$stem$ext"
        Copy-Item -LiteralPath $srcSidecar -Destination $dstSidecar -Force
        $copiedSidecars += $dstSidecar
    }
}

# Disassemble release DXIL for quick metrics inspection
& $dxc -nologo -dumpbin $releaseDxil 2>$null | Out-File -FilePath $dumpLl -Encoding ascii
if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $dumpLl -PathType Leaf)) {
    $llLines = @(Get-Content -LiteralPath $dumpLl)
    $dxilBytes = (Get-Item -LiteralPath $releaseDxil).Length
    $rawLoads  = @($llLines | Select-String -Pattern 'rawBufferLoad').Count
    $fcmps     = @($llLines | Select-String -Pattern 'fcmp ').Count
    $f16Ops    = @($llLines | Select-String -Pattern '\bhalf\b').Count
    Write-Host "[PIX Shader] Release : $dxilBytes B | $($llLines.Count) IR lines | rawBufferLoad=$rawLoads | fcmp=$fcmps | half=$f16Ops" -ForegroundColor Green
}
Write-Host "[PIX Shader] Debug   : $debugDxil (PDB: $debugPdb)" -ForegroundColor DarkGray

# 3. Validate via larp.exe translate --validate --pipelines
$larpCandidates = @(
    (Join-Path $repoRoot 'target\release\larp.exe'),
    (Join-Path $DeployDir 'larp.exe')
)
$larpExe = $larpCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $larpExe) {
    throw "larp.exe not found under target\release\ or $DeployDir."
}
if (-not (Test-Path -LiteralPath $Cdxil)) {
    throw "Container/cache source for validation not found: $Cdxil (pass -Cdxil <path>)."
}

$prevReplace     = $env:LARP_SHADER_REPLACE
$prevReplaceFast = $env:LARP_SHADER_REPLACE_FAST
$prevQuality     = $env:LARP_SHADER_QUALITY
$prevHashFilter  = $env:LARP_TRANSLATE_HASH
$prevDxil        = $env:LARP_DXIL
try {
    if (Test-Path -LiteralPath $targetShaderDir -PathType Container) {
        $env:LARP_SHADER_REPLACE = $targetShaderDir
    }
    if ($isFast) {
        $env:LARP_SHADER_QUALITY = 'fast'
        $env:LARP_SHADER_REPLACE_FAST = $targetShaderFastDir
    } else {
        $env:LARP_SHADER_QUALITY = 'default'
    }
    $env:LARP_TRANSLATE_HASH = $hash
    if (Test-Path -LiteralPath $dxilDll -PathType Leaf) {
        $env:LARP_DXIL = $dxilDll
    }

    Write-Host "[PIX Shader] Validating via $larpExe translate --validate --pipelines (hash=$hash)..." -ForegroundColor Cyan
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $valOut = & $larpExe translate $Cdxil --validate --pipelines --list 2>&1
    $valCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEap

    $valText = ($valOut | ForEach-Object { $_.ToString() })
    $valText | ForEach-Object { Write-Host $_ }
    if ($valCode -ne 0) {
        throw "larp.exe translate failed with exit code $valCode."
    }
    $replacedOk = ($valText | Select-String -Pattern "replaced\s+1\s+programs" -Quiet)
    $refusedZero = ($valText | Select-String -Pattern "0 replacements refused" -Quiet)
    if (-not ($replacedOk -and $refusedZero)) {
        throw "Validation did not confirm clean replacement for $hash (expected 'replaced 1 programs ...; 0 replacements refused')."
    }
} finally {
    $env:LARP_SHADER_REPLACE      = $prevReplace
    $env:LARP_SHADER_REPLACE_FAST = $prevReplaceFast
    $env:LARP_SHADER_QUALITY      = $prevQuality
    $env:LARP_TRANSLATE_HASH      = $prevHashFilter
    $env:LARP_DXIL                = $prevDxil
}

# 4. Update ONLY this shader's .dxil (and sidecars) in DeployDir\<outSubdir>
New-Item -ItemType Directory -Force -Path $deploySubdir | Out-Null
$deployedDxil = Join-Path $deploySubdir "$stem.dxil"
Copy-Item -LiteralPath $releaseDxil -Destination $deployedDxil -Force
foreach ($sc in $copiedSidecars) {
    Copy-Item -LiteralPath $sc -Destination (Join-Path $deploySubdir (Split-Path -Leaf $sc)) -Force
}
Write-Host "[PIX Shader] Updated ONLY: $deployedDxil" -ForegroundColor Green

$pixBin = Find-PixBinary
if ($pixBin) {
    Write-Host "[PIX Shader] PIX detected: $($pixBin.FullName)" -ForegroundColor Cyan
    if ($LaunchPix -and ($pixBin.Name -ieq 'WinPix.exe')) {
        Start-Process -FilePath $pixBin.FullName -ArgumentList @($debugDxil)
    }
} else {
    Write-Host "[PIX Shader] Microsoft PIX (WinPix.exe / pixtool.exe) is not installed on this PC; debug DXIL + PDB are ready at $debugOutDir." -ForegroundColor Yellow
}
