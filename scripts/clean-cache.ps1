<#
.SYNOPSIS
    Safely audits and cleans obsolete CNF Build / Valkyrie shader & pipeline caches
    without deleting created-shaders.bin, created-pipelines.bin, used-graphics-psos.bin,
    quad-pipelines.txt, dstorage, or the active NVIDIA driver's blobs-win-* folder.
.EXAMPLE
    .\scripts\clean-cache.ps1 -WhatIf
    .\scripts\clean-cache.ps1
    .\scripts\clean-cache.ps1 -Aggressive
#>
param(
    [string]$CacheDir = '',
    [string]$ValkyrieDir = '',
    [int]$ShaderMaxAgeHours = 6,
    [switch]$Aggressive,
    [switch]$WhatIf
)

$ErrorActionPreference = 'Continue'
if ([string]::IsNullOrWhiteSpace($ValkyrieDir)) {
    $ValkyrieDir = Split-Path -Parent $PSScriptRoot
}
if ([string]::IsNullOrWhiteSpace($CacheDir)) {
    $parent = Split-Path -Parent $ValkyrieDir
    $siblingCache = if ($parent) { Join-Path $parent 'Cache' } else { Join-Path $ValkyrieDir 'Cache' }
    $grandParent = if ($parent) { Split-Path -Parent $parent } else { $null }
    $ancestorCache = if ($grandParent) { Join-Path $grandParent 'Cache' } else { $null }
    if (Test-Path -LiteralPath $siblingCache -PathType Container) {
        $CacheDir = $siblingCache
    } elseif ($ancestorCache -and (Test-Path -LiteralPath (Join-Path $ancestorCache 'pipelines') -PathType Container)) {
        $CacheDir = $ancestorCache
    } else {
        $CacheDir = $siblingCache
    }
}

function Get-DirBytes {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { return 0 }
    $sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
    if ($null -eq $sum) { return 0 }
    return [int64]$sum
}

function Format-GB {
    param([int64]$Bytes)
    return ("{0:N3} GB" -f ($Bytes / 1GB))
}

# Protected files that are NEVER removed under any mode.
$protectedNames = @('created-shaders.bin', 'created-pipelines.bin', 'used-graphics-psos.bin', 'quad-pipelines.txt')

$pipeDir    = Join-Path $CacheDir 'pipelines'
$shadersDir = Join-Path $CacheDir 'shaders'
$logPath    = Join-Path $ValkyrieDir 'log_larp.txt'

# Detect active blobs-win-* folder from latest log_larp.txt or newest blobs-win-* directory.
$activeWinFolder = $null
if (Test-Path -LiteralPath $logPath -PathType Leaf) {
    $hit = Select-String -LiteralPath $logPath -Pattern 'folder=(blobs-win-[0-9a-f]+)' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($hit -and $hit.Matches.Count -gt 0) {
        $activeWinFolder = $hit.Matches[0].Groups[1].Value
    }
}
$winDirs = @(Get-ChildItem -LiteralPath $pipeDir -Directory -Filter 'blobs-win-*' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime)
if (-not $activeWinFolder -and $winDirs.Count -gt 0) {
    $activeWinFolder = ($winDirs | Select-Object -Last 1).Name
}

$beforeCacheBytes = Get-DirBytes -Path $CacheDir
Write-Host "=== CNF Build Cache Cleanup (WhatIf=$($WhatIf.IsPresent), Aggressive=$($Aggressive.IsPresent)) ===" -ForegroundColor Cyan
Write-Host "Cache dir         : $CacheDir ($(Format-GB $beforeCacheBytes))" -ForegroundColor Cyan
Write-Host "Active blobs dir  : $(if ($activeWinFolder) { $activeWinFolder } else { '(none detected)' })" -ForegroundColor Green
Write-Host "Protected files   : $($protectedNames -join ', ')" -ForegroundColor DarkGray

[int64]$reclaimBytes = 0

# 1. Obsolete blobs-win-* directories from older GPU drivers.
foreach ($d in $winDirs) {
    if ($d.Name -ne $activeWinFolder) {
        $sz = Get-DirBytes -Path $d.FullName
        $reclaimBytes += $sz
        Write-Host ("[OLD DRIVER BLOBS] {0} ({1})" -f $d.FullName, (Format-GB $sz)) -ForegroundColor Yellow
        if (-not $WhatIf) {
            Remove-Item -LiteralPath $d.FullName -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

# 2. Legacy pre-content-cache pipelines\blobs\ folder (safe to remove when active blobs-win-* exists).
$legacyBlobs = Join-Path $pipeDir 'blobs'
if ($activeWinFolder -and (Test-Path -LiteralPath $legacyBlobs -PathType Container)) {
    $sz = Get-DirBytes -Path $legacyBlobs
    $reclaimBytes += $sz
    Write-Host ("[LEGACY BLOBS]     {0} ({1})" -f $legacyBlobs, (Format-GB $sz)) -ForegroundColor Yellow
    if (-not $WhatIf) {
        Remove-Item -LiteralPath $legacyBlobs -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 3. Stale translated shader cache files in Cache\shaders older than $ShaderMaxAgeHours (or all in -Aggressive).
if (Test-Path -LiteralPath $shadersDir -PathType Container) {
    $cutoff = (Get-Date).AddHours(-$ShaderMaxAgeHours)
    $stale = @(Get-ChildItem -LiteralPath $shadersDir -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
        $Aggressive -or ($_.LastWriteTime -lt $cutoff)
    })
    $sz = [int64](($stale | Measure-Object Length -Sum).Sum)
    $reclaimBytes += $sz
    Write-Host ("[STALE SHADERS]    {0} files in {1} ({2})" -f $stale.Count, $shadersDir, (Format-GB $sz)) -ForegroundColor Yellow
    if (-not $WhatIf -and $stale.Count -gt 0) {
        foreach ($f in $stale) {
            Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
        }
    }
}

# 4. Temporary .tmp files in pipelines\ and old large diagnostic logs (>50 MB) in Valkyrie.
$tmpFiles = @(Get-ChildItem -LiteralPath $pipeDir -Filter '*.tmp' -File -ErrorAction SilentlyContinue)
foreach ($tf in $tmpFiles) {
    $reclaimBytes += $tf.Length
    Write-Host ("[TEMP FILE]        {0} ({1} KB)" -f $tf.FullName, [Math]::Round($tf.Length / 1KB, 1)) -ForegroundColor Yellow
    if (-not $WhatIf) { Remove-Item -LiteralPath $tf.FullName -Force -ErrorAction SilentlyContinue }
}
if (Test-Path -LiteralPath $ValkyrieDir -PathType Container) {
    $oldLogs = @(Get-ChildItem -LiteralPath $ValkyrieDir -Filter 'log_larp_*.txt' -File -ErrorAction SilentlyContinue | Where-Object {
        $Aggressive -or ($_.Length -gt 50MB)
    })
    foreach ($lf in $oldLogs) {
        $reclaimBytes += $lf.Length
        Write-Host ("[OLD DIAG LOG]     {0} ({1} MB)" -f $lf.FullName, [Math]::Round($lf.Length / 1MB, 2)) -ForegroundColor Yellow
        if (-not $WhatIf) { Remove-Item -LiteralPath $lf.FullName -Force -ErrorAction SilentlyContinue }
    }
}

# Verify all protected files still exist intact.
foreach ($pf in $protectedNames) {
    $full = Join-Path $pipeDir $pf
    if (Test-Path -LiteralPath $full -PathType Leaf) {
        Write-Host ("[PROTECTED OK]     {0} ({1} MB)" -f $pf, [Math]::Round((Get-Item -LiteralPath $full).Length / 1MB, 2)) -ForegroundColor Green
    }
}

if ($WhatIf) {
    Write-Host ("=== WhatIf Summary: would free {0} ===" -f (Format-GB $reclaimBytes)) -ForegroundColor Cyan
} else {
    $afterCacheBytes = Get-DirBytes -Path $CacheDir
    $freed = $beforeCacheBytes - $afterCacheBytes
    Write-Host ("=== Cleanup Complete: Cache {0} -> {1} (freed {2} in Cache, total reclaimed ~{3}) ===" -f (Format-GB $beforeCacheBytes), (Format-GB $afterCacheBytes), (Format-GB $freed), (Format-GB $reclaimBytes)) -ForegroundColor Green
}
