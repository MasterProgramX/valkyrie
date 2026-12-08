<#
.SYNOPSIS
    Read-only Windows / GPU / Storage / PIX platform diagnostic for CNF Build (larp.exe).
    Checks GPU/driver/VRAM, Resizable BAR (ReBAR), HAGS, Power Plan, pagefile.sys on C:/E:,
    free space on E:\GTA VI\Cache\, Microsoft PIX presence, and PSO blob cache health.
.EXAMPLE
    .\scripts\check-gpu-tuning.ps1
#>
param(
    [string]$CacheDir = ''
)

$ErrorActionPreference = 'Continue'
if ([string]::IsNullOrWhiteSpace($CacheDir)) {
    $base = Split-Path -Parent $PSScriptRoot
    $parent = Split-Path -Parent $base
    $siblingCache = if ($parent) { Join-Path $parent 'Cache' } else { Join-Path $base 'Cache' }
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

function Write-Check {
    param(
        [string]$Label,
        [string]$Status,
        [string]$Detail,
        [ConsoleColor]$Color = [ConsoleColor]::Green
    )
    Write-Host ("[{0,-6}] {1,-26}: {2}" -f $Status, $Label, $Detail) -ForegroundColor $Color
}

Write-Host '=== CNF Build / Valkyrie Platform & GPU Tuning Audit (Read-Only) ===' -ForegroundColor Cyan

# 1. GPU, Driver, VRAM & Resizable BAR (ReBAR)
$nvidiaSmi = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $qCsv = & $nvidiaSmi.Source --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader 2>$null
    if ($qCsv) {
        Write-Check -Label 'NVIDIA GPU / Driver' -Status 'OK' -Detail ($qCsv -join ' | ') -Color Green
    }
    $smiQ = & $nvidiaSmi.Source -q 2>$null
    if ($smiQ) {
        $barLine = $null
        for ($i = 0; $i -lt $smiQ.Count; $i++) {
            if ($smiQ[$i] -match 'BAR1 Memory Usage') {
                for ($j = $i + 1; $j -lt [Math]::Min($i + 5, $smiQ.Count); $j++) {
                    if ($smiQ[$j] -match 'Total\s*:\s*(\d+)\s*MiB') {
                        $barMb = [int]$Matches[1]
                        $barLine = "$barMb MiB"
                        break
                    }
                }
                break
            }
        }
        if ($barLine) {
            if ($barMb -ge 1024) {
                Write-Check -Label 'Resizable BAR (BAR1)' -Status 'OK' -Detail "Enabled ($barLine)" -Color Green
            } else {
                Write-Check -Label 'Resizable BAR (BAR1)' -Status 'WARN' -Detail "Limited ($barLine) - enable Above 4G Decoding + ReBAR in BIOS" -Color Yellow
            }
        } else {
            Write-Check -Label 'Resizable BAR (BAR1)' -Status 'INFO' -Detail 'Could not parse BAR1 size from nvidia-smi -q' -Color DarkGray
        }
    }
} else {
    $gpus = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue
    foreach ($g in $gpus) {
        $vramGb = [Math]::Round($g.AdapterRAM / 1GB, 2)
        Write-Check -Label 'GPU (WMI)' -Status 'OK' -Detail "$($g.Name) | Driver $($g.DriverVersion) | AdapterRAM=${vramGb}GB" -Color Green
    }
}

# 2. HAGS (Hardware-Accelerated GPU Scheduling)
try {
    $gd = Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' -Name 'HwSchMode' -ErrorAction Stop
    if ($gd.HwSchMode -eq 2) {
        Write-Check -Label 'HAGS (HwSchMode)' -Status 'OK' -Detail 'Enabled (2) - required for DLSS Frame Generation' -Color Green
    } else {
        Write-Check -Label 'HAGS (HwSchMode)' -Status 'WARN' -Detail "Disabled ($($gd.HwSchMode)) - enable in Windows Graphics Settings for DLSS FG" -Color Yellow
    }
} catch {
    Write-Check -Label 'HAGS (HwSchMode)' -Status 'INFO' -Detail 'Registry value not set (OS default)' -Color DarkGray
}

# 3. Windows Power Plan
$scheme = (& powercfg /getactivescheme 2>$null) -join ' '
if ($scheme -match 'High performance|Ultimate Performance|Alto rendimiento|Maximo rendimiento|AMD Ryzen') {
    Write-Check -Label 'Power Plan' -Status 'OK' -Detail $scheme.Trim() -Color Green
} elseif ($scheme) {
    Write-Check -Label 'Power Plan' -Status 'WARN' -Detail "$($scheme.Trim()) (consider High Performance / Ultimate Performance)" -Color Yellow
} else {
    Write-Check -Label 'Power Plan' -Status 'INFO' -Detail 'Unable to query powercfg' -Color DarkGray
}

# 4. Pagefile (C: and E:)
$pfUsage = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction SilentlyContinue)
if ($pfUsage.Count -gt 0) {
    $pfSummary = ($pfUsage | ForEach-Object {
        "$($_.Name) (Alloc=$($_.AllocatedBaseSize)MB, Cur=$($_.CurrentUsage)MB, Peak=$($_.PeakUsage)MB)"
    }) -join '; '
    Write-Check -Label 'Pagefile (pagefile.sys)' -Status 'OK' -Detail $pfSummary -Color Green
} else {
    Write-Check -Label 'Pagefile (pagefile.sys)' -Status 'WARN' -Detail 'No active pagefile reported by WMI (16 GB RAM benefits from >=16 GB pagefile on SSD)' -Color Yellow
}

# 5. Disk free space (C: and E:)
foreach ($drive in @('C', 'E')) {
    $vol = Get-PSDrive -Name $drive -ErrorAction SilentlyContinue
    if ($vol) {
        $freeGb = [Math]::Round($vol.Free / 1GB, 2)
        $usedGb = [Math]::Round($vol.Used / 1GB, 2)
        $st = if ($freeGb -lt 15) { 'WARN' } else { 'OK' }
        $col = if ($freeGb -lt 15) { [ConsoleColor]::Yellow } else { [ConsoleColor]::Green }
        Write-Check -Label "Drive ${drive}: Free Space" -Status $st -Detail "${freeGb} GB free (${usedGb} GB used)" -Color $col
    }
}

# 6. Cache & PSO Blobs health (E:\GTA VI\Cache\)
$pipeDir = Join-Path $CacheDir 'pipelines'
if (Test-Path -LiteralPath $pipeDir -PathType Container) {
    $blobDirs = @(Get-ChildItem -LiteralPath $pipeDir -Directory -Filter 'blobs*' -ErrorAction SilentlyContinue)
    $blobInfo = ($blobDirs | ForEach-Object {
        $cnt = @(Get-ChildItem -LiteralPath $_.FullName -Recurse -File -ErrorAction SilentlyContinue).Count
        "$($_.Name)=$cnt"
    }) -join ', '
    $usedFile = Join-Path $pipeDir 'used-graphics-psos.bin'
    $usedStatus = if (Test-Path -LiteralPath $usedFile -PathType Leaf) {
        "used-graphics-psos.bin=$((Get-Item -LiteralPath $usedFile).Length)B"
    } else {
        'used-graphics-psos.bin=not yet generated (created on first play session)'
    }
    Write-Check -Label 'PSO Cache (pipelines)' -Status 'OK' -Detail "$blobInfo | $usedStatus" -Color Green
} else {
    Write-Check -Label 'PSO Cache (pipelines)' -Status 'WARN' -Detail "Not found at $pipeDir" -Color Yellow
}

# 7. Microsoft PIX
$pixHits = @()
foreach ($root in @('E:\Tools\PIX', 'C:\Program Files\Microsoft PIX', 'C:\Program Files (x86)\Microsoft PIX')) {
    if (Test-Path -LiteralPath $root -PathType Container) {
        $pixHits += Get-ChildItem -Path $root -Recurse -Depth 3 -Include 'WinPix.exe', 'pixtool.exe' -ErrorAction SilentlyContinue
    }
}
$capDir = Join-Path $CacheDir 'pix-captures'
$capCount = if (Test-Path -LiteralPath $capDir -PathType Container) {
    @(Get-ChildItem -LiteralPath $capDir -Filter '*.wpix' -File -ErrorAction SilentlyContinue).Count
} else { 0 }
if ($pixHits.Count -gt 0) {
    $pixPaths = ($pixHits | Sort-Object FullName | ForEach-Object { $_.FullName }) -join ' | '
    Write-Check -Label 'Microsoft PIX' -Status 'OK' -Detail "$pixPaths (captures=$capCount in $capDir)" -Color Green
} else {
    Write-Check -Label 'Microsoft PIX' -Status 'WARN' -Detail 'WinPix.exe / pixtool.exe not found under E:\Tools\PIX or Program Files' -Color Yellow
}

Write-Host ''
Write-Host '=== Recommended NVIDIA Control Panel / BIOS Checklist ===' -ForegroundColor Cyan
Write-Host '  1. BIOS: Enable Above 4G Decoding + Resizable BAR (ReBAR) if BAR1 < 1024 MiB.' -ForegroundColor Gray
Write-Host '  2. NVIDIA Control Panel -> Shader Cache Size: Unlimited (or >= 10 GB).' -ForegroundColor Gray
Write-Host '  3. NVIDIA Control Panel -> Power Management Mode: Prefer Maximum Performance (for larp.exe).' -ForegroundColor Gray
Write-Host '  4. NVIDIA Control Panel -> Low Latency Mode: Off (LARP_REFLEX=on handles Reflex natively).' -ForegroundColor Gray
Write-Host '  5. Windows Graphics Settings: Hardware-Accelerated GPU Scheduling (HAGS) = On (for DLSS FG).' -ForegroundColor Gray
