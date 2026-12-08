<#
.SYNOPSIS
    Read-only Windows / GPU / Driver / Storage / Runtime diagnostic for CNF Build / Valkyrie.
    Checks NVIDIA GPU/VRAM, Resizable BAR (BAR1), NVIDIA Shader Heap (larp.exe nv-profile),
    presence & SHA-256 of the 3 required DLLs, HAGS, Power Plan, Pagefile, free space,
    PSO blob cache health, and Microsoft PIX.
.EXAMPLE
    .\scripts\check-gpu-tuning.ps1
#>
param(
    [string]$CacheDir = '',
    [string]$DistDir = ''
)

$ErrorActionPreference = 'Continue'
$base   = Split-Path -Parent $PSScriptRoot
$parent = Split-Path -Parent $base

if ([string]::IsNullOrWhiteSpace($DistDir)) {
    $DistDir = Join-Path $base 'dist'
}
if ([string]::IsNullOrWhiteSpace($CacheDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:LARP_CACHE_DIR)) {
        $CacheDir = $env:LARP_CACHE_DIR.Trim()
    } else {
        $siblingCache  = if ($parent) { Join-Path $parent 'Cache' } else { Join-Path $base 'Cache' }
        $grandParent   = if ($parent) { Split-Path -Parent $parent } else { $null }
        $ancestorCache = if ($grandParent) { Join-Path $grandParent 'Cache' } else { $null }
        if (Test-Path -LiteralPath $siblingCache -PathType Container) {
            $CacheDir = $siblingCache
        } elseif ($ancestorCache -and (Test-Path -LiteralPath (Join-Path $ancestorCache 'pipelines') -PathType Container)) {
            $CacheDir = $ancestorCache
        } else {
            $CacheDir = $siblingCache
        }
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
$gpuVramMb = 0
$isNvidia  = $false
$nvidiaSmi = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $qCsv = & $nvidiaSmi.Source --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader 2>$null
    if ($qCsv) {
        $isNvidia = $true
        Write-Check -Label 'NVIDIA GPU / Driver' -Status 'OK' -Detail ($qCsv -join ' | ') -Color Green
        $vramRaw = (& $nvidiaSmi.Source --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($vramRaw -match '(\d+)') { $gpuVramMb = [int]$Matches[1] }
    }
    $smiQ = & $nvidiaSmi.Source -q 2>$null
    if ($smiQ) {
        $barLine = $null
        $barMb = 0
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
        if ($g.Name -match 'NVIDIA') { $isNvidia = $true }
        $vramGb = [Math]::Round($g.AdapterRAM / 1GB, 2)
        Write-Check -Label 'GPU (WMI)' -Status 'OK' -Detail "$($g.Name) | Driver $($g.DriverVersion) | AdapterRAM=${vramGb}GB" -Color Green
    }
}

# 2. NVIDIA Shader Heap (larp.exe nv-profile)
$larpExe = Join-Path $DistDir 'larp.exe'
if (-not (Test-Path -LiteralPath $larpExe -PathType Leaf)) {
    $larpExe = Join-Path $base 'target\release\larp.exe'
}
if ($isNvidia) {
    if (Test-Path -LiteralPath $larpExe -PathType Leaf) {
        $nvOut = (& $larpExe nv-profile 2>&1) -join ' | '
        $recMb = if ($gpuVramMb -ge 11776) { 2048 } else { 1024 }
        if ($nvOut -match 'not set \(the driver''s 512 MiB\)') {
            Write-Check -Label 'NVIDIA Shader Heap' -Status 'WARN' -Detail "512 MiB default (risk of 0x887A0005). Run as Admin: larp.exe nv-profile --mb $recMb" -Color Yellow
        } elseif ($nvOut -match '(\d+)\s*MiB') {
            Write-Check -Label 'NVIDIA Shader Heap' -Status 'OK' -Detail $nvOut -Color Green
        } else {
            Write-Check -Label 'NVIDIA Shader Heap' -Status 'INFO' -Detail $nvOut -Color DarkGray
        }
    } else {
        Write-Check -Label 'NVIDIA Shader Heap' -Status 'INFO' -Detail 'larp.exe not found yet; build or deploy dist\larp.exe to query nv-profile' -Color DarkGray
    }
}

# 3. Required Official DLLs (D3D12Core.dll, nvngx_dlss.dll, nvngx_dlssg.dll)
foreach ($rel in @('D3D12\D3D12Core.dll', 'ngx\nvngx_dlss.dll', 'ngx\nvngx_dlssg.dll')) {
    $full = Join-Path $DistDir $rel
    if (Test-Path -LiteralPath $full -PathType Leaf) {
        $sha = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash
        Write-Check -Label "DLL $rel" -Status 'OK' -Detail "Present (SHA256=$($sha.Substring(0,16))...)" -Color Green
    } else {
        Write-Check -Label "DLL $rel" -Status 'WARN' -Detail 'Missing - run .\scripts\setup-deps.ps1 to download official DLL' -Color Yellow
    }
}

# 4. HAGS (Hardware-Accelerated GPU Scheduling)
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

# 5. Windows Power Plan
$scheme = (& powercfg /getactivescheme 2>$null) -join ' '
if ($scheme -match 'High performance|Ultimate Performance|Alto rendimiento|Maximo rendimiento|AMD Ryzen') {
    Write-Check -Label 'Power Plan' -Status 'OK' -Detail $scheme.Trim() -Color Green
} elseif ($scheme) {
    Write-Check -Label 'Power Plan' -Status 'WARN' -Detail "$($scheme.Trim()) (consider High Performance / Ultimate Performance)" -Color Yellow
} else {
    Write-Check -Label 'Power Plan' -Status 'INFO' -Detail 'Unable to query powercfg' -Color DarkGray
}

# 6. Pagefile
$pfUsage = @(Get-CimInstance -ClassName Win32_PageFileUsage -ErrorAction SilentlyContinue)
if ($pfUsage.Count -gt 0) {
    $pfSummary = ($pfUsage | ForEach-Object {
        "$($_.Name) (Alloc=$($_.AllocatedBaseSize)MB, Cur=$($_.CurrentUsage)MB, Peak=$($_.PeakUsage)MB)"
    }) -join '; '
    Write-Check -Label 'Pagefile (pagefile.sys)' -Status 'OK' -Detail $pfSummary -Color Green
} else {
    Write-Check -Label 'Pagefile (pagefile.sys)' -Status 'WARN' -Detail 'No active pagefile reported by WMI (16 GB RAM benefits from >=16 GB pagefile on SSD)' -Color Yellow
}

# 7. Disk free space (system drive + cache drive)
$drives = @('C')
$cacheDrive = Split-Path -Qualifier $CacheDir -ErrorAction SilentlyContinue
if ($cacheDrive -and $cacheDrive.Length -ge 1) {
    $letter = $cacheDrive.Substring(0, 1).ToUpperInvariant()
    if ($drives -notcontains $letter) { $drives += $letter }
}
foreach ($drive in $drives) {
    $vol = Get-PSDrive -Name $drive -ErrorAction SilentlyContinue
    if ($vol) {
        $freeGb = [Math]::Round($vol.Free / 1GB, 2)
        $usedGb = [Math]::Round($vol.Used / 1GB, 2)
        $st  = if ($freeGb -lt 15) { 'WARN' } else { 'OK' }
        $col = if ($freeGb -lt 15) { [ConsoleColor]::Yellow } else { [ConsoleColor]::Green }
        Write-Check -Label "Drive ${drive}: Free Space" -Status $st -Detail "${freeGb} GB free (${usedGb} GB used)" -Color $col
    }
}

# 8. Cache & PSO Blobs health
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
    Write-Check -Label 'PSO Cache (pipelines)' -Status 'INFO' -Detail "Not created yet at $pipeDir (generated on first run)" -Color DarkGray
}

# 9. Microsoft PIX (optional developer tool)
$pixHits = @()
$pixRoots = @(
    (Join-Path $env:ProgramFiles 'Microsoft PIX'),
    (Join-Path ${env:ProgramFiles(x86)} 'Microsoft PIX')
)
foreach ($root in $pixRoots) {
    if ($root -and (Test-Path -LiteralPath $root -PathType Container)) {
        $pixHits += Get-ChildItem -Path $root -Recurse -Depth 3 -Include 'WinPix.exe', 'pixtool.exe' -ErrorAction SilentlyContinue
    }
}
if ($pixHits.Count -gt 0) {
    $pixPaths = ($pixHits | Sort-Object FullName | ForEach-Object { $_.FullName }) -join ' | '
    Write-Check -Label 'Microsoft PIX' -Status 'OK' -Detail $pixPaths -Color Green
} else {
    Write-Check -Label 'Microsoft PIX' -Status 'INFO' -Detail 'Not installed (optional, only needed for GPU captures)' -Color DarkGray
}

Write-Host ''
Write-Host '=== Recommended NVIDIA Control Panel / BIOS Checklist ===' -ForegroundColor Cyan
Write-Host '  1. BIOS: Enable Above 4G Decoding + Resizable BAR (ReBAR) if BAR1 < 1024 MiB.' -ForegroundColor Gray
Write-Host '  2. NVIDIA Control Panel -> Shader Cache Size: 10 GB or Unlimited.' -ForegroundColor Gray
Write-Host '  3. NVIDIA Shader Heap: run as Admin -> larp.exe nv-profile --mb 1024 (8GB) or --mb 2048 (12GB+).' -ForegroundColor Gray
Write-Host '  4. NVIDIA Control Panel -> Power Management Mode: Prefer Maximum Performance (for larp.exe).' -ForegroundColor Gray
Write-Host '  5. NVIDIA Control Panel -> Low Latency Mode: Off (LARP_REFLEX handles Reflex natively).' -ForegroundColor Gray
Write-Host '  6. Windows Graphics Settings: Hardware-Accelerated GPU Scheduling (HAGS) = On (for DLSS FG).' -ForegroundColor Gray
