<#
.SYNOPSIS
    Launches GTA VI through CNF Build / Valkyrie (larp.exe / larp-diag.exe) with scalable
    multi-GPU profiles, automatic dependency pre-flight, NVIDIA Shader Heap check,
    VRAM-scaled trim budget, and Ampere RTX 30 RT protection.
.EXAMPLE
    .\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile performance
    .\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile balanced
    .\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -Profile native
    .\scripts\play-larp.ps1 -GameDir "C:\Path\To\Game" -CacheDir "D:\ValkyrieCache" -Profile performance
    .\scripts\play-larp.ps1 -Profile balanced -UpscaleMode native -Fg off
#>
param(
    [Alias('GamePath')][string]$GameDir = '',
    [string]$CacheDir = '',
    [string]$Exe = '',
    [ValidateSet('native', 'ultra', 'balanced', 'performance')][string]$Profile = 'native',
    [ValidateSet('series_x', 'series_s')][string]$ConsoleProfile = 'series_x',
    [ValidateSet('series-s', 'series-x')][string]$Console = 'series-s',
    [ValidateRange(0, 32768)][int]$TitleMemMb = 0,
    [ValidateRange(0, 16384)][int]$TexPoolMb = 0,
    [ValidateSet('off', 'balanced', 'performance_hq', 'performance')][string]$EngineTuning = 'off',
    [ValidateSet('3840x2160', '2560x1440', '1920x1080', '1664x936', '1280x720')][string]$Resolution = '1920x1080',
    [ValidateSet('native', 'dlaa', 'quality', 'balanced', 'performance', 'off')][string]$UpscaleMode = 'native',
    [ValidateSet('quality', 'balanced', 'performance', 'dlaa', 'off')][string]$Dlss = 'off',
    [ValidateSet('2x', 'off')][string]$Fg = 'off',
    [ValidateSet('auto', 'streamline', 'ngx')][string]$FgBackend = 'auto',
    [ValidateSet('on', 'boost', 'off')][string]$Reflex = 'on',
    [ValidateRange(0, 65536)][int]$CardBudget = 0,
    [ValidateRange(0, 65536)][int]$StreamBudget = 0,
    [AllowEmptyString()][ValidateSet('', 'full', '1 level down', '2 levels down', '0', '1', '2')][string]$TexDetail = '',
    [ValidateScript({ $_ -eq 0 -or ($_ -ge 50 -and $_ -le 95) })][int]$VramTrimPct = 0,
    [ValidateScript({ $_ -eq 0 -or ($_ -ge 16 -and $_ -le 1024) })][int]$TexStageMb = 0,
    [ValidateScript({ $_ -eq 0 -or ($_ -ge 16 -and $_ -le 64) })][int]$TexHeapBlockMb = 0,
    [ValidateScript({ $_ -eq 0 -or ($_ -ge 1 -and $_ -le 8) })][int]$SubrenderThreads = 0,
    [AllowEmptyString()][ValidateSet('', 'default', 'balanced', 'light', 'minimal')][string]$RtProfile = '',
    [ValidateSet('full', 'balanced', 'fast')][string]$RtQuality = 'full',
    [ValidateSet('default', 'fast')][string]$ShaderQuality = 'default',
    [ValidateSet('hot', 'all', 'lazy')][string]$PrecompileMode = 'hot',
    [ValidateSet(0, 1, 2)][int]$DescriptorStripes = 1,
    [switch]$NoSkipUntouchedLists,
    [switch]$NoShaderOptExt,
    [switch]$NoShaderQuadOp,
    [switch]$NoFastShaderMath,
    [switch]$ShaderFp16,
    [switch]$NoShaderFp16,
    [switch]$NativeFp16,
    [switch]$NoNativeFp16,
    [switch]$NoVgprOpt,
    [switch]$NoLowLatency,
    [switch]$NoReflexSleep,
    [switch]$NoCopyQueueOpt,
    [switch]$NoVramOpt,
    [switch]$AsyncCompute,
    [switch]$NoAsyncCompute,
    [switch]$NoOptBarriers,
    [switch]$NoBarrierOpt,
    [switch]$NoPsoPreload,
    [switch]$NoBlasCompact,
    [switch]$NoShadowPool,
    [switch]$NoHeapFeedCoalesce,
    [switch]$NoPsoContentCache,
    [switch]$AutoSetupDeps,
    [switch]$AutoNvProfile,
    [switch]$SkipNvProfileCheck,
    [AllowEmptyString()][string]$ShaderOptMask = '',
    [switch]$GpuTop,
    [switch]$NoWatchCache,
    [switch]$Diag
)

$ErrorActionPreference = 'Stop'

# Resolve profile defaults; any explicitly passed parameter overrides the profile.
$profileTable = @{
    native      = @{ ShaderQuality = 'default'; FastMath = $false; Fp16 = $false; NativeFp16 = $false; QuadOp = $true; RtQuality = 'full';     Upscale = 'native';   Fg = 'off'; Reflex = 'on'    }
    ultra       = @{ ShaderQuality = 'default'; FastMath = $false; Fp16 = $false; NativeFp16 = $false; QuadOp = $true; RtQuality = 'full';     Upscale = 'dlaa';     Fg = 'off'; Reflex = 'on'    }
    balanced    = @{ ShaderQuality = 'fast';    FastMath = $true;  Fp16 = $false; NativeFp16 = $false; QuadOp = $true; RtQuality = 'balanced'; Upscale = 'quality';  Fg = '2x';  Reflex = 'boost' }
    performance = @{ ShaderQuality = 'fast';    FastMath = $true;  Fp16 = $false; NativeFp16 = $false; QuadOp = $true; RtQuality = 'fast';     Upscale = 'balanced'; Fg = '2x';  Reflex = 'boost' }
}
$pDef = $profileTable[$Profile]

$effShaderQuality = if ($PSBoundParameters.ContainsKey('ShaderQuality')) { $ShaderQuality } else { $pDef.ShaderQuality }
$effRtQuality     = if ($PSBoundParameters.ContainsKey('RtQuality'))     { $RtQuality }     else { $pDef.RtQuality }
$effFg            = if ($PSBoundParameters.ContainsKey('Fg'))            { $Fg }            else { $pDef.Fg }
$effReflex        = if ($PSBoundParameters.ContainsKey('Reflex'))        { $Reflex }        else { $pDef.Reflex }
if ($PSBoundParameters.ContainsKey('UpscaleMode')) {
    $effUpscale = $UpscaleMode
} elseif ($PSBoundParameters.ContainsKey('Dlss')) {
    $effUpscale = if ($Dlss -eq 'off') { 'native' } else { $Dlss }
} else {
    $effUpscale = $pDef.Upscale
}
$effFastMath     = if ($NoFastShaderMath) { $false } elseif ($PSBoundParameters.ContainsKey('ShaderQuality')) { ($effShaderQuality -eq 'fast') } else { $pDef.FastMath }
$effFp16         = if ($NoShaderFp16) { $false } elseif ($ShaderFp16) { $true } else { $pDef.Fp16 }
$effNativeFp16   = if ($NoNativeFp16) { $false } elseif ($NativeFp16) { $true } else { $pDef.NativeFp16 }
$effQuadOp       = if ($NoShaderQuadOp) { $false } else { $pDef.QuadOp }
$effOptBarriers  = -not ($NoOptBarriers -or $NoBarrierOpt)
$effVramOpt      = -not $NoVramOpt
$effAsyncCompute = if ($NoAsyncCompute) { $false } elseif ($AsyncCompute) { $true } else { $true }

$baseRoot   = Split-Path -Parent $PSScriptRoot
$parentRoot = Split-Path -Parent $baseRoot
$distDir    = Join-Path $baseRoot 'dist'
$releaseDir = Join-Path $baseRoot 'target\release'

if (Test-Path -LiteralPath (Join-Path $distDir 'D3D12\D3D12Core.dll') -PathType Leaf) {
    $runtimeDir = $distDir
} elseif (Test-Path -LiteralPath (Join-Path $releaseDir 'D3D12\D3D12Core.dll') -PathType Leaf) {
    $runtimeDir = $releaseDir
} elseif (Test-Path -LiteralPath $distDir -PathType Container) {
    $runtimeDir = $distDir
} else {
    $runtimeDir = $releaseDir
}

$useDiag       = $Diag -or $GpuTop
$exeName       = if ($useDiag) { 'larp-diag.exe' } else { 'larp.exe' }
$larpExe       = Join-Path $runtimeDir $exeName
$d3d12Core     = Join-Path $runtimeDir 'D3D12\D3D12Core.dll'
$ngxDir        = Join-Path $runtimeDir 'ngx'
$nvngxDlss     = Join-Path $ngxDir 'nvngx_dlss.dll'
$nvngxDlssg    = Join-Path $ngxDir 'nvngx_dlssg.dll'
$shaderDir     = Join-Path $runtimeDir 'shader-replace'
$shaderFastDir = Join-Path $runtimeDir 'shader-replace-fast'
$setupScript   = Join-Path $PSScriptRoot 'setup-deps.ps1'
$logFile       = Join-Path $baseRoot 'log_larp.txt'

# Pre-flight check for the 3 official runtime DLLs (never redistributed in Git).
$missingDlls = @()
foreach ($pair in @(
    @{ Name = 'D3D12\D3D12Core.dll'; Path = $d3d12Core },
    @{ Name = 'ngx\nvngx_dlss.dll';  Path = $nvngxDlss },
    @{ Name = 'ngx\nvngx_dlssg.dll'; Path = $nvngxDlssg }
)) {
    if (-not (Test-Path -LiteralPath $pair.Path -PathType Leaf)) {
        $missingDlls += $pair.Name
    }
}

if ($missingDlls.Count -gt 0) {
    Write-Warning ("Missing required runtime DLL(s) in '{0}': {1}" -f $runtimeDir, ($missingDlls -join ', '))
    $ranSetup = $false
    if (Test-Path -LiteralPath $setupScript -PathType Leaf) {
        if ($AutoSetupDeps) {
            & $setupScript -DistDir $runtimeDir
            $ranSetup = $true
        } elseif ([Environment]::UserInteractive) {
            $ans = Read-Host 'Download official missing DLLs automatically now using scripts\setup-deps.ps1? [Y/n]'
            if ([string]::IsNullOrWhiteSpace($ans) -or $ans -match '^(y|yes|s|si)$') {
                & $setupScript -DistDir $runtimeDir
                $ranSetup = $true
            }
        }
    }
    if (-not $ranSetup) {
        Write-Host 'Run: .\scripts\setup-deps.ps1' -ForegroundColor Yellow
        Write-Host 'Or download manually:' -ForegroundColor Yellow
        Write-Host '  - D3D12Core.dll   : NuGet Microsoft.Direct3D.D3D12 -> dist\D3D12\D3D12Core.dll' -ForegroundColor Gray
        Write-Host '  - nvngx_dlss.dll  : github.com/NVIDIA/DLSS -> dist\ngx\nvngx_dlss.dll' -ForegroundColor Gray
        Write-Host '  - nvngx_dlssg.dll : github.com/NVIDIAGameWorks/Streamline -> dist\ngx\nvngx_dlssg.dll' -ForegroundColor Gray
        throw "Required runtime DLLs missing: $($missingDlls -join ', ')"
    }
}

foreach ($required in @($larpExe, $d3d12Core, $nvngxDlss, $nvngxDlssg)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required CNF Build runtime file missing: $required"
    }
}
if (-not (Test-Path -LiteralPath $shaderDir -PathType Container)) {
    throw "Required replacement shaders folder missing: $shaderDir"
}
if ($effShaderQuality -eq 'fast') {
    if (-not (Test-Path -LiteralPath $shaderFastDir -PathType Container)) {
        throw "Required fast replacement shaders folder missing: $shaderFastDir"
    }
}

# Detect GPU vendor, model, and VRAM (MiB) via nvidia-smi with WMI fallback.
$gpuName    = ''
$gpuVramMb  = 0
$isNvidia   = $false
$nvidiaSmi  = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $qCsv = (& $nvidiaSmi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    if ($qCsv -and ($qCsv -match '^([^,]+),\s*(\d+)')) {
        $gpuName   = $Matches[1].Trim()
        $gpuVramMb = [int]$Matches[2]
        $isNvidia  = $true
    }
}
if ([string]::IsNullOrWhiteSpace($gpuName)) {
    $wmiGpu = Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match 'NVIDIA|AMD|Radeon|Intel Arc' } |
        Select-Object -First 1
    if ($wmiGpu) {
        $gpuName  = [string]$wmiGpu.Name
        $isNvidia = ($gpuName -match 'NVIDIA')
        if ($wmiGpu.AdapterRAM -gt 0) {
            $gpuVramMb = [int][Math]::Round($wmiGpu.AdapterRAM / 1MB)
        }
    }
}

# 1) NVIDIA Shader Heap check & auto-adjust (prevents 0x887A0005 on 512 MiB driver default).
if ($isNvidia -and -not $SkipNvProfileCheck) {
    $nvStatus = (& $larpExe nv-profile 2>$null) -join "`n"
    if ($nvStatus -match 'not set \(the driver''s 512 MiB\)') {
        $targetHeapMb = if ($gpuVramMb -ge 11776) { 2048 } else { 1024 }
        $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
            [Security.Principal.WindowsBuiltInRole]::Administrator
        )
        Write-Warning ("NVIDIA Shader Heap is at driver default (512 MiB) on {0} ({1} MiB VRAM). Recommended: {2} MiB to prevent 0x887A0005 Device Lost." -f $gpuName, $gpuVramMb, $targetHeapMb)
        if ($isAdmin) {
            $doApply = $AutoNvProfile.IsPresent
            if (-not $doApply -and [Environment]::UserInteractive) {
                $ans = Read-Host "Apply NVIDIA Shader Heap = ${targetHeapMb} MiB now via 'larp.exe nv-profile --mb $targetHeapMb'? [Y/n]"
                $doApply = ([string]::IsNullOrWhiteSpace($ans) -or $ans -match '^(y|yes|s|si)$')
            }
            if ($doApply) {
                & $larpExe nv-profile --mb $targetHeapMb --exe larp-diag.exe
            }
        } else {
            Write-Host ("  Tip (run PowerShell as Administrator once): & `"{0}`" nv-profile --mb {1} --exe larp-diag.exe" -f $larpExe, $targetHeapMb) -ForegroundColor Yellow
        }
    }
}

# 2) Auto-scale -VramTrimPct based on detected VRAM (avoid 75% thrashing on 12 GB+ GPUs).
$effVramTrimPct = $VramTrimPct
if (-not $PSBoundParameters.ContainsKey('VramTrimPct') -and $VramTrimPct -eq 0 -and $gpuVramMb -gt 0) {
    if ($gpuVramMb -ge 11776) {
        $effVramTrimPct = 90
    } elseif ($gpuVramMb -ge 9216) {
        $effVramTrimPct = 86
    } else {
        $effVramTrimPct = 76
    }
}

# 3) Ampere/Turing (RTX 20/30 series) protection:
#    - Prevent 0x887A0006 TDR from default RtQuality='fast' on RTX 30 series.
#    - Keep Reflex active on RTX 20/30, but disable unsupported DLSS Frame Generation (Ada/Blackwell only).
if ($isNvidia -and ($gpuName -match 'RTX\s*30\d0') -and -not $PSBoundParameters.ContainsKey('RtQuality') -and $effRtQuality -eq 'fast') {
    Write-Warning ("Ampere GPU detected ({0}): overriding default RtQuality='fast' -> 'full' to avoid 0x887A0006 TDR on RTX 30 series. Pass -RtQuality fast explicitly to force it." -f $gpuName)
    $effRtQuality = 'full'
}
if ($isNvidia -and ($gpuName -match 'RTX\s*(20|30)\d0') -and $effFg -ne 'off') {
    Write-Warning ("Turing/Ampere GPU detected ({0}): DLSS Frame Generation requires RTX 40/50 (Ada/Blackwell). Disabling FG while keeping NVIDIA Reflex ('{1}') active." -f $gpuName, $effReflex)
    $effFg = 'off'
}

# 4) Streamline DLL pre-flight check (warn + automatic fallback to NGX; never blocks launch).
$slRequired = @('sl.interposer.dll', 'sl.common.dll', 'sl.dlss_g.dll', 'sl.reflex.dll', 'sl.pcl.dll')
$slCandidates = @(
    (Join-Path $runtimeDir 'streamline'),
    $ngxDir,
    $runtimeDir
)
$slFoundDir = ''
foreach ($candDir in $slCandidates) {
    if (Test-Path -LiteralPath $candDir -PathType Container) {
        $allPresent = $true
        foreach ($dll in $slRequired) {
            if (-not (Test-Path -LiteralPath (Join-Path $candDir $dll) -PathType Leaf)) {
                $allPresent = $false
                break
            }
        }
        if ($allPresent) {
            $slFoundDir = $candDir
            break
        }
    }
}
if ([string]::IsNullOrWhiteSpace($slFoundDir) -and $FgBackend -eq 'streamline') {
    Write-Warning ("-FgBackend streamline requested, but Streamline DLLs ({0}) were not found under '{1}\streamline' or '{2}'. larp will fall back automatically to NGX." -f ($slRequired -join ', '), $runtimeDir, $ngxDir)
}

# Resolve cache directory (default: LARP_CACHE_DIR env var, sibling 'Cache', or ancestor Cache\pipelines).
if (-not [string]::IsNullOrWhiteSpace($CacheDir)) {
    $resolvedCacheDir = $CacheDir.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($env:LARP_CACHE_DIR)) {
    $resolvedCacheDir = $env:LARP_CACHE_DIR.Trim()
} else {
    $siblingCache  = if ($parentRoot) { Join-Path $parentRoot 'Cache' } else { Join-Path $baseRoot 'Cache' }
    $grandParent   = if ($parentRoot) { Split-Path -Parent $parentRoot } else { $null }
    $ancestorCache = if ($grandParent) { Join-Path $grandParent 'Cache' } else { $null }
    if (Test-Path -LiteralPath $siblingCache -PathType Container) {
        $resolvedCacheDir = $siblingCache
    } elseif ($ancestorCache -and (Test-Path -LiteralPath (Join-Path $ancestorCache 'pipelines') -PathType Container)) {
        $resolvedCacheDir = $ancestorCache
    } else {
        $resolvedCacheDir = $siblingCache
    }
}
if (-not (Test-Path -LiteralPath $resolvedCacheDir -PathType Container)) {
    New-Item -ItemType Directory -Force -Path $resolvedCacheDir | Out-Null
}

# Resolve game executable from -GameDir, -Exe, LARP_GAME_DIR, or relative sibling 'Juego'/'Game' folder.
$gameTarget = ''
if (-not [string]::IsNullOrWhiteSpace($GameDir)) {
    $gameTarget = $GameDir.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($Exe)) {
    $gameTarget = $Exe.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($env:LARP_GAME_DIR)) {
    $gameTarget = $env:LARP_GAME_DIR.Trim()
} else {
    $grandParent = if ($parentRoot) { Split-Path -Parent $parentRoot } else { $null }
    $autoCandidates = @()
    foreach ($root in @($parentRoot, $grandParent)) {
        if ($root) {
            $autoCandidates += (Join-Path $root 'Juego\game_scarlett_master.exe')
            $autoCandidates += (Join-Path $root 'Game\game_scarlett_master.exe')
        }
    }
    foreach ($cand in $autoCandidates) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            $gameTarget = $cand
            break
        }
    }
}
if ([string]::IsNullOrWhiteSpace($gameTarget)) {
    throw 'Game path not specified. Edit GAME_DIR in LAUNCH-VALKYRIE.bat, set LARP_GAME_DIR, or pass -GameDir "C:\Path\To\Game".'
}

$gameExe = $gameTarget
if (Test-Path -LiteralPath $gameTarget -PathType Container) {
    $preferred = Join-Path $gameTarget 'game_scarlett_master.exe'
    if (Test-Path -LiteralPath $preferred -PathType Leaf) {
        $gameExe = $preferred
    } else {
        $found = @(Get-ChildItem -LiteralPath $gameTarget -Filter *.exe -File)
        if ($found.Count -ne 1) {
            throw "Expected game_scarlett_master.exe or a single .exe inside '$gameTarget', found $($found.Count)."
        }
        $gameExe = $found[0].FullName
    }
}
if (-not (Test-Path -LiteralPath $gameExe -PathType Leaf)) {
    throw "Game executable not found: $gameExe"
}

$scaleMap = @{
    quality     = '0.667'
    balanced    = '0.58'
    performance = '0.5'
    dlaa        = '1.0'
}

# Clear per-run tuning env vars first so previous shell sessions do not leak into this launch.
foreach ($name in @(
    'LARP_DLSS_PATH',
    'LARP_RESOLUTION',
    'LARP_UPSCALER',
    'LARP_UPSCALER_SCALE',
    'LARP_FRAME_GENERATION',
    'LARP_FRAME_GENERATOR',
    'LARP_FG_BACKEND',
    'LARP_STREAMLINE_DIR',
    'LARP_REFLEX',
    'LARP_REFLEX_SLEEP',
    'LARP_CORES',
    'LARP_TEXTURE_DETAIL',
    'LARP_WATCH_REGION_CACHE',
    'LARP_VRAM_TRIM_PCT',
    'LARP_TEXHEAP_BLOCK_MB',
    'LARP_TEX_STAGE_MB',
    'LARP_SUBRENDER_THREADS',
    'LARP_SUBRENDER_WORKERS',
    'LARP_RT_PROFILE',
    'LARP_RT_QUALITY',
    'LARP_SHADER_REPLACE',
    'LARP_SHADER_REPLACE_FAST',
    'LARP_SHADER_QUALITY',
    'LARP_SHADER_OPT_EXT',
    'LARP_SHADER_OPT_EXT_MASK',
    'LARP_SHADER_QUAD_OP',
    'LARP_SHADER_FAST_MATH',
    'LARP_SHADER_FP16',
    'LARP_SHADER_NATIVE_FP16',
    'LARP_SHADER_VGPR_OPT',
    'LARP_LOW_LATENCY',
    'LARP_COPY_QUEUE_OPT',
    'LARP_VRAM_OPT',
    'LARP_ASYNC_COMPUTE',
    'LARP_OPT_BARRIERS',
    'LARP_BARRIER_OPT',
    'LARP_PSO_PRELOAD_GRAPHICS',
    'LARP_PRECOMPILE_MODE',
    'LARP_BLAS_COMPACT',
    'LARP_SHADOW_POOL',
    'LARP_HEAPFEED_COALESCE',
    'LARP_PSO_CONTENT_CACHE',
    'LARP_DESCRIPTOR_STRIPES',
    'LARP_OPT_SKIP_UNTOUCHED_LISTS',
    'LARP_DEVICE_TYPE',
    'LARP_TITLE_MEM_MB',
    'LARP_TEX_POOL_MB',
    'LARP_ENGINE_TUNING',
    'LARP_GPU_SHADER_TOP'
)) {
    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
}

$env:LARP_CACHE_DIR                = $resolvedCacheDir
$env:LARP_DLSS_PATH                = $ngxDir
$env:LARP_SHADER_REPLACE           = $shaderDir
if ($effShaderQuality -eq 'fast') {
    $env:LARP_SHADER_REPLACE_FAST  = $shaderFastDir
}
$env:LARP_RESOLUTION               = $Resolution
$env:LARP_FG_BACKEND               = $FgBackend
if (-not [string]::IsNullOrWhiteSpace($slFoundDir)) {
    $env:LARP_STREAMLINE_DIR       = $slFoundDir
}
$env:LARP_REFLEX                   = $effReflex
$env:LARP_REFLEX_SLEEP             = if ($NoReflexSleep) { '0' } else { '1' }
$env:LARP_LOW_LATENCY              = if ($NoLowLatency) { '0' } else { '1' }
$env:LARP_COPY_QUEUE_OPT           = if ($NoCopyQueueOpt) { '0' } else { '1' }
$env:LARP_CORES                    = 'fast'
$env:LARP_WATCH_REGION_CACHE       = if ($NoWatchCache) { '0' } else { '1' }
$env:LARP_SHADER_QUALITY           = $effShaderQuality
$env:LARP_SHADER_OPT_EXT           = if ($NoShaderOptExt) { '0' } else { '1' }
$env:LARP_SHADER_QUAD_OP           = if ($effQuadOp) { '1' } else { '0' }
$env:LARP_SHADER_FAST_MATH         = if ($effFastMath) { '1' } else { '0' }
$env:LARP_SHADER_FP16              = if ($effFp16) { '1' } else { '0' }
$env:LARP_SHADER_NATIVE_FP16       = if ($effNativeFp16) { '1' } else { '0' }
$env:LARP_SHADER_VGPR_OPT          = if ($NoVgprOpt) { '0' } else { '1' }
$env:LARP_VRAM_OPT                 = if ($effVramOpt) { '1' } else { '0' }
$env:LARP_ASYNC_COMPUTE            = if ($effAsyncCompute) { '1' } else { '0' }
$env:LARP_OPT_BARRIERS             = if ($effOptBarriers) { '1' } else { '0' }
$env:LARP_BARRIER_OPT              = $env:LARP_OPT_BARRIERS
$env:LARP_PSO_PRELOAD_GRAPHICS     = if ($NoPsoPreload) { '0' } else { '1' }
$env:LARP_PRECOMPILE_MODE          = $PrecompileMode
$env:LARP_BLAS_COMPACT             = if ($NoBlasCompact) { '0' } else { '1' }
$env:LARP_RT_QUALITY               = $effRtQuality
$env:LARP_SHADOW_POOL              = if ($NoShadowPool) { '0' } else { '1' }
$env:LARP_HEAPFEED_COALESCE        = if ($NoHeapFeedCoalesce) { '0' } else { '1' }
$env:LARP_PSO_CONTENT_CACHE        = if ($NoPsoContentCache) { '0' } else { '1' }
$env:LARP_DESCRIPTOR_STRIPES       = [string]$DescriptorStripes
$env:LARP_OPT_SKIP_UNTOUCHED_LISTS = if ($NoSkipUntouchedLists) { '0' } else { '1' }
$effConsoleCli = if ($PSBoundParameters.ContainsKey('ConsoleProfile')) {
    if ($ConsoleProfile -eq 'series_s') { 'series-s' } else { 'series-x' }
} elseif ($PSBoundParameters.ContainsKey('Console')) {
    $Console
} else {
    if ($ConsoleProfile -eq 'series_s') { 'series-s' } else { 'series-x' }
}
$effDeviceType = if ($effConsoleCli -eq 'series-s') { 'series_s' } else { 'series_x' }
$env:LARP_DEVICE_TYPE              = $effDeviceType
if ($TitleMemMb -gt 0) {
    $env:LARP_TITLE_MEM_MB         = [string]$TitleMemMb
}
if ($TexPoolMb -gt 0) {
    $env:LARP_TEX_POOL_MB          = [string]$TexPoolMb
}
$env:LARP_ENGINE_TUNING            = $EngineTuning
if (-not [string]::IsNullOrWhiteSpace($ShaderOptMask)) {
    $env:LARP_SHADER_OPT_EXT_MASK  = $ShaderOptMask.Trim()
}
if ($GpuTop) {
    $env:LARP_GPU_SHADER_TOP       = '1'
}

if ($effUpscale -ne 'off' -and $effUpscale -ne 'native') {
    $env:LARP_UPSCALER       = 'dlss'
    $env:LARP_UPSCALER_SCALE = $scaleMap[$effUpscale]
} else {
    $env:LARP_UPSCALER = 'off'
}

if ($effFg -ne 'off') {
    if ($env:LARP_UPSCALER -eq 'off') {
        Write-Warning 'DLSS Frame Generation requires an active layer upscaler (DLSS/DLAA); disabling FG.'
        $env:LARP_FRAME_GENERATION = 'off'
    } else {
        $env:LARP_FRAME_GENERATION = $effFg
        $env:LARP_FRAME_GENERATOR  = 'dlss'
    }
} else {
    $env:LARP_FRAME_GENERATION = 'off'
}

if (-not [string]::IsNullOrWhiteSpace($TexDetail)) {
    $env:LARP_TEXTURE_DETAIL = $TexDetail
}
if ($effVramTrimPct -gt 0) {
    $env:LARP_VRAM_TRIM_PCT = [string]$effVramTrimPct
}
if ($TexStageMb -gt 0) {
    $env:LARP_TEX_STAGE_MB = [string]$TexStageMb
}
if ($TexHeapBlockMb -gt 0) {
    $env:LARP_TEXHEAP_BLOCK_MB = [string]$TexHeapBlockMb
}
if ($SubrenderThreads -gt 0) {
    $env:LARP_SUBRENDER_THREADS = [string]$SubrenderThreads
}
if (-not [string]::IsNullOrWhiteSpace($RtProfile) -and $RtProfile -ne 'default') {
    $env:LARP_RT_PROFILE = $RtProfile
}

$cliArgs = @(
    'run',
    $gameExe,
    '--console', $effConsoleCli
)
if ($CardBudget -gt 0) {
    $cliArgs += @('--card-budget', [string]$CardBudget)
}
if ($StreamBudget -gt 0) {
    $cliArgs += @('--stream-budget', [string]$StreamBudget)
}
$cliArgs += '--execute'

$budgetLabel  = if ($CardBudget -gt 0) { "${CardBudget}MB" } else { 'auto-DXGI' }
$trimLabel    = if ($effVramTrimPct -gt 0) { "${effVramTrimPct}%" } else { 'auto' }
$stageLabel   = if ($TexStageMb -gt 0) { "${TexStageMb}MB" } else { 'auto' }
$subLabel     = if ($SubrenderThreads -gt 0) { [string]$SubrenderThreads } else { 'auto' }
$rtLabel      = if (-not [string]::IsNullOrWhiteSpace($RtProfile)) { $RtProfile } else { 'default' }
$optMaskLabel = if (-not [string]::IsNullOrWhiteSpace($ShaderOptMask)) { $ShaderOptMask.Trim() } else { 'auto (0xbf)' }
$gpuLabel     = if (-not [string]::IsNullOrWhiteSpace($gpuName)) { "$gpuName (${gpuVramMb} MiB)" } else { 'unknown' }

Write-Host "[CNF Build] Exe: $gameExe | GPU: $gpuLabel" -ForegroundColor Cyan
Write-Host "[CNF Build] Runner=$exeName, Profile=$Profile, ConsoleProfile=$effDeviceType, TitleMemMb=$TitleMemMb, TexPoolMb=$TexPoolMb, EngineTuning=$EngineTuning, Res=$Resolution, Upscale=$effUpscale, FG=$($env:LARP_FRAME_GENERATION) (Backend=$($env:LARP_FG_BACKEND)), Reflex=$($env:LARP_REFLEX), LowLatency=$($env:LARP_LOW_LATENCY), CardBudget=$budgetLabel, WatchCache=$($env:LARP_WATCH_REGION_CACHE)" -ForegroundColor Cyan
Write-Host "[CNF Build] Tuning: VramTrim=$trimLabel, VramOpt=$($env:LARP_VRAM_OPT), CopyQueueOpt=$($env:LARP_COPY_QUEUE_OPT), AsyncCompute=$($env:LARP_ASYNC_COMPUTE), TexStage=$stageLabel, Subrender=$subLabel, RtQuality=$effRtQuality (RtProfile=$rtLabel), ShaderQuality=$effShaderQuality, ShaderOptExt=$($env:LARP_SHADER_OPT_EXT) (mask=$optMaskLabel, QuadOp=$($env:LARP_SHADER_QUAD_OP), FastMath=$($env:LARP_SHADER_FAST_MATH), FP16=$($env:LARP_SHADER_FP16), NativeFP16=$($env:LARP_SHADER_NATIVE_FP16), VgprOpt=$($env:LARP_SHADER_VGPR_OPT)), OptBarriers=$($env:LARP_OPT_BARRIERS), PsoPreload=$($env:LARP_PSO_PRELOAD_GRAPHICS) (Precompile=$($env:LARP_PRECOMPILE_MODE)), BlasCompact=$($env:LARP_BLAS_COMPACT), ShadowPool=$($env:LARP_SHADOW_POOL), HeapFeedCoalesce=$($env:LARP_HEAPFEED_COALESCE), PsoCache=$($env:LARP_PSO_CONTENT_CACHE), Stripes=$($env:LARP_DESCRIPTOR_STRIPES), SkipUntouched=$($env:LARP_OPT_SKIP_UNTOUCHED_LISTS), GpuTop=$($GpuTop.IsPresent)" -ForegroundColor DarkGray
if ($useDiag) {
    Write-Warning 'Diagnostic runner (larp-diag.exe / -GpuTop) adds heavy CPU recording & timestamp query overhead; omit -GpuTop/-Diag for real FPS and smooth gameplay.'
}
if ($StreamBudget -gt 0) {
    Write-Host "[CNF Build] StreamBudget=${StreamBudget}MB" -ForegroundColor DarkGray
}
if (-not [string]::IsNullOrWhiteSpace($TexDetail)) {
    Write-Host "[CNF Build] TexDetail='$TexDetail'" -ForegroundColor DarkGray
}
Write-Host "[CNF Build] Runtime -> $runtimeDir | NGX -> $ngxDir | Cache -> $resolvedCacheDir | Log -> $logFile" -ForegroundColor DarkGray

# PowerShell 5.1 throws NativeCommandError on stderr output under Stop; stream both streams cleanly.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $larpExe @cliArgs 2>&1 |
        ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.ToString() } else { $_ }
        } |
        Tee-Object -FilePath $logFile
    exit $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}
