<#
.SYNOPSIS
    Launches GTA VI through CNF Build (larp.exe / larp-diag.exe) with scalable multi-GPU profiles.
.EXAMPLE
    .\scripts\play-larp.ps1 -GameDir "C:\Ruta\A\Tu\Juego" -Profile performance
    .\scripts\play-larp.ps1 -GameDir "C:\Ruta\A\Tu\Juego" -Profile balanced
    .\scripts\play-larp.ps1 -GameDir "C:\Ruta\A\Tu\Juego" -Profile native
    .\scripts\play-larp.ps1 -GameDir "C:\Ruta\A\Tu\Juego" -CacheDir "D:\ValkyrieCache" -Profile performance
    .\scripts\play-larp.ps1 -Profile balanced -UpscaleMode native -Fg off
#>
param(
    [Alias('GamePath')][string]$GameDir = '',
    [string]$CacheDir = '',
    [string]$Exe = '',
    [ValidateSet('native', 'ultra', 'balanced', 'performance', 'stable')][string]$Profile = 'native',
    [ValidateSet('series-s', 'series-x')][string]$Console = 'series-s',
    [ValidateSet('3840x2160', '2560x1440', '1920x1080', '1664x936', '1280x720')][string]$Resolution = '1920x1080',
    [ValidateSet('native', 'dlaa', 'quality', 'balanced', 'performance', 'off')][string]$UpscaleMode = 'native',
    [ValidateSet('quality', 'balanced', 'performance', 'dlaa', 'off')][string]$Dlss = 'off',
    [ValidateSet('2x', 'off')][string]$Fg = 'off',
    [ValidateSet('on', 'boost', 'off')][string]$Reflex = 'on',
    [ValidateRange(0, 65536)][int]$CardBudget = 0,
    [ValidateRange(0, 65536)][int]$StreamBudget = 0,
    [AllowEmptyString()][ValidateSet('', 'full', '1 level down', '2 levels down', '0', '1', '2')][string]$TexDetail = '',
    [ValidateScript({ $_ -eq 0 -or ($_ -ge 50 -and $_ -le 95) })][int]$VramTrimPct = 0,
    [ValidateScript({ $_ -eq 0 -or ($_ -ge 16 -and $_ -le 1024) })][int]$TexStageMb = 0,
    [ValidateScript({ $_ -eq 0 -or ($_ -ge 1 -and $_ -le 8) })][int]$SubrenderThreads = 0,
    [AllowEmptyString()][ValidateSet('', 'default', 'balanced', 'light', 'minimal')][string]$RtProfile = '',
    [ValidateSet('full', 'balanced', 'fast')][string]$RtQuality = 'full',
    [ValidateSet('default', 'fast')][string]$ShaderQuality = 'default',
    [ValidateSet('hot', 'all', 'lazy')][string]$PrecompileMode = 'hot',
    [switch]$NoShaderOptExt,
    [switch]$NoShaderQuadOp,
    [switch]$NoFastShaderMath,
    [switch]$ShaderFp16,
    [switch]$NoShaderFp16,
    [switch]$NativeFp16,
    [switch]$NoNativeFp16,
    [switch]$NoVgprOpt,
    [switch]$NoLowLatency,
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
    [AllowEmptyString()][string]$ShaderOptMask = '',
    [switch]$GpuTop,
    [switch]$NoWatchCache,
    [switch]$Diag
)

$ErrorActionPreference = 'Stop'

# Resolve profile defaults; any explicitly passed parameter overrides the profile.
$profileTable = @{
    native      = @{ ShaderQuality = 'default'; FastMath = $false; Fp16 = $false; NativeFp16 = $false; QuadOp = $true;  RtQuality = 'full';     Upscale = 'native';   Fg = 'off'; Reflex = 'on'    }
    ultra       = @{ ShaderQuality = 'default'; FastMath = $false; Fp16 = $false; NativeFp16 = $false; QuadOp = $true;  RtQuality = 'full';     Upscale = 'dlaa';     Fg = 'off'; Reflex = 'on'    }
    balanced    = @{ ShaderQuality = 'fast';    FastMath = $true;  Fp16 = $false; NativeFp16 = $false; QuadOp = $true;  RtQuality = 'balanced'; Upscale = 'quality';  Fg = '2x';  Reflex = 'boost' }
    performance = @{ ShaderQuality = 'fast';    FastMath = $true;  Fp16 = $true;  NativeFp16 = $true;  QuadOp = $true;  RtQuality = 'fast';     Upscale = 'balanced'; Fg = '2x';  Reflex = 'boost' }
    stable      = @{ ShaderQuality = 'fast';    FastMath = $true;  Fp16 = $true;  NativeFp16 = $true;  QuadOp = $true;  RtQuality = 'fast';     Upscale = 'balanced'; Fg = '2x';  Reflex = 'boost' }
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

$useDiag    = $Diag -or $GpuTop
$exeName    = if ($useDiag) { 'larp-diag.exe' } else { 'larp.exe' }
$larpExe    = Join-Path $runtimeDir $exeName
$d3d12Core  = Join-Path $runtimeDir 'D3D12\D3D12Core.dll'
$ngxDir     = Join-Path $runtimeDir 'ngx'
$nvngxDlss  = Join-Path $ngxDir 'nvngx_dlss.dll'
$nvngxDlssg = Join-Path $ngxDir 'nvngx_dlssg.dll'
$shaderDir  = Join-Path $runtimeDir 'shader-replace'
$shaderFastDir = Join-Path $runtimeDir 'shader-replace-fast'
$logFile    = Join-Path $baseRoot 'log_larp.txt'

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

# Resolve cache directory (default: sibling 'Cache' next to Valkyrie, or existing ancestor Cache\pipelines).
if (-not [string]::IsNullOrWhiteSpace($CacheDir)) {
    $resolvedCacheDir = $CacheDir.Trim()
} else {
    $siblingCache = if ($parentRoot) { Join-Path $parentRoot 'Cache' } else { Join-Path $baseRoot 'Cache' }
    $grandParent = if ($parentRoot) { Split-Path -Parent $parentRoot } else { $null }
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

# Resolve game executable from -GameDir, -Exe, or relative sibling 'Juego' folder.
$gameTarget = ''
if (-not [string]::IsNullOrWhiteSpace($GameDir)) {
    $gameTarget = $GameDir.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($Exe)) {
    $gameTarget = $Exe.Trim()
} else {
    $grandParent = if ($parentRoot) { Split-Path -Parent $parentRoot } else { $null }
    $autoCandidates = @()
    if ($parentRoot) { $autoCandidates += (Join-Path $parentRoot 'Juego\game_scarlett_master.exe') }
    if ($grandParent) { $autoCandidates += (Join-Path $grandParent 'Juego\game_scarlett_master.exe') }
    foreach ($cand in $autoCandidates) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            $gameTarget = $cand
            break
        }
    }
}
if ([string]::IsNullOrWhiteSpace($gameTarget)) {
    throw "No se especifico la ruta del juego. Edita GAME_DIR en INICIAR-VALKYRIE.bat o pasa -GameDir `"C:\Ruta\A\Tu\Juego`"."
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
    'LARP_REFLEX',
    'LARP_CORES',
    'LARP_TEXTURE_DETAIL',
    'LARP_WATCH_REGION_CACHE',
    'LARP_VRAM_TRIM_PCT',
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
    'LARP_GPU_SHADER_TOP'
)) {
    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
}

$env:LARP_CACHE_DIR            = $resolvedCacheDir
$env:LARP_DLSS_PATH            = $ngxDir
$env:LARP_SHADER_REPLACE       = $shaderDir
if ($effShaderQuality -eq 'fast') {
    $env:LARP_SHADER_REPLACE_FAST = $shaderFastDir
}
$env:LARP_RESOLUTION           = $Resolution
$env:LARP_REFLEX               = $effReflex
$env:LARP_LOW_LATENCY          = if ($NoLowLatency) { '0' } else { '1' }
$env:LARP_COPY_QUEUE_OPT       = if ($NoCopyQueueOpt) { '0' } else { '1' }
$env:LARP_CORES                = 'fast'
$env:LARP_WATCH_REGION_CACHE   = if ($NoWatchCache) { '0' } else { '1' }
$env:LARP_SHADER_QUALITY       = $effShaderQuality
$env:LARP_SHADER_OPT_EXT       = if ($NoShaderOptExt) { '0' } else { '1' }
$env:LARP_SHADER_QUAD_OP       = if ($effQuadOp) { '1' } else { '0' }
$env:LARP_SHADER_FAST_MATH     = if ($effFastMath) { '1' } else { '0' }
$env:LARP_SHADER_FP16          = if ($effFp16) { '1' } else { '0' }
$env:LARP_SHADER_NATIVE_FP16   = if ($effNativeFp16) { '1' } else { '0' }
$env:LARP_SHADER_VGPR_OPT      = if ($NoVgprOpt) { '0' } else { '1' }
$env:LARP_VRAM_OPT             = if ($effVramOpt) { '1' } else { '0' }
$env:LARP_ASYNC_COMPUTE        = if ($effAsyncCompute) { '1' } else { '0' }
$env:LARP_OPT_BARRIERS         = if ($effOptBarriers) { '1' } else { '0' }
$env:LARP_BARRIER_OPT          = $env:LARP_OPT_BARRIERS
$env:LARP_PSO_PRELOAD_GRAPHICS = if ($NoPsoPreload) { '0' } else { '1' }
$env:LARP_PRECOMPILE_MODE      = $PrecompileMode
$env:LARP_BLAS_COMPACT         = if ($NoBlasCompact) { '0' } else { '1' }
$env:LARP_RT_QUALITY           = $effRtQuality
$env:LARP_SHADOW_POOL          = if ($NoShadowPool) { '0' } else { '1' }
$env:LARP_HEAPFEED_COALESCE    = if ($NoHeapFeedCoalesce) { '0' } else { '1' }
$env:LARP_PSO_CONTENT_CACHE    = if ($NoPsoContentCache) { '0' } else { '1' }
if (-not [string]::IsNullOrWhiteSpace($ShaderOptMask)) {
    $env:LARP_SHADER_OPT_EXT_MASK = $ShaderOptMask.Trim()
}
if ($GpuTop) {
    $env:LARP_GPU_SHADER_TOP = '1'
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
if ($VramTrimPct -gt 0) {
    $env:LARP_VRAM_TRIM_PCT = [string]$VramTrimPct
}
if ($TexStageMb -gt 0) {
    $env:LARP_TEX_STAGE_MB = [string]$TexStageMb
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
    '--console', $Console
)
if ($CardBudget -gt 0) {
    $cliArgs += @('--card-budget', [string]$CardBudget)
}
if ($StreamBudget -gt 0) {
    $cliArgs += @('--stream-budget', [string]$StreamBudget)
}
$cliArgs += '--execute'

$budgetLabel = if ($CardBudget -gt 0) { "${CardBudget}MB" } else { 'auto-DXGI' }
$trimLabel   = if ($VramTrimPct -gt 0) { "${VramTrimPct}%" } else { 'auto' }
$stageLabel  = if ($TexStageMb -gt 0) { "${TexStageMb}MB" } else { 'auto' }
$subLabel    = if ($SubrenderThreads -gt 0) { [string]$SubrenderThreads } else { 'auto' }
$rtLabel      = if (-not [string]::IsNullOrWhiteSpace($RtProfile)) { $RtProfile } else { 'default' }
$optMaskLabel = if (-not [string]::IsNullOrWhiteSpace($ShaderOptMask)) { $ShaderOptMask.Trim() } else { 'auto (0xbf)' }

Write-Host "[CNF Build] Exe: $gameExe" -ForegroundColor Cyan
Write-Host "[CNF Build] Runner=$exeName, Profile=$Profile, Console=$Console, Res=$Resolution, Upscale=$effUpscale, FG=$($env:LARP_FRAME_GENERATION), Reflex=$($env:LARP_REFLEX), LowLatency=$($env:LARP_LOW_LATENCY), CardBudget=$budgetLabel, WatchCache=$($env:LARP_WATCH_REGION_CACHE)" -ForegroundColor Cyan
Write-Host "[CNF Build] Tuning: VramTrim=$trimLabel, VramOpt=$($env:LARP_VRAM_OPT), CopyQueueOpt=$($env:LARP_COPY_QUEUE_OPT), AsyncCompute=$($env:LARP_ASYNC_COMPUTE), TexStage=$stageLabel, Subrender=$subLabel, RtQuality=$effRtQuality (RtProfile=$rtLabel), ShaderQuality=$effShaderQuality, ShaderOptExt=$($env:LARP_SHADER_OPT_EXT) (mask=$optMaskLabel, QuadOp=$($env:LARP_SHADER_QUAD_OP), FastMath=$($env:LARP_SHADER_FAST_MATH), FP16=$($env:LARP_SHADER_FP16), NativeFP16=$($env:LARP_SHADER_NATIVE_FP16), VgprOpt=$($env:LARP_SHADER_VGPR_OPT)), OptBarriers=$($env:LARP_OPT_BARRIERS), PsoPreload=$($env:LARP_PSO_PRELOAD_GRAPHICS) (Precompile=$($env:LARP_PRECOMPILE_MODE)), BlasCompact=$($env:LARP_BLAS_COMPACT), ShadowPool=$($env:LARP_SHADOW_POOL), HeapFeedCoalesce=$($env:LARP_HEAPFEED_COALESCE), PsoCache=$($env:LARP_PSO_CONTENT_CACHE), GpuTop=$($GpuTop.IsPresent)" -ForegroundColor DarkGray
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
