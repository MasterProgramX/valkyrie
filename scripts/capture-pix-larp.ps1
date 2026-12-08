<#
.SYNOPSIS
    Prepares and runs Microsoft PIX 2612.02 GPU frame captures for CNF Build (larp.exe)
    with full profile alignment to play-larp.ps1, saving captures to `Cache\pix-captures\`.
.EXAMPLE
    .\scripts\capture-pix-larp.ps1 -Profile performance -HotkeyCapture -DryRun
    .\scripts\capture-pix-larp.ps1 -Profile performance -HotkeyCapture
    .\scripts\capture-pix-larp.ps1 -Profile performance -ProgrammaticCapture -DryRun
    .\scripts\capture-pix-larp.ps1 -Profile performance -LaunchPix
    .\scripts\capture-pix-larp.ps1 -AnalyzeLatest
#>
param(
    [string]$GameExe = $(if ($env:LARP_GAME_DIR) { Join-Path $env:LARP_GAME_DIR 'game_scarlett_master.exe' } else { '' }),
    [ValidateSet('native', 'ultra', 'balanced', 'performance')][string]$Profile = 'balanced',
    [ValidateSet('series-s', 'series-x')][string]$Console = 'series-s',
    [ValidateSet('3840x2160', '2560x1440', '1920x1080', '1664x936', '1280x720')][string]$Resolution = '1920x1080',
    [ValidateSet('auto', 'quality', 'balanced', 'performance', 'dlaa', 'off')][string]$Dlss = 'auto',
    [ValidateSet('auto', '2x', 'off')][string]$Fg = 'auto',
    [ValidateSet('auto', 'on', 'boost', 'off')][string]$Reflex = 'auto',
    [string]$CapturesDir = $(if ($env:LARP_CACHE_DIR) { Join-Path $env:LARP_CACHE_DIR 'pix-captures' } else { Join-Path (Split-Path -Parent $PSScriptRoot) 'Cache\pix-captures' }),
    [string]$DebugShadersDir = $(Join-Path (Split-Path -Parent $PSScriptRoot) 'target\shader-debug'),
    [ValidateRange(0, 3600)][int]$AfterSeconds = 0,
    [ValidateRange(1, 30)][int]$Frames = 1,
    [switch]$NoFastShaderMath,
    [switch]$NoNativeFp16,
    [switch]$NoVgprOpt,
    [switch]$NoLowLatency,
    [switch]$NoCopyQueueOpt,
    [switch]$LaunchPix,
    [switch]$HotkeyCapture,
    [switch]$ProgrammaticCapture,
    [switch]$OpenPix,
    [switch]$AnalyzeLatest,
    [string[]]$Counters = @('*Duration*', '*Start*Time*'),
    [ValidateRange(1, 500)][int]$TopEvents = 25,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

$baseRoot   = Split-Path -Parent $PSScriptRoot
$distDir    = Join-Path $baseRoot 'dist'
$releaseDir = Join-Path $baseRoot 'target\release'
if (Test-Path -LiteralPath (Join-Path $distDir 'larp.exe') -PathType Leaf) {
    $runtimeDir = $distDir
} elseif (Test-Path -LiteralPath (Join-Path $releaseDir 'larp.exe') -PathType Leaf) {
    $runtimeDir = $releaseDir
} else {
    throw "larp.exe not found under '$distDir' or '$releaseDir'."
}

$larpExe       = Join-Path $runtimeDir 'larp.exe'
$ngxDir        = Join-Path $runtimeDir 'ngx'
$shaderDir     = Join-Path $runtimeDir 'shader-replace'
$shaderFastDir = Join-Path $runtimeDir 'shader-replace-fast'

foreach ($req in @($larpExe, (Join-Path $runtimeDir 'D3D12\D3D12Core.dll'), $shaderDir, $shaderFastDir)) {
    if (-not (Test-Path -LiteralPath $req)) {
        throw "Required CNF Build runtime asset missing: $req"
    }
}
if (-not (Test-Path -LiteralPath $GameExe -PathType Leaf)) {
    throw "Game executable not found: $GameExe"
}

if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path $CapturesDir | Out-Null
}

function Find-PixTool {
    param([string]$BinaryName)
    $hits = @()
    foreach ($root in @(
        'E:\Tools\PIX',
        'C:\Program Files\Microsoft PIX',
        'C:\Program Files (x86)\Microsoft PIX',
        (Join-Path $env:LOCALAPPDATA 'Microsoft\PIX')
    )) {
        if ($root -and (Test-Path -LiteralPath $root -PathType Container)) {
            $hits += Get-ChildItem -Path $root -Recurse -Depth 3 -Filter $BinaryName -ErrorAction SilentlyContinue
        }
    }
    return ($hits | Sort-Object FullName | Select-Object -Last 1)
}

# Escapes a string inside double quotes according to Windows CommandLineToArgvW rules.
function ConvertTo-Win32QuotedValue {
    param([Parameter(Mandatory = $true)][AllowEmptyString()][string]$Inner)
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('"')
    $backslashes = 0
    for ($i = 0; $i -lt $Inner.Length; $i++) {
        $ch = $Inner[$i]
        if ($ch -eq '\') {
            $backslashes++
        } elseif ($ch -eq '"') {
            if ($backslashes -gt 0) {
                [void]$sb.Append('\', $backslashes * 2)
                $backslashes = 0
            }
            [void]$sb.Append('\"')
        } else {
            if ($backslashes -gt 0) {
                [void]$sb.Append('\', $backslashes)
                $backslashes = 0
            }
            [void]$sb.Append($ch)
        }
    }
    if ($backslashes -gt 0) {
        [void]$sb.Append('\', $backslashes * 2)
    }
    [void]$sb.Append('"')
    return $sb.ToString()
}

# Escapes a single argument for pixtool.exe 2612.02 + CommandLineToArgvW:
# - Options of the form `--flag=value` quote ONLY the value (`--flag="value"`),
#   because pixtool rejects `"--flag=value"` with `Unknown option`.
# - Positional arguments (paths to .exe/.wpix/.csv) use standard full quoting.
function ConvertTo-Win32Arg {
    param([Parameter(Mandatory = $true)][AllowEmptyString()][string]$Value)
    if ($Value.Length -eq 0) {
        return '""'
    }
    if ($Value -match '^(--[A-Za-z0-9-]+)=(.*)$') {
        $flag = $Matches[1]
        $rhs  = $Matches[2]
        if ($rhs.Length -eq 0 -or $rhs -match '[\s"=]') {
            return ("{0}={1}" -f $flag, (ConvertTo-Win32QuotedValue -Inner $rhs))
        }
        return $Value
    }
    if ($Value -notmatch '[\s"]') {
        return $Value
    }
    return (ConvertTo-Win32QuotedValue -Inner $Value)
}

function Join-Win32Argv {
    param([Parameter(Mandatory = $true)][string[]]$ArgList)
    $parts = @()
    foreach ($a in $ArgList) {
        $parts += (ConvertTo-Win32Arg -Value $a)
    }
    return ($parts -join ' ')
}

function Invoke-NativeWithArgv {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$ArgList,
        [switch]$NoWait
    )
    $argString = Join-Win32Argv -ArgList $ArgList
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = $argString
    $psi.UseShellExecute = $false
    $proc = [System.Diagnostics.Process]::Start($psi)
    if (-not $proc) {
        throw "Failed to start process: $FilePath"
    }
    if ($NoWait) {
        return $proc
    }
    $proc.WaitForExit()
    return $proc.ExitCode
}

$scaleMap = @{
    quality     = '0.667'
    balanced    = '0.58'
    performance = '0.5'
    dlaa        = '1.0'
}

# Aligned 1:1 with scripts/play-larp.ps1
$profileDefaults = @{
    native      = @{ ShaderQuality = 'default'; FastMath = '0'; Fp16 = '0'; NativeFp16 = '0'; RtQuality = 'full';     Dlss = 'off';      Fg = 'off'; Reflex = 'on'    }
    ultra       = @{ ShaderQuality = 'default'; FastMath = '0'; Fp16 = '0'; NativeFp16 = '0'; RtQuality = 'full';     Dlss = 'dlaa';     Fg = 'off'; Reflex = 'on'    }
    balanced    = @{ ShaderQuality = 'fast';    FastMath = '1'; Fp16 = '0'; NativeFp16 = '0'; RtQuality = 'balanced'; Dlss = 'quality';  Fg = '2x';  Reflex = 'boost' }
    performance = @{ ShaderQuality = 'fast';    FastMath = '1'; Fp16 = '1'; NativeFp16 = '1'; RtQuality = 'fast';     Dlss = 'balanced'; Fg = '2x';  Reflex = 'boost' }
}
$pCfg      = $profileDefaults[$Profile]
$effDlss   = if ($Dlss   -eq 'auto') { $pCfg.Dlss   } else { $Dlss   }
# In -HotkeyCapture mode, default FG/Reflex/LowLatency to off (unless explicitly overridden)
# to avoid shim conflicts with PIX GPU capture.
$effFg     = if ($Fg     -ne 'auto') { $Fg     } elseif ($HotkeyCapture) { 'off' } else { $pCfg.Fg     }
$effReflex = if ($Reflex -ne 'auto') { $Reflex } elseif ($HotkeyCapture) { 'off' } else { $pCfg.Reflex }
$effLowLat = if ($NoLowLatency -or $HotkeyCapture) { '0' } else { '1' }

# Build ordered env table so both WinPix.exe (inherited env) and pixtool launch (--setenv) match 1:1.
$larpEnv = [ordered]@{
    LARP_DLSS_PATH            = $ngxDir
    LARP_RESOLUTION           = $Resolution
    LARP_REFLEX               = $effReflex
    LARP_LOW_LATENCY          = $effLowLat
    LARP_COPY_QUEUE_OPT       = if ($NoCopyQueueOpt) { '0' } else { '1' }
    LARP_CORES                = 'fast'
    LARP_WATCH_REGION_CACHE   = '1'
    LARP_SHADER_QUALITY       = $pCfg.ShaderQuality
    LARP_SHADER_REPLACE       = $shaderDir
    LARP_SHADER_REPLACE_FAST  = $shaderFastDir
    LARP_SHADER_OPT_EXT       = '1'
    LARP_SHADER_QUAD_OP       = '1'
    LARP_SHADER_FAST_MATH     = if ($NoFastShaderMath) { '0' } else { $pCfg.FastMath }
    LARP_SHADER_FP16          = $pCfg.Fp16
    LARP_SHADER_NATIVE_FP16   = if ($NoNativeFp16) { '0' } else { $pCfg.NativeFp16 }
    LARP_SHADER_VGPR_OPT      = if ($NoVgprOpt) { '0' } else { '1' }
    LARP_VRAM_OPT             = '1'
    LARP_ASYNC_COMPUTE        = '1'
    LARP_OPT_BARRIERS         = '1'
    LARP_BARRIER_OPT          = '1'
    LARP_PSO_PRELOAD_GRAPHICS = '1'
    LARP_PRECOMPILE_MODE      = 'hot'
    LARP_BLAS_COMPACT         = '1'
    LARP_RT_QUALITY           = $pCfg.RtQuality
    LARP_SHADOW_POOL          = '1'
    LARP_HEAPFEED_COALESCE    = '1'
    LARP_PSO_CONTENT_CACHE    = '1'
}
if ($HotkeyCapture) {
    $larpEnv['LARP_PIX_HOTKEY'] = '1'
}

if ($effDlss -ne 'off') {
    $larpEnv['LARP_UPSCALER']       = 'dlss'
    $larpEnv['LARP_UPSCALER_SCALE'] = $scaleMap[$effDlss]
} else {
    $larpEnv['LARP_UPSCALER'] = 'off'
}
if ($effFg -ne 'off' -and $effDlss -ne 'off') {
    $larpEnv['LARP_FRAME_GENERATION'] = $effFg
    $larpEnv['LARP_FRAME_GENERATOR']  = 'dlss'
} else {
    $larpEnv['LARP_FRAME_GENERATION'] = 'off'
}

# Clear any stale LARP_UPSCALER_SCALE / LARP_FRAME_GENERATOR before applying profile env.
foreach ($stale in @('LARP_UPSCALER_SCALE', 'LARP_FRAME_GENERATOR')) {
    Remove-Item "Env:$stale" -ErrorAction SilentlyContinue
}
foreach ($kv in $larpEnv.GetEnumerator()) {
    Set-Item -Path ("Env:{0}" -f $kv.Key) -Value $kv.Value
}

$stamp      = Get-Date -Format 'yyyyMMdd-HHmmss'
$captureOut = Join-Path $CapturesDir "larp-$Profile-$stamp.wpix"
$larpArgs   = "run `"$GameExe`" --console $Console --execute"

$winPix  = Find-PixTool -BinaryName 'WinPix.exe'
$pixTool = Find-PixTool -BinaryName 'pixtool.exe'

if ($AnalyzeLatest) {
    if (-not $pixTool) {
        throw "pixtool.exe not found under E:\Tools\PIX or Program Files; cannot analyze .wpix captures."
    }
    $latest = Get-ChildItem -LiteralPath $CapturesDir -Filter '*.wpix' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime | Select-Object -Last 1
    $counterArgs = @()
    foreach ($pat in $Counters) {
        if (-not [string]::IsNullOrWhiteSpace($pat)) {
            $counterArgs += ("--counters={0}" -f $pat)
        }
    }
    if (-not $latest) {
        if ($DryRun) {
            $sampleWpix = Join-Path $CapturesDir "larp-$Profile-sample.wpix"
            $sampleCsv  = Join-Path $CapturesDir "larp-$Profile-sample-events.csv"
            # pixtool 2612.02 requires save-event-list options (--counters=...) AFTER <filename>.
            $dryAnalyze = @('open-capture', $sampleWpix, 'save-event-list', $sampleCsv) + $counterArgs
            Write-Host "[PIX Analyze][DryRun] No .wpix found yet; command template:" -ForegroundColor Yellow
            Write-Host ("  `"{0}`" {1}" -f $pixTool.FullName, (Join-Win32Argv -ArgList $dryAnalyze)) -ForegroundColor White
            return
        }
        Write-Warning "No .wpix captures found in '$CapturesDir'. Run with -HotkeyCapture or -LaunchPix first."
        return
    }
    $csvOut = Join-Path $CapturesDir ($latest.BaseName + '-events.csv')
    $txtOut = Join-Path $CapturesDir ($latest.BaseName + '-top25.txt')
    $analyzeArgs = @('open-capture', $latest.FullName, 'save-event-list', $csvOut) + $counterArgs
    Write-Host "[PIX Analyze] Capture : $($latest.FullName)" -ForegroundColor Cyan
    if ($DryRun) {
        Write-Host "[PIX Analyze][DryRun] Command:" -ForegroundColor Yellow
        Write-Host ("  `"{0}`" {1}" -f $pixTool.FullName, (Join-Win32Argv -ArgList $analyzeArgs)) -ForegroundColor White
        return
    }
    Write-Host "[PIX Analyze] Exporting event list via pixtool.exe -> $csvOut" -ForegroundColor Cyan
    $rc = Invoke-NativeWithArgv -FilePath $pixTool.FullName -ArgList $analyzeArgs
    if ($rc -ne 0 -or -not (Test-Path -LiteralPath $csvOut -PathType Leaf)) {
        throw "pixtool open-capture / save-event-list failed (exit=$rc)."
    }
    $rows = @(Import-Csv -LiteralPath $csvOut -ErrorAction SilentlyContinue)
    if ($rows.Count -eq 0) {
        Write-Warning "Event list CSV is empty: $csvOut"
        return
    }
    $colNames = @($rows[0].PSObject.Properties.Name)
    $timeCol = $colNames | Where-Object { $_ -eq 'EOP to EOP Duration (ns)' } | Select-Object -First 1
    if (-not $timeCol) {
        $timeCol = $colNames | Where-Object { $_ -match 'Duration|GPU.*Time|Execution.*Time|NS|ns|ms' } | Select-Object -First 1
    }
    $nameCol = $colNames |
        Where-Object { $_ -match '^Name$|Event|Marker|Description' } |
        Select-Object -First 1
    if ($timeCol) {
        $ranked = $rows |
            Sort-Object { $v = 0.0; if ([double]::TryParse(($_.$timeCol -replace '[^0-9\.\-eE]', ''), [ref]$v)) { $v } else { -1.0 } } -Descending |
            Select-Object -First $TopEvents
        $lines = @("=== PIX Top $TopEvents Slowest GPU Events ($($latest.Name)) | SortCol=$timeCol ===")
        $rank = 0
        foreach ($r in $ranked) {
            $rank++
            $evName = if ($nameCol) { $r.$nameCol } else { '(event)' }
            $lines += ("#{0,2} | {1,-16} | {2}" -f $rank, $r.$timeCol, $evName)
        }
        $lines | Out-File -FilePath $txtOut -Encoding ascii
        $lines | ForEach-Object { Write-Host $_ -ForegroundColor Green }
        Write-Host "[PIX Analyze] Saved CSV=$csvOut | Summary=$txtOut" -ForegroundColor Cyan
    } else {
        Write-Host "[PIX Analyze] Exported $($rows.Count) events to $csvOut (no duration column detected automatically)." -ForegroundColor Yellow
    }
    return
}

Write-Host "[PIX Capture] Runtime       : $larpExe" -ForegroundColor Cyan
Write-Host "[PIX Capture] Profile       : $Profile (ShaderQuality=$($larpEnv['LARP_SHADER_QUALITY']), FastMath=$($larpEnv['LARP_SHADER_FAST_MATH']), FP16=$($larpEnv['LARP_SHADER_FP16']), NativeFP16=$($larpEnv['LARP_SHADER_NATIVE_FP16']), VgprOpt=$($larpEnv['LARP_SHADER_VGPR_OPT']), RT=$($larpEnv['LARP_RT_QUALITY']), Reflex=$($larpEnv['LARP_REFLEX']), LowLatency=$($larpEnv['LARP_LOW_LATENCY']), CopyQueueOpt=$($larpEnv['LARP_COPY_QUEUE_OPT']))" -ForegroundColor Cyan
Write-Host "[PIX Capture] Captures dir  : $CapturesDir" -ForegroundColor Cyan
Write-Host "[PIX Capture] Debug DXIL/PDB: $DebugShadersDir" -ForegroundColor DarkGray

if (-not $winPix -and -not $pixTool) {
    $installer = 'E:\Tools\Installers\PIX-2612.02-Installer-x64.exe'
    Write-Warning "Microsoft PIX is not installed yet under E:\Tools\PIX or Program Files."
    if (Test-Path -LiteralPath $installer -PathType Leaf) {
        Write-Host "Install in 1 click (elevated UAC prompt) with:" -ForegroundColor Yellow
        Write-Host "  Start-Process '$installer' -Verb RunAs" -ForegroundColor White
    } else {
        Write-Host "  winget install --id Microsoft.PIX --exact --source winget --location `"E:\Tools\PIX`"" -ForegroundColor White
    }
    return
}

function Build-PixLaunchArgs {
    param(
        [switch]$IncludeCapture,
        [switch]$UseProgrammaticCapture
    )
    # pixtool 2612.02 requires all options (--command-line, --working-directory, --setenv)
    # BEFORE the positional <exe> argument of `launch`.
    $argsList = @(
        'launch',
        "--command-line=$larpArgs",
        "--working-directory=$runtimeDir"
    )
    foreach ($kv in $larpEnv.GetEnumerator()) {
        $argsList += ("--setenv={0}={1}" -f $kv.Key, $kv.Value)
    }
    $argsList += $larpExe
    if ($UseProgrammaticCapture) {
        $argsList += 'programmatic-capture'
        if ($OpenPix) {
            $argsList += '--open'
        }
        $argsList += @('save-capture', $captureOut)
        return $argsList
    }
    $argsList += @('set-gpu-capture-parameters', "--frames=$Frames")
    if ($IncludeCapture) {
        $argsList += @('take-capture', "--frames=$Frames")
        if ($OpenPix) {
            $argsList += '--open'
        }
        $argsList += @('save-capture', $captureOut)
    }
    return $argsList
}

function Write-WinPixManualGuide {
    Write-Host ""
    Write-Host "=== WinPix Manual Launch / PrintScreen Capture (copy/paste into PIX -> Launch Win32) ===" -ForegroundColor Yellow
    Write-Host "  Executable        : $larpExe" -ForegroundColor White
    Write-Host "  Arguments         : $larpArgs" -ForegroundColor White
    Write-Host "  Working Directory : $runtimeDir" -ForegroundColor White
    Write-Host "  Captures Folder   : $CapturesDir" -ForegroundColor Gray
    Write-Host "  Debug Shaders/PDB : $DebugShadersDir" -ForegroundColor Gray
    Write-Host "  Capture Hotkey    : PrintScreen (or F11 inside PIX) once in-game at the desired street." -ForegroundColor Green
    Write-Host "  Inherited Env     : All LARP_* variables for -Profile $Profile are already loaded into WinPix." -ForegroundColor Green
    Write-Host ""
}

if ($HotkeyCapture -and $pixTool) {
    $pixArgs = Build-PixLaunchArgs -UseProgrammaticCapture
    if ($DryRun) {
        Write-Host "[PIX Capture][DryRun] Single-invocation F10 programmatic-capture command:" -ForegroundColor Yellow
        Write-Host ("  `"{0}`" {1}" -f $pixTool.FullName, (Join-Win32Argv -ArgList $pixArgs)) -ForegroundColor White
        Write-Host "[PIX Capture][DryRun] Parsed argument vector ($($pixArgs.Count) args):" -ForegroundColor DarkGray
        for ($i = 0; $i -lt $pixArgs.Count; $i++) {
            Write-Host ("  [{0,2}] {1}" -f $i, $pixArgs[$i]) -ForegroundColor DarkGray
        }
        return
    }
    Write-Host "[PIX Capture] Launching larp.exe via pixtool programmatic-capture -> $captureOut" -ForegroundColor Green
    Write-Host "[PIX Capture] Navigate in-game to the target street and press F10 to capture 1 full frame." -ForegroundColor Yellow
    $rc = Invoke-NativeWithArgv -FilePath $pixTool.FullName -ArgList $pixArgs
    if ($rc -ne 0) {
        throw "pixtool programmatic-capture exited with code $rc"
    }
    if ($OpenPix -and $winPix -and (Test-Path -LiteralPath $captureOut -PathType Leaf)) {
        Start-Process -FilePath $winPix.FullName -ArgumentList @((ConvertTo-Win32Arg -Value $captureOut))
    }
} elseif ($ProgrammaticCapture -and $pixTool) {
    if ($AfterSeconds -gt 0) {
        # pixtool 2612.02 has no native delay/wait command; use a 2-step flow:
        # 1) launch under PIX GPU capture shim, 2) Start-Sleep, 3) pixtool attach <pid> take-capture save-capture.
        $step1Args = Build-PixLaunchArgs
        $step2Template = @('attach', '<larp_pid>', 'take-capture', "--frames=$Frames")
        if ($OpenPix) { $step2Template += '--open' }
        $step2Template += @('save-capture', $captureOut)

        if ($DryRun) {
            Write-Host "[PIX Capture][DryRun] 2-step delayed capture (AfterSeconds=$AfterSeconds, Frames=$Frames):" -ForegroundColor Yellow
            Write-Host "  Step 1 (launch under PIX shim):" -ForegroundColor Cyan
            Write-Host ("    `"{0}`" {1}" -f $pixTool.FullName, (Join-Win32Argv -ArgList $step1Args)) -ForegroundColor White
            Write-Host "  Step 2 (Start-Sleep -Seconds $AfterSeconds, then attach to larp.exe PID):" -ForegroundColor Cyan
            Write-Host ("    `"{0}`" {1}" -f $pixTool.FullName, (Join-Win32Argv -ArgList $step2Template)) -ForegroundColor White
            return
        }

        $beforePids = @(Get-Process -Name 'larp' -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
        Write-Host "[PIX Capture] Step 1/2: Launching larp.exe under PIX GPU capture shim..." -ForegroundColor Green
        $launchProc = Invoke-NativeWithArgv -FilePath $pixTool.FullName -ArgList $step1Args -NoWait
        Write-Host "[PIX Capture] Waiting ${AfterSeconds}s before taking ${Frames}-frame GPU capture (monitoring pixtool/larp for early exit)..." -ForegroundColor Cyan
        $launchExitedAt = -1
        for ($elapsed = 0; $elapsed -lt $AfterSeconds; $elapsed++) {
            if ($launchProc.HasExited) {
                if ($launchProc.ExitCode -ne 0) {
                    throw "pixtool launch failed early after ${elapsed}s with exit code $($launchProc.ExitCode); aborting wait."
                }
                if ($launchExitedAt -lt 0) {
                    $launchExitedAt = $elapsed
                }
                # If pixtool launch detached cleanly (exit 0), verify larp.exe actually started within 10s.
                if (($elapsed - $launchExitedAt) -ge 10) {
                    $alive = Get-Process -Name 'larp' -ErrorAction SilentlyContinue |
                        Where-Object { $beforePids -notcontains $_.Id } |
                        Select-Object -First 1
                    if (-not $alive) {
                        throw "larp.exe is not running after pixtool launch exited cleanly (elapsed=${elapsed}s); aborting wait."
                    }
                }
            }
            Start-Sleep -Seconds 1
        }
        if ($launchProc.HasExited -and $launchProc.ExitCode -ne 0) {
            throw "pixtool launch failed with exit code $($launchProc.ExitCode)."
        }
        $targetProc = Get-Process -Name 'larp' -ErrorAction SilentlyContinue |
            Where-Object { $beforePids -notcontains $_.Id } |
            Sort-Object StartTime |
            Select-Object -Last 1
        if (-not $targetProc) {
            throw "Could not find newly launched larp.exe process to attach after ${AfterSeconds}s."
        }
        $step2Args = @('attach', [string]$targetProc.Id, 'take-capture', "--frames=$Frames")
        if ($OpenPix) { $step2Args += '--open' }
        $step2Args += @('save-capture', $captureOut)
        Write-Host "[PIX Capture] Step 2/2: Attaching to larp.exe (PID=$($targetProc.Id)) -> $captureOut" -ForegroundColor Green
        $rc = Invoke-NativeWithArgv -FilePath $pixTool.FullName -ArgList $step2Args
        if ($rc -ne 0) {
            throw "pixtool attach / take-capture / save-capture exited with code $rc"
        }
        if ($OpenPix -and $winPix -and (Test-Path -LiteralPath $captureOut -PathType Leaf)) {
            Start-Process -FilePath $winPix.FullName -ArgumentList @((ConvertTo-Win32Arg -Value $captureOut))
        }
        $null = $launchProc
    } else {
        $pixArgs = Build-PixLaunchArgs -IncludeCapture
        if ($DryRun) {
            Write-Host "[PIX Capture][DryRun] Single-step pixtool command (Frames=$Frames):" -ForegroundColor Yellow
            Write-Host ("  `"{0}`" {1}" -f $pixTool.FullName, (Join-Win32Argv -ArgList $pixArgs)) -ForegroundColor White
            Write-Host "[PIX Capture][DryRun] Parsed argument vector ($($pixArgs.Count) args):" -ForegroundColor DarkGray
            for ($i = 0; $i -lt $pixArgs.Count; $i++) {
                Write-Host ("  [{0,2}] {1}" -f $i, $pixArgs[$i]) -ForegroundColor DarkGray
            }
            return
        }
        Write-Host "[PIX Capture] Running pixtool -> $captureOut" -ForegroundColor Green
        $rc = Invoke-NativeWithArgv -FilePath $pixTool.FullName -ArgList $pixArgs
        if ($rc -ne 0) {
            throw "pixtool exited with code $rc"
        }
        if ($OpenPix -and $winPix -and (Test-Path -LiteralPath $captureOut -PathType Leaf)) {
            Start-Process -FilePath $winPix.FullName -ArgumentList @((ConvertTo-Win32Arg -Value $captureOut))
        }
    }
} elseif ($LaunchPix -or $OpenPix) {
    if ($winPix) {
        Write-WinPixManualGuide
        if ($DryRun) {
            Write-Host "[PIX Capture][DryRun] Would launch WinPix UI: $($winPix.FullName)" -ForegroundColor Yellow
            return
        }
        Write-Host "[PIX Capture] Opening WinPix UI ($($winPix.FullName)) with -Profile $Profile env loaded..." -ForegroundColor Green
        Start-Process -FilePath $winPix.FullName
    } else {
        Write-Host "[PIX Capture] pixtool detected at $($pixTool.FullName); pass -ProgrammaticCapture to record $captureOut." -ForegroundColor Yellow
    }
} else {
    Write-Host "[PIX Capture] Ready! WinPix=$($winPix.FullName) | pixtool=$($pixTool.FullName)" -ForegroundColor Green
    Write-WinPixManualGuide
    Write-Host "[PIX Capture] Re-run with:" -ForegroundColor DarkGray
    Write-Host "  -HotkeyCapture [-OpenPix]                        (recommended CLI: launches game, press F10 in-game -> $captureOut)" -ForegroundColor DarkGray
    Write-Host "  -LaunchPix                                       (manual PrintScreen capture in WinPix UI)" -ForegroundColor DarkGray
    Write-Host "  -ProgrammaticCapture [-OpenPix]                  (immediate pixtool take-capture -> $captureOut)" -ForegroundColor DarkGray
    Write-Host "  -AnalyzeLatest                                   (export event CSV + Top-$TopEvents GPU events)" -ForegroundColor DarkGray
}
