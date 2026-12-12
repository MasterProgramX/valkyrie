@echo off
setlocal

REM ============================================================================
REM  LAUNCH-VALKYRIE.bat  (editable with Notepad)
REM  Set the variables below, save the file and double-click it.
REM  Every variable is passed to scripts\play-larp.ps1. README.md lists all
REM  the options. A launcher in presets\ can set these variables before it
REM  calls this file; `if not defined` keeps those values.
REM ============================================================================

REM 1) CONSOLE PROFILE (the console the title is told it runs on)
REM    series_s  Xbox Series S budgets (title memory 7776 MiB). For 8 GB GPUs
REM              and 16 GB RAM. Output 1920x1080. This is the configuration
REM              validated by the maintainer (RTX 4060 8 GB, Ryzen 5 5500).
REM    series_x  Xbox Series X budgets (title memory 13824 MiB). For 12-16+
REM              GB GPUs; 32 GB RAM recommended. Output 2560x1440 by default;
REM              set RESOLUTION=3840x2160 on 16 GB+ cards (13.5 GB of title
REM              memory can spill on a 12 GB card). Not validated yet on the
REM              maintainer's PC.
if not defined CONSOLE set "CONSOLE=series_s"

REM 2) Path to your game folder (containing game_scarlett_master.exe).
REM    Leave empty for auto-detection in ..\Game or ..\Juego.
if not defined GAME_DIR set "GAME_DIR="

REM 3) GRAPHICS PRESET
REM    ultra       = no visual cuts: no fast math, no FP16 shaders. Default.
REM    native      = same as ultra, without upscaling.
REM    balanced    = DLSS Quality + fast replacement shaders + fast math.
REM    performance = DLSS Balanced + fast replacement shaders + fast math.
REM    balanced and performance trade image quality for frame rate.
if not defined PROFILE set "PROFILE=ultra"

REM 4) OUTPUT RESOLUTION. Leave empty for the console's own size
REM    (series_s 1920x1080, series_x 2560x1440). Series X on 16 GB+:
REM    set "RESOLUTION=3840x2160".
if not defined RESOLUTION set "RESOLUTION="

REM 5) DLSS UPSCALER MODE when the preset upscales:
REM    dlaa / quality / balanced / performance / native / off
if not defined UPSCALE set "UPSCALE=quality"

REM 6) FRAME GENERATION: 2x (RTX 40/50 with HAGS) or off
if not defined FG set "FG=2x"

REM 7) RAY-TRACING BVH MAINTENANCE
REM    full     = every per-frame refit, as on the console. Default.
REM    balanced = small dynamic refits every 2nd frame (a little faster).
REM    fast     = small and medium dynamic refits every 3rd frame.
if not defined RT_QUALITY set "RT_QUALITY=full"

REM 8) ENGINE TUNING. off = no in-memory title-setting overrides (zero-loss
REM    default). balanced / performance_hq / performance trade image quality.
if not defined ENGINE_TUNING set "ENGINE_TUNING=off"

REM 9) Any other play-larp.ps1 arguments, e.g. -TexPoolMb 2600 -VramTrimPct 84
if not defined EXTRA_ARGS set "EXTRA_ARGS="

REM The native profile renders at the output size and must not pass
REM -UpscaleMode, even if a launcher pre-set UPSCALE (e.g. the native preset).
if /i "%PROFILE%"=="native" set "UPSCALE="

REM ============================================================================
REM  Pre-flight check: verifies the 3 official runtime DLLs before launching
REM ============================================================================
set "SCRIPT_DIR=%~dp0"
set "MISSING_DLL=0"
if not exist "%SCRIPT_DIR%dist\D3D12\D3D12Core.dll" set "MISSING_DLL=1"
if not exist "%SCRIPT_DIR%dist\ngx\nvngx_dlss.dll"  set "MISSING_DLL=1"
if not exist "%SCRIPT_DIR%dist\ngx\nvngx_dlssg.dll" set "MISSING_DLL=1"

if "%MISSING_DLL%"=="1" (
    echo [Valkyrie] One or more official runtime DLLs are missing in dist\ ^(D3D12Core.dll / nvngx_dlss.dll / nvngx_dlssg.dll^).
    echo [Valkyrie] Downloading automatically from official upstream sources ^(NuGet / NVIDIA GitHub^)...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\setup-deps.ps1"
    if errorlevel 1 (
        echo.
        echo [ERROR] Could not download dependencies. Run scripts\setup-deps.ps1 manually.
        pause
        exit /b 1
    )
)

if not exist "%SCRIPT_DIR%dist\larp.exe" (
    echo.
    echo [ERROR] dist\larp.exe not found. Build it first; see README.md, section "Building, PGO and Tests".
    pause
    exit /b 1
)

if "%RESOLUTION%"=="" if /i "%CONSOLE%"=="series_x" set "RESOLUTION=2560x1440"
if "%RESOLUTION%"=="" if /i not "%CONSOLE%"=="series_x" set "RESOLUTION=1920x1080"

set "LAUNCH_ARGS=-Profile %PROFILE% -ConsoleProfile %CONSOLE% -Resolution %RESOLUTION% -EngineTuning %ENGINE_TUNING% -Fg %FG% -RtQuality %RT_QUALITY%"
if not "%UPSCALE%"=="" set "LAUNCH_ARGS=%LAUNCH_ARGS% -UpscaleMode %UPSCALE%"
if not "%EXTRA_ARGS%"=="" set "LAUNCH_ARGS=%LAUNCH_ARGS% %EXTRA_ARGS%"
if "%GAME_DIR%"=="" goto :launch
if "%GAME_DIR:~-1%"=="\" if not "%GAME_DIR:~1%"==":\" set "GAME_DIR=%GAME_DIR:~0,-1%"
set "LAUNCH_ARGS=%LAUNCH_ARGS% -GameDir "%GAME_DIR%""
:launch

echo [Valkyrie] console=%CONSOLE%  profile=%PROFILE%  resolution=%RESOLUTION%  engine_tuning=%ENGINE_TUNING%  fg=%FG%  rt=%RT_QUALITY%
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\play-larp.ps1" %LAUNCH_ARGS%
if errorlevel 1 (
    echo.
    echo [ERROR] Valkyrie exited with code %ERRORLEVEL%. Check GAME_DIR or log_larp.txt.
    pause
)
endlocal
