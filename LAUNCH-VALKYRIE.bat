@echo off
setlocal

REM ============================================================================
REM  LAUNCH-VALKYRIE.bat  (Editable with Notepad)
REM  Configure ONLY the two variables below and save this file:
REM ============================================================================

REM 1) Path to your game folder (containing game_scarlett_master.exe)
REM    Leave empty for auto-detection in ..\Game or ..\Juego, or set your exact path.
set "GAME_DIR="

REM 2) Graphics profile:
REM    performance = Max FPS (DLSS Balanced + FG 2x + Fast Shaders; auto-safe on RTX 20/30)
REM    balanced    = Balanced (DLSS Quality + FG 2x + Fast Shaders)
REM    native      = Native resolution without upscaling or fast shaders
REM    ultra       = Maximum visual fidelity (DLAA 100%%)
set "PROFILE=balanced"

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

if "%GAME_DIR%"=="" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\play-larp.ps1" -Profile "%PROFILE%"
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\play-larp.ps1" -GameDir "%GAME_DIR%" -Profile "%PROFILE%"
)
if errorlevel 1 (
    echo.
    echo [ERROR] Valkyrie exited with code %ERRORLEVEL%. Check GAME_DIR or log_larp.txt.
    pause
)
endlocal
