@echo off
setlocal

REM ============================================================================
REM  INICIAR-VALKYRIE.bat  (Editable con Bloc de notas / Notepad)
REM  Configura abajo SOLO estas dos variables y guarda el archivo:
REM ============================================================================

REM 1) Ruta a la carpeta donde tienes el juego (donde esta game_scarlett_master.exe)
REM    Dejala vacia para autodeteccion en ..\Juego o ..\Game, o pon tu ruta exacta.
set "GAME_DIR="

REM 2) Perfil grafico:
REM    performance = Maximo rendimiento (DLSS Balanced + FG 2x + Fast Shaders + Native FP16)
REM    balanced    = Equilibrado (DLSS Quality + FG 2x + Fast Shaders)
REM    native      = Calidad nativa sin reescalado ni fast shaders
REM    ultra       = Maxima fidelidad (DLAA 100%%, sin recortes)
set "PROFILE=performance"

REM ============================================================================
REM  Pre-flight check: verifica las 3 DLLs oficiales antes de lanzar
REM ============================================================================
set "SCRIPT_DIR=%~dp0"
set "MISSING_DLL=0"
if not exist "%SCRIPT_DIR%dist\D3D12\D3D12Core.dll" set "MISSING_DLL=1"
if not exist "%SCRIPT_DIR%dist\ngx\nvngx_dlss.dll"  set "MISSING_DLL=1"
if not exist "%SCRIPT_DIR%dist\ngx\nvngx_dlssg.dll" set "MISSING_DLL=1"

if "%MISSING_DLL%"=="1" (
    echo [Valkyrie] Faltan una o mas DLLs oficiales en dist\ ^(D3D12Core.dll / nvngx_dlss.dll / nvngx_dlssg.dll^).
    echo [Valkyrie] Descargando automaticamente desde fuentes oficiales ^(NuGet / NVIDIA GitHub^)...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\setup-deps.ps1"
    if errorlevel 1 (
        echo.
        echo [ERROR] No se pudieron descargar las dependencias. Ejecuta scripts\setup-deps.ps1 manualmente.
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
    echo [ERROR] Valkyrie se cerro con codigo %ERRORLEVEL%. Revisa la ruta GAME_DIR o log_larp.txt.
    pause
)
endlocal
