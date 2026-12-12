@echo off
setlocal

REM ============================================================================
REM  Series X - 1440p - No Frame Generation
REM  Target: 12-16 GB GPUs with 32 GB RAM recommended. Same settings as the FG
REM  preset without frame generation, for RTX 20/30 cards or when the FG
REM  overlay or pacing is not wanted.
REM ============================================================================

set "CONSOLE=series_x"
set "PROFILE=ultra"
set "RESOLUTION=2560x1440"
set "UPSCALE=quality"
set "FG=off"
set "RT_QUALITY=full"
set "ENGINE_TUNING=off"
set "EXTRA_ARGS="

call "%~dp0..\LAUNCH-VALKYRIE.bat"
endlocal
