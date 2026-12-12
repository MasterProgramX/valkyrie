@echo off
setlocal

REM ============================================================================
REM  Series S - 1080p - Native
REM  Target: 8 GB GPUs with 16 GB RAM. Native rendering at 1920x1080 with no
REM  upscaling and no frame generation. Strictest image and BVH cadence.
REM ============================================================================

set "CONSOLE=series_s"
set "PROFILE=native"
set "RESOLUTION=1920x1080"
set "UPSCALE="
set "FG=off"
set "RT_QUALITY=full"
set "ENGINE_TUNING=off"
set "EXTRA_ARGS="

call "%~dp0..\LAUNCH-VALKYRIE.bat"
endlocal
