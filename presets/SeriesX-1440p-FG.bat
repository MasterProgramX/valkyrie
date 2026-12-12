@echo off
setlocal

REM ============================================================================
REM  Series X - 1440p - Frame Generation
REM  Target: 12-16 GB GPUs (RTX 4070 / 4070 Super / 5070, RX 7800 XT / 9070)
REM  with 32 GB RAM recommended. No shader-side cuts: ultra profile, no fast
REM  math or FP16, every BVH refit. Start here on a 12 GB card; the 13.5 GB
REM  Series X title budget can spill to shared memory at higher settings.
REM ============================================================================

set "CONSOLE=series_x"
set "PROFILE=ultra"
set "RESOLUTION=2560x1440"
set "UPSCALE=quality"
set "FG=2x"
set "RT_QUALITY=full"
set "ENGINE_TUNING=off"
set "EXTRA_ARGS="

call "%~dp0..\LAUNCH-VALKYRIE.bat"
endlocal
