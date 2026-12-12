@echo off
setlocal

REM ============================================================================
REM  Series X - 4K - Frame Generation
REM  Target: 16 GB+ GPUs (RTX 4080 / 4090 / 5080 / 5090, RX 7900 XTX / 9070 XT)
REM  with 32 GB RAM. No shader-side cuts: ultra profile, no fast math or FP16,
REM  every BVH refit. Use the 1440p preset if VRAM spills on a 12 GB card.
REM ============================================================================

set "CONSOLE=series_x"
set "PROFILE=ultra"
set "RESOLUTION=3840x2160"
set "UPSCALE=quality"
set "FG=2x"
set "RT_QUALITY=full"
set "ENGINE_TUNING=off"
set "EXTRA_ARGS="

call "%~dp0..\LAUNCH-VALKYRIE.bat"
endlocal
