@echo off
setlocal

REM ============================================================================
REM  Series S - 1080p - 8 GB - Frame Generation
REM  Target: 8 GB GPUs (RTX 4060 / 3070, RX 6600 / 7600, Arc A750 / A770)
REM  with 16 GB RAM. No shader-side cuts: ultra profile, no fast math or FP16.
REM  FG 2x needs RTX 40/50 + HAGS; the launcher disables it on RTX 20/30.
REM ============================================================================

set "CONSOLE=series_s"
set "PROFILE=ultra"
set "RESOLUTION=1920x1080"
set "UPSCALE=quality"
set "FG=2x"
set "RT_QUALITY=balanced"
set "ENGINE_TUNING=off"
set "EXTRA_ARGS=-TitleMemMb 6144 -TexPoolMb 2400 -VramTrimPct 84"

call "%~dp0..\LAUNCH-VALKYRIE.bat"
endlocal
