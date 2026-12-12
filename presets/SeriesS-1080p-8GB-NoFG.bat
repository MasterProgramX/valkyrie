@echo off
setlocal

REM ============================================================================
REM  Series S - 1080p - 8 GB - No Frame Generation
REM  Target: 8 GB GPUs (RTX 4060 / 3070, RX 6600 / 7600, Arc A750 / A770)
REM  with 16 GB RAM. Same settings as the FG preset without frame generation,
REM  for RTX 20/30 cards or when the FG overlay or pacing is not wanted.
REM ============================================================================

set "CONSOLE=series_s"
set "PROFILE=ultra"
set "RESOLUTION=1920x1080"
set "UPSCALE=quality"
set "FG=off"
set "RT_QUALITY=balanced"
set "ENGINE_TUNING=off"
set "EXTRA_ARGS=-TitleMemMb 6144 -TexPoolMb 2400 -VramTrimPct 84"

call "%~dp0..\LAUNCH-VALKYRIE.bat"
endlocal
