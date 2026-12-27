@echo off
setlocal
title Manhwa Recap Studio
where manhwa-recap >nul 2>&1
if %ERRORLEVEL%==0 (
  manhwa-recap ui
) else (
  python -m manhwa_recap.cli ui
)
if %ERRORLEVEL% NEQ 0 (
  echo.
  echo Manhwa Recap Studio exited with error code %ERRORLEVEL%.
  pause
)
endlocal
