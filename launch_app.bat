@echo off
setlocal
title Manhwa Recap Studio
where manhwa-recap >nul 2>&1
if %ERRORLEVEL%==0 (
  manhwa-recap ui --app
) else (
  python -m manhwa_recap.cli ui --app
)
endlocal
