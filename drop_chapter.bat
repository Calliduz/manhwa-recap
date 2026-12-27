@echo off
setlocal
if "%~1"=="" (
    echo Drag and drop a chapter folder, series folder, or .cbz/.zip onto this file.
    pause
    exit /b 1
)
manhwa-recap render "%~1"
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%EXIT_CODE%"=="0" (
    echo Render failed with exit code %EXIT_CODE%.
) else (
    echo Render completed successfully.
)
pause
exit /b %EXIT_CODE%
