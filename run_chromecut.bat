@echo off
rem Launch ChromeCut (cell_annotator.py) from its own folder.
rem Usage:  run_chromecut.bat "path\to\field_fitc.tiff"
rem Set CHROMECUT_PY to pick a specific interpreter, e.g.
rem   setx CHROMECUT_PY "C:\Python312\python.exe"
setlocal
cd /d "%~dp0"
if not defined CHROMECUT_PY set "CHROMECUT_PY=python"
if "%~1"=="" (
  echo Usage: run_chromecut.bat "path\to\field_fitc.tiff"
  echo A sibling ..._trans.tiff is used for segmentation when present.
) else (
  "%CHROMECUT_PY%" cell_annotator.py %*
)
echo.
echo ChromeCut exited with code %ERRORLEVEL%.
echo If it crashed, see results\chromecut_crash.log for the traceback.
echo.
pause
endlocal
