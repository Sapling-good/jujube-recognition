@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not defined PYTHON set "PYTHON=python"
set "PLC_SCRIPT="
for %%F in ("*PLC*.py") do if /i not "%%~nxF"=="plc_comm.py" set "PLC_SCRIPT=%%~fF"
if not defined PLC_SCRIPT (
    echo PLC detector script was not found.
    pause
    exit /b 1
)
"%PYTHON%" "%PLC_SCRIPT%" %*
if errorlevel 1 pause
