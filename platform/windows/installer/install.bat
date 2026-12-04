@echo off
setlocal enabledelayedexpansion

:: Portable installer for Tiger Mixed IME (Windows x64)
:: Registers tiger_tsf.dll with Windows TSF and starts tiger-daemon.exe.
:: Preserves existing %LOCALAPPDATA%\TigerMixedIME\user_habits.db and config.json.

set "SCRIPT_DIR=%~dp0"
set "DLL_PATH=%SCRIPT_DIR%tiger_tsf.dll"
set "DAEMON_PATH=%SCRIPT_DIR%tiger-daemon.exe"
set "USER_DATA_DIR=%LOCALAPPDATA%\TigerMixedIME"

if not exist "%DLL_PATH%" (
    echo [ERROR] tiger_tsf.dll not found next to install.bat:
    echo         %DLL_PATH%
    exit /b 1
)

if not exist "%USER_DATA_DIR%" (
    mkdir "%USER_DATA_DIR%"
)

echo [1/3] Stopping any existing tiger-daemon.exe...
taskkill /F /IM tiger-daemon.exe >nul 2>&1

echo [2/3] Registering Tiger Mixed IME TSF DLL...
regsvr32 /s "%DLL_PATH%"
if errorlevel 1 (
    echo [ERROR] regsvr32 failed. Try running install.bat as Administrator.
    exit /b 1
)

if exist "%DAEMON_PATH%" (
    echo [3/3] Starting tiger-daemon.exe...
    start "" /B "%DAEMON_PATH%"
) else (
    echo [WARN] tiger-daemon.exe not found in %SCRIPT_DIR% — start it manually before typing.
)

echo.
echo Tiger Mixed IME installed successfully.
echo User data preserved at: %USER_DATA_DIR%
echo Settings UI: http://127.0.0.1:4399
endlocal
