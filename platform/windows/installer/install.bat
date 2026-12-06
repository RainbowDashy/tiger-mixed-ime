@echo off
setlocal enabledelayedexpansion

:: Portable installer for tiger-mixed-ime (Windows x64)
:: Registers tiger_tsf.dll with Windows TSF and starts tiger-mixed-ime-daemon.exe.
:: Preserves existing %LOCALAPPDATA%\tiger-mixed-ime\user_habits.db and config.json.

set "SCRIPT_DIR=%~dp0"
set "DLL_PATH=%SCRIPT_DIR%tiger_tsf.dll"
set "DAEMON_PATH=%SCRIPT_DIR%tiger-mixed-ime-daemon.exe"
set "USER_DATA_DIR=%LOCALAPPDATA%\tiger-mixed-ime"

if not exist "%DLL_PATH%" (
    echo [ERROR] tiger_tsf.dll not found next to install.bat:
    echo         %DLL_PATH%
    exit /b 1
)

if not exist "%USER_DATA_DIR%\models" (
    mkdir "%USER_DATA_DIR%\models"
)

echo [1/3] Stopping any existing tiger-mixed-ime-daemon.exe...
taskkill /F /IM tiger-mixed-ime-daemon.exe >nul 2>&1

echo [2/3] Registering tiger-mixed-ime TSF DLL...
:: Grant AppContainer / UWP / Start Menu (StartMenuExperienceHost & SearchHost) RX access on portable installs
icacls "%DLL_PATH%" /grant "*S-1-15-2-1:(RX)" /grant "*S-1-15-2-2:(RX)" >nul 2>&1
regsvr32 /s "%DLL_PATH%"
if errorlevel 1 (
    echo [ERROR] regsvr32 failed. Try running install.bat as Administrator.
    exit /b 1
)

if exist "%DAEMON_PATH%" (
    echo [3/3] Starting tiger-mixed-ime-daemon.exe...
    start "" /B "%DAEMON_PATH%"
) else (
    echo [WARN] tiger-mixed-ime-daemon.exe not found in %SCRIPT_DIR% — start it manually before typing.
)

echo.
echo tiger-mixed-ime installed successfully.
echo User data preserved at: %USER_DATA_DIR%
echo Settings UI: http://127.0.0.1:4399
endlocal
