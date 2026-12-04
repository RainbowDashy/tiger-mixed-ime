@echo off
setlocal enabledelayedexpansion

:: Portable uninstaller for Tiger Mixed IME (Windows x64)
:: Stops tiger-daemon.exe and unregisters tiger_tsf.dll from Windows TSF.
:: Leaves %LOCALAPPDATA%\TigerMixedIME\user_habits.db and config.json intact.

set "SCRIPT_DIR=%~dp0"
set "DLL_PATH=%SCRIPT_DIR%tiger_tsf.dll"
set "USER_DATA_DIR=%LOCALAPPDATA%\TigerMixedIME"

echo [1/2] Stopping tiger-daemon.exe...
taskkill /F /IM tiger-daemon.exe >nul 2>&1

if exist "%DLL_PATH%" (
    echo [2/2] Unregistering Tiger Mixed IME TSF DLL...
    regsvr32 /u /s "%DLL_PATH%"
    if errorlevel 1 (
        echo [WARN] regsvr32 /u returned an error. Try running uninstall.bat as Administrator.
        exit /b 1
    )
) else (
    echo [WARN] tiger_tsf.dll not found at %DLL_PATH%; skipping regsvr32 /u.
)

echo.
echo Tiger Mixed IME unregistered.
echo Your personal habits and settings were kept in:
echo   %USER_DATA_DIR%
echo Delete that folder manually if you want a full cleanup.
endlocal
