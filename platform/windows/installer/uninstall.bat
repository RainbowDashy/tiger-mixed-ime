@echo off
setlocal enabledelayedexpansion

:: Portable uninstaller for tiger-mixed-ime (Windows x64)
:: Stops tiger-mixed-ime-daemon.exe and unregisters tiger_tsf.dll from Windows TSF.
:: Leaves %LOCALAPPDATA%\tiger-mixed-ime\user_habits.db and config.json intact.

set "SCRIPT_DIR=%~dp0"
set "DLL_PATH=%SCRIPT_DIR%tiger_tsf.dll"
set "USER_DATA_DIR=%LOCALAPPDATA%\tiger-mixed-ime"

echo [1/2] Stopping tiger-mixed-ime-daemon.exe...
taskkill /F /IM tiger-mixed-ime-daemon.exe >nul 2>&1

if exist "%DLL_PATH%" (
    echo [2/2] Unregistering tiger-mixed-ime TSF DLL...
    regsvr32 /u /s "%DLL_PATH%"
    if errorlevel 1 (
        echo [WARN] regsvr32 /u returned an error. Try running uninstall.bat as Administrator.
        exit /b 1
    )
) else (
    echo [WARN] tiger_tsf.dll not found at %DLL_PATH%; skipping regsvr32 /u.
)

echo.
echo tiger-mixed-ime unregistered.
echo Your personal habits and settings were kept in:
echo   %USER_DATA_DIR%
echo Delete that folder manually if you want a full cleanup.
endlocal
