@echo off
setlocal EnableExtensions

:: Tiger Mixed IME (WindInput TSF) — Portable Uninstall / Unregister Script
:: Requires Administrator privileges for regsvr32 /u and HKLM\Software\TigerMixedIME cleanup.

net session >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Please run uninstall.bat as Administrator.
    exit /b 1
)

set "INSTALL_DIR=%~dp0"
if "%INSTALL_DIR:~-1%"=="\" set "INSTALL_DIR=%INSTALL_DIR:~0,-1%"

echo [1/4] Setting InstallerRunning guard and stopping tiger-wind-service.exe...
reg add "HKLM\Software\TigerMixedIME" /v "InstallerRunning" /t REG_SZ /d "1" /f /reg:64 >nul 2>&1
if exist "%INSTALL_DIR%\portable_mode" (
    echo stopped=1> "%INSTALL_DIR%\portable_mode"
)
taskkill /F /IM tiger-wind-service.exe >nul 2>&1
ping -n 2 127.0.0.1 >nul

echo [2/4] Unregistering TSF DLLs...
if exist "%INSTALL_DIR%\wind_tsf_x86.dll" (
    if exist "%SystemRoot%\SysWOW64\regsvr32.exe" (
        "%SystemRoot%\SysWOW64\regsvr32.exe" /u /s "%INSTALL_DIR%\wind_tsf_x86.dll"
    )
)
if exist "%INSTALL_DIR%\wind_tsf.dll" (
    "%SystemRoot%\System32\regsvr32.exe" /u /s "%INSTALL_DIR%\wind_tsf.dll"
)

echo [3/4] Removing registry entries...
reg delete "HKLM\Software\TigerMixedIME" /f /reg:64 >nul 2>&1
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Run" /v "TigerMixedIME" /f >nul 2>&1

echo [4/4] Done.
echo.
echo [OK] Tiger Mixed IME has been unregistered.
echo      Your portable user data in "%INSTALL_DIR%\user" was preserved.
exit /b 0
