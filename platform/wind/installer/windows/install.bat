@echo off
setlocal EnableExtensions

:: Tiger Mixed IME (WindInput TSF) — Portable Install / Register Script
:: Requires Administrator privileges for HKLM\Software\TigerMixedIME, AppContainer ACLs, and regsvr32.

net session >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Please run install.bat as Administrator.
    exit /b 1
)

set "INSTALL_DIR=%~dp0"
if "%INSTALL_DIR:~-1%"=="\" set "INSTALL_DIR=%INSTALL_DIR:~0,-1%"

if not exist "%INSTALL_DIR%\tiger-wind-service.exe" (
    echo [ERROR] tiger-wind-service.exe not found in "%INSTALL_DIR%".
    exit /b 1
)
if not exist "%INSTALL_DIR%\wind_tsf.dll" (
    echo [ERROR] wind_tsf.dll not found in "%INSTALL_DIR%".
    exit /b 1
)

echo [1/6] Setting InstallerRunning guard and stopping any running service...
reg add "HKLM\Software\TigerMixedIME" /v "InstallDir" /t REG_SZ /d "%INSTALL_DIR%" /f /reg:64 >nul
reg delete "HKLM\Software\TigerMixedIME" /v "InstallerRunningOwner" /f /reg:64 >nul 2>&1
reg add "HKLM\Software\TigerMixedIME" /v "InstallerRunning" /t REG_SZ /d "1" /f /reg:64 >nul
taskkill /F /IM tiger-wind-service.exe >nul 2>&1
ping -n 2 127.0.0.1 >nul

echo [2/6] Enabling portable_mode marker (user data in "%INSTALL_DIR%\user")...
type nul > "%INSTALL_DIR%\portable_mode"

echo [3/6] Granting AppContainer RX permissions for UWP / WinUI3 / Start Menu Search...
icacls "%INSTALL_DIR%" /grant "*S-1-15-2-1:(OI)(CI)(RX)" /grant "*S-1-15-2-2:(OI)(CI)(RX)" /T /Q >nul
icacls "%INSTALL_DIR%\wind_tsf.dll" /grant "*S-1-15-2-1:(RX)" /grant "*S-1-15-2-2:(RX)" /Q >nul
if exist "%INSTALL_DIR%\wind_tsf_x86.dll" (
    icacls "%INSTALL_DIR%\wind_tsf_x86.dll" /grant "*S-1-15-2-1:(RX)" /grant "*S-1-15-2-2:(RX)" /Q >nul
)

echo [4/6] Registering TSF DLLs...
"%SystemRoot%\System32\regsvr32.exe" /s "%INSTALL_DIR%\wind_tsf.dll"
if errorlevel 1 (
    echo [ERROR] Failed to register x64 wind_tsf.dll.
    goto :cleanup_fail
)
if exist "%INSTALL_DIR%\wind_tsf_x86.dll" (
    if exist "%SystemRoot%\SysWOW64\regsvr32.exe" (
        "%SystemRoot%\SysWOW64\regsvr32.exe" /s "%INSTALL_DIR%\wind_tsf_x86.dll"
        if errorlevel 1 (
            echo [WARN] Failed to register 32-bit wind_tsf_x86.dll; continuing with x64.
        )
    )
)

echo [5/6] Clearing InstallerRunning guard...
reg delete "HKLM\Software\TigerMixedIME" /v "InstallerRunning" /f /reg:64 >nul 2>&1
reg delete "HKLM\Software\TigerMixedIME" /v "InstallerRunningOwner" /f /reg:64 >nul 2>&1

echo [6/6] Starting tiger-wind-service.exe...
start "" /D "%INSTALL_DIR%" "%INSTALL_DIR%\tiger-wind-service.exe"

echo.
echo [OK] Tiger Mixed IME portable installation complete.
echo      InstallDir: %INSTALL_DIR%
echo      User data:  %INSTALL_DIR%\user
exit /b 0

:cleanup_fail
reg delete "HKLM\Software\TigerMixedIME" /v "InstallerRunning" /f /reg:64 >nul 2>&1
reg delete "HKLM\Software\TigerMixedIME" /v "InstallerRunningOwner" /f /reg:64 >nul 2>&1
exit /b 1
