@echo off
setlocal EnableExtensions

:: Tiger Mixed IME (WindInput TSF) — Portable Uninstall / Unregister Script
:: Requires Administrator privileges for regsvr32 /u and HKLM\Software\TigerMixedIME[Dev] cleanup.

net session >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Please run uninstall.bat as Administrator.
    exit /b 1
)

set "INSTALL_DIR=%~dp0"
if "%INSTALL_DIR:~-1%"=="\" set "INSTALL_DIR=%INSTALL_DIR:~0,-1%"

:: Auto-detect release vs -Dev variant.
set "REG_KEY=HKLM\Software\TigerMixedIME"
set "RUN_VAL=TigerMixedIME"
set "DLL64=wind_tsf.dll"
set "DLL32=wind_tsf_x86.dll"
set "CTRL_CLASS=TigerWindServiceCtrl"
set "SVC_ARGS="
if not exist "%INSTALL_DIR%\wind_tsf.dll" (
    if exist "%INSTALL_DIR%\wind_tsf_dev.dll" (
        set "REG_KEY=HKLM\Software\TigerMixedIMEDev"
        set "RUN_VAL=TigerMixedIMEDev"
        set "DLL64=wind_tsf_dev.dll"
        set "DLL32=wind_tsf_x86_dev.dll"
        set "CTRL_CLASS=TigerWindServiceCtrl_dev"
        set "SVC_ARGS=--dev"
    )
)

:: Avoid WOW64 redirection when invoked from a 32-bit cmd.exe.
set "REGSVR64=%SystemRoot%\System32\regsvr32.exe"
if exist "%SystemRoot%\Sysnative\regsvr32.exe" (
    set "REGSVR64=%SystemRoot%\Sysnative\regsvr32.exe"
)

echo [1/4] Setting InstallerRunning guard and stopping tiger-wind-service.exe...
set "GUARD_OWNER="
for /f "usebackq delims=" %%O in (`powershell -NoProfile -Command "try { $ppid = (Get-CimInstance Win32_Process -Filter ('ProcessId=' + $PID)).ParentProcessId; $p = Get-Process -Id $ppid -ErrorAction Stop; Write-Output ($p.Id.ToString() + '|' + $p.StartTime.ToFileTimeUtc().ToString()) } catch {}" 2^>nul`) do set "GUARD_OWNER=%%O"
if defined GUARD_OWNER (
    reg add "%REG_KEY%" /v "InstallerRunningOwner" /t REG_SZ /d "%GUARD_OWNER%" /f /reg:64 >nul 2>&1
) else (
    reg delete "%REG_KEY%" /v "InstallerRunningOwner" /f /reg:64 >nul 2>&1
)
reg add "%REG_KEY%" /v "InstallerRunning" /t REG_SZ /d "1" /f /reg:64 >nul 2>&1
if exist "%INSTALL_DIR%\portable_mode" (
    >"%INSTALL_DIR%\portable_mode" echo stopped=1
)

:: Signal graceful close first so tiger-wind-service flushes SQLite WAL before exit.
powershell -NoProfile -Command "Add-Type -Namespace Win32 -Name Native -MemberDefinition '[DllImport(\"user32.dll\", CharSet=CharSet.Unicode)] public static extern IntPtr FindWindowW(string cls, string title); [DllImport(\"user32.dll\")] public static extern bool PostMessageW(IntPtr hWnd, uint msg, IntPtr w, IntPtr l);'; $h = [Win32.Native]::FindWindowW('%CTRL_CLASS%', $null); if ($h -ne [IntPtr]::Zero) { [void][Win32.Native]::PostMessageW($h, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero) }" >nul 2>&1
taskkill /IM tiger-wind-service.exe >nul 2>&1
set "SVC_STOPPED=0"
for /L %%I in (1,1,6) do (
    tasklist /FI "IMAGENAME eq tiger-wind-service.exe" /NH 2>nul | find /I "tiger-wind-service.exe" >nul
    if errorlevel 1 (
        set "SVC_STOPPED=1"
        goto :service_stopped
    )
    powershell -NoProfile -Command "Start-Sleep -Milliseconds 250" >nul 2>&1 || ping -n 2 127.0.0.1 >nul
)
:service_stopped
if "%SVC_STOPPED%"=="0" (
    taskkill /F /IM tiger-wind-service.exe >nul 2>&1
    ping -n 2 127.0.0.1 >nul
)

echo [2/4] Unregistering TSF DLLs...
if exist "%INSTALL_DIR%\%DLL32%" (
    if exist "%SystemRoot%\SysWOW64\regsvr32.exe" (
        "%SystemRoot%\SysWOW64\regsvr32.exe" /u /s "%INSTALL_DIR%\%DLL32%"
    )
)
if exist "%INSTALL_DIR%\%DLL64%" (
    "%REGSVR64%" /u /s "%INSTALL_DIR%\%DLL64%"
)

echo [3/4] Removing registry entries...
reg delete "%REG_KEY%" /f /reg:64 >nul 2>&1
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Run" /v "%RUN_VAL%" /f >nul 2>&1

echo [4/4] Done.
echo.
echo [OK] Tiger Mixed IME has been unregistered.
echo      Your portable user data in "%INSTALL_DIR%\user" was preserved.
exit /b 0
