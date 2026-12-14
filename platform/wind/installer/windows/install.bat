@echo off
setlocal EnableExtensions

:: Tiger Mixed IME (WindInput TSF) — Portable Install / Register Script
:: Requires Administrator privileges for HKLM\Software\TigerMixedIME[Dev], AppContainer ACLs, and regsvr32.

if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
    echo [ERROR] Windows on ARM64 is not supported by this x64 Tiger Mixed IME package.
    echo         Native ARM64X TSF components are required for Windows on ARM64.
    exit /b 1
)
if /i "%PROCESSOR_ARCHITEW6432%"=="ARM64" (
    echo [ERROR] Windows on ARM64 is not supported by this x64 Tiger Mixed IME package.
    echo         Native ARM64X TSF components are required for Windows on ARM64.
    exit /b 1
)

net session >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Please run install.bat as Administrator.
    exit /b 1
)

set "INSTALL_DIR=%~dp0"
if "%INSTALL_DIR:~-1%"=="\" set "INSTALL_DIR=%INSTALL_DIR:~0,-1%"

:: Auto-detect release vs -Dev variant.
set "REG_KEY=HKLM\Software\TigerMixedIME"
set "DLL64=wind_tsf.dll"
set "DLL32=wind_tsf_x86.dll"
set "CTRL_CLASS=TigerWindServiceCtrl"
set "SVC_ARGS="
if not exist "%INSTALL_DIR%\wind_tsf.dll" (
    if exist "%INSTALL_DIR%\wind_tsf_dev.dll" (
        set "REG_KEY=HKLM\Software\TigerMixedIMEDev"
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

if not exist "%INSTALL_DIR%\tiger-wind-service.exe" (
    echo [ERROR] tiger-wind-service.exe not found in "%INSTALL_DIR%".
    exit /b 1
)
if not exist "%INSTALL_DIR%\%DLL64%" (
    echo [ERROR] %DLL64% not found in "%INSTALL_DIR%".
    exit /b 1
)

echo [1/6] Setting InstallerRunning guard and stopping any running service...
reg add "%REG_KEY%" /v "InstallDir" /t REG_SZ /d "%INSTALL_DIR%" /f /reg:64 >nul
set "GUARD_OWNER="
for /f "usebackq delims=" %%O in (`powershell -NoProfile -Command "try { $ppid = (Get-CimInstance Win32_Process -Filter ('ProcessId=' + $PID)).ParentProcessId; $p = Get-Process -Id $ppid -ErrorAction Stop; Write-Output ($p.Id.ToString() + '|' + $p.StartTime.ToFileTimeUtc().ToString()) } catch {}" 2^>nul`) do set "GUARD_OWNER=%%O"
if defined GUARD_OWNER (
    reg add "%REG_KEY%" /v "InstallerRunningOwner" /t REG_SZ /d "%GUARD_OWNER%" /f /reg:64 >nul
) else (
    reg delete "%REG_KEY%" /v "InstallerRunningOwner" /f /reg:64 >nul 2>&1
)
reg add "%REG_KEY%" /v "InstallerRunning" /t REG_SZ /d "1" /f /reg:64 >nul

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

echo [2/6] Enabling portable_mode marker (user data in "%INSTALL_DIR%\user")...
type nul > "%INSTALL_DIR%\portable_mode"

:: Prune stale pre-v5 loose companion TSVs on in-place portable upgrades
:: (core.tigerdict v5 embeds them directly; skip if running inside a source tree).
if exist "%INSTALL_DIR%\data\core.tigerdict" (
    if not exist "%INSTALL_DIR%\data\tigress.dict.yaml" (
        if not exist "%INSTALL_DIR%\data\tiger.dict.yaml" (
            for %%F in (tiger_roots.tsv pinyin_lookup.tsv quick_symbols.tsv) do (
                if exist "%INSTALL_DIR%\data\%%F" del /f /q "%INSTALL_DIR%\data\%%F" >nul 2>&1
            )
        )
    )
)

echo [3/6] Granting AppContainer RX permissions for UWP / WinUI3 / Start Menu Search...
icacls "%INSTALL_DIR%" /grant "*S-1-15-2-1:(OI)(CI)(RX)" /grant "*S-1-15-2-2:(OI)(CI)(RX)" /T /Q >nul
icacls "%INSTALL_DIR%\%DLL64%" /grant "*S-1-15-2-1:(RX)" /grant "*S-1-15-2-2:(RX)" /Q >nul
if exist "%INSTALL_DIR%\%DLL32%" (
    icacls "%INSTALL_DIR%\%DLL32%" /grant "*S-1-15-2-1:(RX)" /grant "*S-1-15-2-2:(RX)" /Q >nul
)

echo [4/6] Registering TSF DLLs...
"%REGSVR64%" /s "%INSTALL_DIR%\%DLL64%"
if errorlevel 1 (
    echo [ERROR] Failed to register x64 %DLL64%.
    goto :cleanup_fail
)
if exist "%INSTALL_DIR%\%DLL32%" (
    if exist "%SystemRoot%\SysWOW64\regsvr32.exe" (
        "%SystemRoot%\SysWOW64\regsvr32.exe" /s "%INSTALL_DIR%\%DLL32%"
        if errorlevel 1 (
            echo [WARN] Failed to register 32-bit %DLL32%; continuing with x64.
        )
    )
)

echo [5/6] Clearing InstallerRunning guard...
reg delete "%REG_KEY%" /v "InstallerRunning" /f /reg:64 >nul 2>&1
reg delete "%REG_KEY%" /v "InstallerRunningOwner" /f /reg:64 >nul 2>&1

echo [6/6] Starting tiger-wind-service.exe %SVC_ARGS%...
start "" /D "%INSTALL_DIR%" "%INSTALL_DIR%\tiger-wind-service.exe" %SVC_ARGS%

echo.
echo [OK] Tiger Mixed IME portable installation complete.
echo      InstallDir: %INSTALL_DIR%
echo      User data:  %INSTALL_DIR%\user
exit /b 0

:cleanup_fail
reg delete "%REG_KEY%" /v "InstallerRunning" /f /reg:64 >nul 2>&1
reg delete "%REG_KEY%" /v "InstallerRunningOwner" /f /reg:64 >nul 2>&1
exit /b 1
