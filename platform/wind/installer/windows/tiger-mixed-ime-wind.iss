; Inno Setup 6 script for Tiger Mixed IME (WindInput TSF frontend)
; Builds a 64-bit Windows installer supporting both 64-bit (wind_tsf.dll) and
; optional 32-bit (wind_tsf_x86.dll) Windows apps, UWP / AppContainer ACLs,
; InstallerRunning guard synchronization, and zero-reboot locked-DLL upgrades.

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif
#ifndef StageDir
  #define StageDir "..\..\dist\stage-windows"
#endif
#ifndef OutDir
  #define OutDir "..\..\dist"
#endif
#ifndef ModelTier
  #define ModelTier "10l"
#endif
#ifndef RequireAvx2
  #define RequireAvx2 "1"
#endif
#ifndef DevSuffix
  #define DevSuffix ""
#endif
#ifndef UseUltraLzma
  #define UseUltraLzma "0"
#endif

#define MyAppName "虎码整句输入法 (Tiger Mixed IME)"
#define MyAppShortName "TigerMixedIME"
#define MyAppPublisher "Tiger Mixed IME Contributors"
#define MyAppExeName "tiger-wind-service.exe"
#define MyRegKey "Software\TigerMixedIME"

[Setup]
AppId={{74696730-8B4E-4C1D-A5E9-3F2A81D6C400}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppShortName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE
OutputDir={#OutDir}
#ifdef OutputBaseName
OutputBaseFilename={#OutputBaseName}
#else
OutputBaseFilename=TigerMixedIME-Wind-{#MyAppVersion}-{#ModelTier}-setup
#endif
#if Str(UseUltraLzma) != "0"
; 64 MB dictionary (65536 KB) keeps 32-bit ISCC.exe peak VM around ~700 MB so
; lzma2/ultra64 never hits out-of-memory on Windows runners (unlike 128 MB).
Compression=lzma2/ultra64
SolidCompression=yes
LZMADictionarySize=65536
LZMANumBlockThreads=2
#else
; Pre-quantized .tgrnn / succinct .bin models gain <1% under lzma2/ultra64 while
; costing ~14x more CI compile time; zip/3 keeps near-identical size and fast installs.
Compression=zip/3
SolidCompression=no
#endif
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
SetupMutex=TigerMixedIMEWindSetupMutex{#DevSuffix}
CloseApplications=no
RestartApplications=no
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\wind_tsf.dll,0
SetupIconFile=..\..\wind_tsf\res\tiger_ime.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "autostart"; Description: "Start Tiger Mixed IME service automatically at sign-in (HKCU Run)"; GroupDescription: "Additional options:"

[Files]
Source: "{#StageDir}\tiger-wind-service.exe"; DestDir: "{app}"; Flags: ignoreversion; BeforeInstall: PrepareLockedFile
Source: "{#StageDir}\wind_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion; BeforeInstall: PrepareLockedFile
#ifdef HasX86
Source: "{#StageDir}\wind_tsf_x86.dll"; DestDir: "{app}"; Flags: ignoreversion; BeforeInstall: PrepareLockedFile
#else
Source: "{#StageDir}\wind_tsf_x86.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist; BeforeInstall: PrepareLockedFile
#endif
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\NOTICE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\themes\*"; DestDir: "{app}\themes"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
Type: files; Name: "{app}\data\tiger_roots.tsv"
Type: files; Name: "{app}\data\pinyin_lookup.tsv"
Type: files; Name: "{app}\data\quick_symbols.tsv"
#if ModelTier != "none"
Type: files; Name: "{app}\data\*.bin"
Type: files; Name: "{app}\data\*.tgrnn"
#endif

[UninstallDelete]
Type: files; Name: "{app}\tiger-wind-service.exe.old.*"
Type: files; Name: "{app}\wind_tsf.dll.old.*"
Type: files; Name: "{app}\wind_tsf_x86.dll.old.*"

[Registry]
; Write InstallDir in the 64-bit HKLM view (read via KEY_WOW64_64KEY by both x64 and x86 TSF DLLs
; and by tiger-wind-service.exe).
Root: HKLM64; Subkey: "{#MyRegKey}"; ValueType: string; ValueName: "InstallDir"; ValueData: "{app}"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "{#MyAppShortName}"; ValueData: """{app}\{#MyAppExeName}"""; Tasks: autostart; Flags: uninsdeletevalue

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "Launch Tiger Mixed IME service"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
type
  TWinFileTime = record
    dwLowDateTime: DWORD;
    dwHighDateTime: DWORD;
  end;

const
  MOVEFILE_DELAY_UNTIL_REBOOT = $4;
  PF_AVX2_INSTRUCTIONS_AVAILABLE = 40;
  WM_CLOSE = $0010;
  REG_KEY = '{#MyRegKey}';
  CTRL_WND_CLASS = 'TigerWindServiceCtrl{#DevSuffix}';

var
  gGuardAcquired: Boolean;

function MoveFileExW(lpExistingFileName: string; lpNewFileName: LongInt; dwFlags: DWORD): BOOL;
  external 'MoveFileExW@kernel32.dll stdcall';

function GetTickCount(): DWORD;
  external 'GetTickCount@kernel32.dll stdcall';

function IsProcessorFeaturePresent(ProcessorFeature: DWORD): BOOL;
  external 'IsProcessorFeaturePresent@kernel32.dll stdcall';

function GetCurrentProcess(): THandle;
  external 'GetCurrentProcess@kernel32.dll stdcall';

function GetCurrentProcessId(): DWORD;
  external 'GetCurrentProcessId@kernel32.dll stdcall';

function GetProcessTimes(hProcess: THandle; var lpCreationTime, lpExitTime, lpKernelTime, lpUserTime: TWinFileTime): BOOL;
  external 'GetProcessTimes@kernel32.dll stdcall';

function InitializeSetup(): Boolean;
begin
  if IsArm64 then
  begin
    MsgBox(
      'Tiger Mixed IME for Windows currently requires native x64 Windows.' + #13#10 + #13#10 +
      'Windows on ARM64 requires native ARM64X TSF components and is not supported by this x64 installer.',
      mbCriticalError,
      MB_OK
    );
    Result := False;
    Exit;
  end;

#if Str(RequireAvx2) != "0"
  if not IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) then
  begin
    MsgBox(
      'This Tiger Mixed IME package was built with AVX2 optimizations and requires a CPU with AVX2 support.' + #13#10 + #13#10 +
      'Your processor does not report AVX2 support (PF_AVX2_INSTRUCTIONS_AVAILABLE). Please install an SSE2-compatible build (-AllowSse2) instead.',
      mbCriticalError,
      MB_OK
    );
    Result := False;
    Exit;
  end;
#endif

  Result := True;
end;

procedure SetInstallerRunningGuard();
var
  CreateFt, ExitFt, KernelFt, UserFt: TWinFileTime;
  CreateTime64: Int64;
  OwnerVal: string;
begin
  // Matches wind_tsf/src/IPCClient.cpp _InstallerGuardBlocks() and InstallerGuard.h ParseOwner():
  // InstallerRunning must be "1" (8-WCHAR buffer compatibility) in HKLM 64-bit view,
  // paired with InstallerRunningOwner = "<pid>|<createTimeFILETIME>" so an aborted installer
  // never triggers a 10-minute service startup outage.
  if GetProcessTimes(GetCurrentProcess(), CreateFt, ExitFt, KernelFt, UserFt) then
  begin
    CreateTime64 := (Int64(CreateFt.dwHighDateTime) shl 32) or (Int64(CreateFt.dwLowDateTime) and $FFFFFFFF);
    OwnerVal := Format('%u|%s', [GetCurrentProcessId(), IntToStr(CreateTime64)]);
    RegWriteStringValue(HKLM64, REG_KEY, 'InstallerRunningOwner', OwnerVal);
  end
  else
  begin
    RegDeleteValue(HKLM64, REG_KEY, 'InstallerRunningOwner');
  end;
  RegWriteStringValue(HKLM64, REG_KEY, 'InstallerRunning', '1');
  gGuardAcquired := True;
end;

procedure ClearInstallerRunningGuard();
begin
  if not gGuardAcquired then
    Exit;
  RegDeleteValue(HKLM64, REG_KEY, 'InstallerRunning');
  RegDeleteValue(HKLM64, REG_KEY, 'InstallerRunningOwner');
  gGuardAcquired := False;
end;

procedure StopRunningService();
var
  ResultCode: Integer;
  CtrlHwnd: HWND;
  HadCtrlWnd: Boolean;
  WaitMs: Integer;
begin
  // Signal graceful shutdown first so tiger-wind-service flushes SQLite WAL before exit.
  CtrlHwnd := FindWindowByClassName(CTRL_WND_CLASS);
  HadCtrlWnd := (CtrlHwnd <> 0);
  if HadCtrlWnd then
    PostMessage(CtrlHwnd, WM_CLOSE, 0, 0);

  Exec(ExpandConstant('{sys}\taskkill.exe'), '/IM {#MyAppExeName}', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);

  if HadCtrlWnd then
  begin
    WaitMs := 0;
    while (WaitMs < 1500) and (FindWindowByClassName(CTRL_WND_CLASS) <> 0) do
    begin
      Sleep(100);
      WaitMs := WaitMs + 100;
    end;
    // Allow main thread teardown and SQLite WAL close to finish cleanly.
    Sleep(200);
  end
  else if ResultCode = 0 then
  begin
    Sleep(500);
  end;

  // Fallback force-kill in case an older or hung service instance did not exit.
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM {#MyAppExeName}', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Sleep(200);
end;

// Rename-aside helper for in-use DLLs/EXEs so upgrades succeed without forcing running apps to exit.
procedure PrepareLockedFile();
var
  TargetPath: string;
  BackupPath: string;
begin
  TargetPath := ExpandConstant(CurrentFileName);
  if not FileExists(TargetPath) then
    Exit;

  if DeleteFile(TargetPath) then
    Exit;

  BackupPath := Format('%s.old.%u', [TargetPath, GetTickCount()]);
  if RenameFile(TargetPath, BackupPath) then
  begin
    Log('Renamed locked file aside: ' + TargetPath + ' -> ' + BackupPath);
    MoveFileExW(BackupPath, 0, MOVEFILE_DELAY_UNTIL_REBOOT);
  end
  else
  begin
    Log('Warning: could not rename locked file ' + TargetPath);
  end;
end;

procedure GrantAppContainerAcl(const AppDir: string);
var
  ResultCode: Integer;
  Params: string;
  DllPath: string;
begin
  // Grant ALL APPLICATION PACKAGES (S-1-15-2-1) and ALL RESTRICTED APPLICATION PACKAGES
  // (S-1-15-2-2) Read & Execute so UWP / WinUI3 / Start Menu Search can load wind_tsf*.dll.
  Params := Format('"%s" /grant "*S-1-15-2-1:(OI)(CI)(RX)" /grant "*S-1-15-2-2:(OI)(CI)(RX)" /T /Q', [AppDir]);
  Exec(ExpandConstant('{sys}\icacls.exe'), Params, '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Log(Format('icacls dir exit=%d', [ResultCode]));

  DllPath := AppDir + '\wind_tsf.dll';
  if FileExists(DllPath) then
  begin
    Params := Format('"%s" /grant "*S-1-15-2-1:(RX)" /grant "*S-1-15-2-2:(RX)" /Q', [DllPath]);
    Exec(ExpandConstant('{sys}\icacls.exe'), Params, '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  end;

  DllPath := AppDir + '\wind_tsf_x86.dll';
  if FileExists(DllPath) then
  begin
    Params := Format('"%s" /grant "*S-1-15-2-1:(RX)" /grant "*S-1-15-2-2:(RX)" /Q', [DllPath]);
    Exec(ExpandConstant('{sys}\icacls.exe'), Params, '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  end;
end;

procedure RegisterTsfDlls(const AppDir: string);
var
  ResultCode: Integer;
  Dll64: string;
  Dll32: string;
  Regsvr32Wow64: string;
  ExecOk: Boolean;
begin
  Dll64 := AppDir + '\wind_tsf.dll';
  if FileExists(Dll64) then
  begin
    ResultCode := -1;
    ExecOk := Exec(ExpandConstant('{sys}\regsvr32.exe'), Format('/s "%s"', [Dll64]), AppDir, SW_HIDE, ewWaitUntilTerminated, ResultCode);
    Log(Format('regsvr32 x64 ok=%d exit=%d', [Ord(ExecOk), ResultCode]));
    if (not ExecOk) or (ResultCode <> 0) then
    begin
      SuppressibleMsgBox(
        Format(
          'Failed to register 64-bit TSF component "%s" (exit code %d).' + #13#10 +
          'Tiger Mixed IME may not appear in the Windows input switcher until registered as Administrator.', [Dll64, ResultCode]
        ),
        mbError,
        MB_OK,
        IDOK
      );
    end;
  end;

  Dll32 := AppDir + '\wind_tsf_x86.dll';
  Regsvr32Wow64 := ExpandConstant('{syswow64}\regsvr32.exe');
  if FileExists(Dll32) and FileExists(Regsvr32Wow64) then
  begin
    ResultCode := -1;
    ExecOk := Exec(Regsvr32Wow64, Format('/s "%s"', [Dll32]), AppDir, SW_HIDE, ewWaitUntilTerminated, ResultCode);
    Log(Format('regsvr32 x86 ok=%d exit=%d', [Ord(ExecOk), ResultCode]));
  end;
end;

procedure UnregisterTsfDlls(const AppDir: string);
var
  ResultCode: Integer;
  Dll64: string;
  Dll32: string;
  Regsvr32Wow64: string;
begin
  Dll32 := AppDir + '\wind_tsf_x86.dll';
  Regsvr32Wow64 := ExpandConstant('{syswow64}\regsvr32.exe');
  if FileExists(Dll32) and FileExists(Regsvr32Wow64) then
  begin
    Exec(Regsvr32Wow64, Format('/u /s "%s"', [Dll32]), AppDir, SW_HIDE, ewWaitUntilTerminated, ResultCode);
    Log(Format('regsvr32 /u x86 exit=%d', [ResultCode]));
  end;

  Dll64 := AppDir + '\wind_tsf.dll';
  if FileExists(Dll64) then
  begin
    Exec(ExpandConstant('{sys}\regsvr32.exe'), Format('/u /s "%s"', [Dll64]), AppDir, SW_HIDE, ewWaitUntilTerminated, ResultCode);
    Log(Format('regsvr32 /u x64 exit=%d', [ResultCode]));
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  AppDir: string;
begin
  if CurStep = ssInstall then
  begin
    // Set InstallerRunning guard BEFORE stopping service so TSF hosts never respawn it mid-upgrade.
    SetInstallerRunningGuard();
    StopRunningService();
  end
  else if CurStep = ssPostInstall then
  begin
    AppDir := ExpandConstant('{app}');
    // Ensure InstallDir is written before regsvr32 runs RegisterProfile (_ResolveIconFile).
    RegWriteStringValue(HKLM64, REG_KEY, 'InstallDir', AppDir);
    GrantAppContainerAcl(AppDir);
    RegisterTsfDlls(AppDir);
    // Clear InstallerRunning guard only AFTER registration completes.
    ClearInstallerRunningGuard();
  end;
end;

procedure DeinitializeSetup();
begin
  // Safety net: never leave InstallerRunning set if setup is cancelled or fails.
  ClearInstallerRunningGuard();
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  AppDir: string;
begin
  if CurUninstallStep = usUninstall then
  begin
    SetInstallerRunningGuard();
    StopRunningService();
    AppDir := ExpandConstant('{app}');
    UnregisterTsfDlls(AppDir);
  end
  else if CurUninstallStep = usPostUninstall then
  begin
    ClearInstallerRunningGuard();
  end;
end;

procedure DeinitializeUninstall();
begin
  ClearInstallerRunningGuard();
end;
