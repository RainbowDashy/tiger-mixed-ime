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
OutputBaseFilename=TigerMixedIME-Wind-{#MyAppVersion}-{#ModelTier}-setup
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=no
RestartApplications=no
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "autostart"; Description: "Start Tiger Mixed IME service automatically at sign-in (HKCU Run)"; GroupDescription: "Additional options:"

[Files]
Source: "{#StageDir}\tiger-wind-service.exe"; DestDir: "{app}"; Flags: ignoreversion; BeforeInstall: PrepareLockedFile
Source: "{#StageDir}\wind_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion; BeforeInstall: PrepareLockedFile
Source: "{#StageDir}\wind_tsf_x86.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist; BeforeInstall: PrepareLockedFile
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\NOTICE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\themes\*"; DestDir: "{app}\themes"; Flags: ignoreversion recursesubdirs createallsubdirs

[Registry]
; Write InstallDir in the 64-bit HKLM view (read via KEY_WOW64_64KEY by both x64 and x86 TSF DLLs
; and by tiger-wind-service.exe).
Root: HKLM64; Subkey: "{#MyRegKey}"; ValueType: string; ValueName: "InstallDir"; ValueData: "{app}"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "{#MyAppShortName}"; ValueData: """{app}\{#MyAppExeName}"""; Tasks: autostart; Flags: uninsdeletevalue

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Description: "Launch Tiger Mixed IME service"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
const
  MOVEFILE_DELAY_UNTIL_REBOOT = $4;
  REG_KEY = '{#MyRegKey}';

function MoveFileExW(lpExistingFileName: string; lpNewFileName: LongInt; dwFlags: DWORD): BOOL;
  external 'MoveFileExW@kernel32.dll stdcall';

function GetTickCount(): DWORD;
  external 'GetTickCount@kernel32.dll stdcall';

procedure SetInstallerRunningGuard();
begin
  // Matches wind_tsf/src/IPCClient.cpp _InstallerGuardBlocks():
  // InstallerRunning must be "1" (8-WCHAR buffer compatibility) in HKLM 64-bit view.
  RegDeleteValue(HKLM64, REG_KEY, 'InstallerRunningOwner');
  RegWriteStringValue(HKLM64, REG_KEY, 'InstallerRunning', '1');
end;

procedure ClearInstallerRunningGuard();
begin
  RegDeleteValue(HKLM64, REG_KEY, 'InstallerRunning');
  RegDeleteValue(HKLM64, REG_KEY, 'InstallerRunningOwner');
end;

procedure StopRunningService();
var
  ResultCode: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM {#MyAppExeName}', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Sleep(300);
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
begin
  Dll64 := AppDir + '\wind_tsf.dll';
  if FileExists(Dll64) then
  begin
    Exec(ExpandConstant('{sys}\regsvr32.exe'), Format('/s "%s"', [Dll64]), AppDir, SW_HIDE, ewWaitUntilTerminated, ResultCode);
    Log(Format('regsvr32 x64 exit=%d', [ResultCode]));
  end;

  Dll32 := AppDir + '\wind_tsf_x86.dll';
  Regsvr32Wow64 := ExpandConstant('{syswow64}\regsvr32.exe');
  if FileExists(Dll32) and FileExists(Regsvr32Wow64) then
  begin
    Exec(Regsvr32Wow64, Format('/s "%s"', [Dll32]), AppDir, SW_HIDE, ewWaitUntilTerminated, ResultCode);
    Log(Format('regsvr32 x86 exit=%d', [ResultCode]));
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
