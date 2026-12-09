; Inno Setup Script for tiger-mixed-ime — Windows x64

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef TargetSubdir
  #define TargetSubdir "release"
#endif
#ifndef VariantSuffix
  #define VariantSuffix ""
#endif
#ifndef ModelSourceDir
  #define ModelSourceDir ""
#endif

#define AppName "tiger-mixed-ime"
#define AppPublisher "tiger-mixed-ime Contributors"
#define AppURL "http://127.0.0.1:4399"

[Setup]
AppId={{A7C4E910-5B32-4D8A-9F11-7E2C604B3A99}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={autopf}\tiger-mixed-ime
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir=..\..\..\dist\windows
OutputBaseFilename=tiger-mixed-ime-{#AppVersion}-x64{#VariantSuffix}-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=no
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "autostart"; Description: "Start tiger-mixed-ime daemon automatically at Windows sign-in"; GroupDescription: "Startup:"

[Dirs]
Name: "{localappdata}\tiger-mixed-ime"; Flags: uninsneveruninstall
Name: "{localappdata}\tiger-mixed-ime\models"; Flags: uninsneveruninstall

[Files]
Source: "..\..\..\target\{#TargetSubdir}\tiger-mixed-ime-daemon.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace; BeforeInstall: PrepareLockedFile
Source: "..\target\{#TargetSubdir}\tiger_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete; BeforeInstall: PrepareLockedFile
Source: "..\target\{#TargetSubdir}\render-helper.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\..\..\data\*"; DestDir: "{app}\data"; Excludes: "user_habits.db*,config.json,*.bin,*.tgrnn,.tiger-*"; Flags: ignoreversion recursesubdirs createallsubdirs
#if ModelSourceDir != ""
Source: "{#ModelSourceDir}\*.bin"; DestDir: "{app}\data"; Flags: ignoreversion
Source: "{#ModelSourceDir}\*.tgrnn"; DestDir: "{app}\data"; Flags: ignoreversion
#endif
Source: "install.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "uninstall.bat"; DestDir: "{app}"; Flags: ignoreversion

#if ModelSourceDir != ""
[InstallDelete]
Type: files; Name: "{app}\data\*.bin"
Type: files; Name: "{app}\data\*.tgrnn"
#endif

[Icons]
Name: "{group}\tiger-mixed-ime Settings"; Filename: "{#AppURL}"; Comment: "Open tiger-mixed-ime Settings (http://127.0.0.1:4399)"
Name: "{group}\Start tiger-mixed-ime Daemon"; Filename: "{app}\tiger-mixed-ime-daemon.exe"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "tiger-mixed-ime-daemon"; ValueData: """{app}\tiger-mixed-ime-daemon.exe"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{sys}\icacls.exe"; Parameters: """{app}\tiger_tsf.dll"" /grant ""*S-1-15-2-1:(RX)"" /grant ""*S-1-15-2-2:(RX)"""; StatusMsg: "Configuring AppContainer permissions for tiger_tsf.dll..."; Flags: runhidden waituntilterminated
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""{app}\tiger_tsf.dll"""; StatusMsg: "Registering tiger-mixed-ime (TSF)..."; Flags: runhidden waituntilterminated
Filename: "{app}\tiger-mixed-ime-daemon.exe"; WorkingDir: "{app}"; Description: "Launch tiger-mixed-ime daemon"; Flags: nowait postinstall skipifsilent runasoriginaluser

[UninstallRun]
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM tiger-mixed-ime-daemon.exe"; Flags: runhidden waituntilterminated; RunOnceId: "StopTigerMixedImeDaemon"
Filename: "{sys}\regsvr32.exe"; Parameters: "/u /s ""{app}\tiger_tsf.dll"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregTigerTsf"

[UninstallDelete]
Type: files; Name: "{app}\tiger_tsf.dll.old.*"
Type: files; Name: "{app}\tiger-mixed-ime-daemon.exe.old.*"

[Code]
const
  WM_CLOSE = $0010;

procedure StopRunningDaemon;
var
  Wnd: HWND;
  ResultCode, Attempt: Integer;
begin
  Wnd := FindWindowByClassName('TigerMixedImeTrayWindow');
  if Wnd <> 0 then
  begin
    PostMessage(Wnd, WM_CLOSE, 0, 0);
    for Attempt := 1 to 20 do
    begin
      Sleep(100);
      if FindWindowByClassName('TigerMixedImeTrayWindow') = 0 then Break;
    end;
    Sleep(150);
  end;
  if Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM tiger-mixed-ime-daemon.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0) then
    Sleep(250);
end;

procedure CleanupStaleOldFiles(const BasePath: String);
var
  FindRec: TFindRec;
  Dir: String;
begin
  Dir := ExtractFilePath(BasePath);
  if FindFirst(BasePath + '.old.*', FindRec) then
  try
    repeat
      if (FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY) = 0 then
        DeleteFile(Dir + FindRec.Name);
    until not FindNext(FindRec);
  finally
    FindClose(FindRec);
  end;
end;

// Rename in-use TSF DLL/EXE aside within the same directory so upgrades never force apps closed.
procedure PrepareLockedFile;
var
  FilePath, OldPath: String;
  Index: Integer;
begin
  FilePath := ExpandConstant(CurrentFileName);
  CleanupStaleOldFiles(FilePath);
  if (not FileExists(FilePath)) or DeleteFile(FilePath) then Exit;

  Index := 1;
  OldPath := FilePath + '.old.' + IntToStr(Index);
  while FileExists(OldPath) and (Index < 1000) do
  begin
    Index := Index + 1;
    OldPath := FilePath + '.old.' + IntToStr(Index);
  end;

  if RenameFile(FilePath, OldPath) then
  try
    RestartReplace(OldPath, '');
  except
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  StopRunningDaemon;
  Result := '';
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then StopRunningDaemon;
end;
