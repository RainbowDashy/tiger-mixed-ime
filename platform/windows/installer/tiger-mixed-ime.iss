; Inno Setup Script for tiger-mixed-ime — Windows x64
; Build with: iscc /DAppVersion=0.1.0 platform\windows\installer\tiger-mixed-ime.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#ifndef TargetSubdir
  #define TargetSubdir "release"
#endif

#define AppName "tiger-mixed-ime"
#define AppDisplayName "tiger-mixed-ime"
#define AppPublisher "tiger-mixed-ime Contributors"
#define AppURL "http://127.0.0.1:4399"

[Setup]
AppId={{A7C4E910-5B32-4D8A-9F11-7E2C604B3A99}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppDisplayName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={autopf}\tiger-mixed-ime
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir=..\..\..\dist\windows
OutputBaseFilename=tiger-mixed-ime-{#AppVersion}-x64-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
; Do not prompt users to close browsers, Explorer, or chat apps that hold tiger_tsf.dll via TSF.
; Setup stops tiger-mixed-ime-daemon.exe itself and renames any in-use TSF DLL aside cleanly.
CloseApplications=no
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "autostart"; Description: "Start tiger-mixed-ime daemon automatically at Windows sign-in"; GroupDescription: "Startup:"

[Dirs]
; Ensure per-user data and optional models directories exist without touching existing user_habits.db or config.json on upgrade.
Name: "{localappdata}\tiger-mixed-ime"; Flags: uninsneveruninstall
Name: "{localappdata}\tiger-mixed-ime\models"; Flags: uninsneveruninstall

[Files]
; Core daemon & TSF COM DLL (built from Cargo release artifacts)
Source: "..\..\..\target\{#TargetSubdir}\tiger-mixed-ime-daemon.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace; BeforeInstall: PrepareLockedFile
Source: "..\target\{#TargetSubdir}\tiger_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete; BeforeInstall: PrepareLockedFile
Source: "..\target\{#TargetSubdir}\render-helper.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

; Dictionary & language model assets
Source: "..\..\..\data\*"; DestDir: "{app}\data"; Excludes: "user_habits.db*,config.json,*.bin,*.tgrnn,.tiger-*"; Flags: ignoreversion recursesubdirs createallsubdirs

; Portable helper scripts
Source: "install.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "uninstall.bat"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\tiger-mixed-ime Settings"; Filename: "{#AppURL}"; Comment: "Open tiger-mixed-ime Settings (http://127.0.0.1:4399)"
Name: "{group}\Start tiger-mixed-ime Daemon"; Filename: "{app}\tiger-mixed-ime-daemon.exe"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "tiger-mixed-ime-daemon"; ValueData: """{app}\tiger-mixed-ime-daemon.exe"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
; Register Windows TSF Text Input Processor COM DLL
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""{app}\tiger_tsf.dll"""; StatusMsg: "Registering tiger-mixed-ime (TSF)..."; Flags: runhidden waituntilterminated
; Launch background daemon as the non-elevated desktop user after installation completes
Filename: "{app}\tiger-mixed-ime-daemon.exe"; WorkingDir: "{app}"; Description: "Launch tiger-mixed-ime daemon"; Flags: nowait postinstall skipifsilent runasoriginaluser

[UninstallRun]
; Stop running daemon before unregistering the TSF DLL
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM tiger-mixed-ime-daemon.exe"; Flags: runhidden waituntilterminated; RunOnceId: "StopTigerMixedImeDaemon"
Filename: "{sys}\regsvr32.exe"; Parameters: "/u /s ""{app}\tiger_tsf.dll"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregTigerTsf"

[UninstallDelete]
Type: files; Name: "{app}\tiger_tsf.dll.old.*"
Type: files; Name: "{app}\tiger-mixed-ime-daemon.exe.old.*"

[Code]
const
  WM_CLOSE = $0010;

// Stop any running tiger-mixed-ime-daemon.exe cleanly (removing its system tray icon first,
// then falling back to taskkill /F) without touching any user apps.
procedure StopRunningDaemon;
var
  Wnd: HWND;
  ResultCode: Integer;
  Attempt: Integer;
begin
  Wnd := FindWindowByClassName('TigerMixedImeTrayWindow');
  if Wnd <> 0 then
  begin
    PostMessage(Wnd, WM_CLOSE, 0, 0);
    for Attempt := 1 to 20 do
    begin
      Sleep(100);
      if FindWindowByClassName('TigerMixedImeTrayWindow') = 0 then
        Break;
    end;
    Sleep(150);
  end;

  if Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM tiger-mixed-ime-daemon.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
  begin
    if ResultCode = 0 then
      Sleep(250);
  end;
end;

// Remove any unlocked *.old.* leftovers from previous in-place upgrades.
procedure CleanupStaleOldFiles(const BasePath: String);
var
  FindRec: TFindRec;
  Dir: String;
begin
  Dir := ExtractFilePath(BasePath);
  if FindFirst(BasePath + '.old.*', FindRec) then
  begin
    try
      repeat
        if (FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY) = 0 then
          DeleteFile(Dir + FindRec.Name);
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end;
end;

// Windows allows renaming a loaded DLL/EXE within the same directory even while Explorer,
// browsers, or chat apps keep tiger_tsf.dll mapped in-process. Moving the old binary aside
// lets Setup install and register the new binary immediately without closing user apps or
// prompting for a reboot, while scheduling the renamed backup for silent deletion at next boot.
procedure PrepareLockedFile;
var
  FilePath: String;
  OldPath: String;
  Index: Integer;
begin
  FilePath := ExpandConstant(CurrentFileName);
  CleanupStaleOldFiles(FilePath);

  if not FileExists(FilePath) then
    Exit;
  if DeleteFile(FilePath) then
    Exit;

  Index := 1;
  OldPath := FilePath + '.old.' + IntToStr(Index);
  while FileExists(OldPath) and (Index < 1000) do
  begin
    Index := Index + 1;
    OldPath := FilePath + '.old.' + IntToStr(Index);
  end;

  if RenameFile(FilePath, OldPath) then
  begin
    try
      RestartReplace(OldPath, '');
    except
      // Best-effort cleanup on next reboot; stale .old.* files are also swept on future runs.
    end;
  end;
end;

// Stop any running tiger-mixed-ime-daemon.exe before in-place upgrade while preserving
// %LOCALAPPDATA%\tiger-mixed-ime\user_habits.db and config.json untouched.
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  StopRunningDaemon;
  Result := '';
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    StopRunningDaemon;
end;
