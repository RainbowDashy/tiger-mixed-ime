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
CloseApplications=yes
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
Source: "..\..\..\target\{#TargetSubdir}\tiger-mixed-ime-daemon.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\{#TargetSubdir}\tiger_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\target\{#TargetSubdir}\render-helper.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

; Dictionary & language model assets
Source: "..\..\..\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs createallsubdirs

; Portable helper scripts
Source: "install.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "uninstall.bat"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\tiger-mixed-ime Settings"; Filename: "{#AppURL}"; Comment: "Open tiger-mixed-ime Settings & Sandbox UI (http://127.0.0.1:4399)"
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

[Code]
// Stop any running tiger-mixed-ime-daemon.exe before in-place upgrade while preserving
// %LOCALAPPDATA%\tiger-mixed-ime\user_habits.db and config.json untouched.
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ResultCode: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM tiger-mixed-ime-daemon.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Result := '';
end;
