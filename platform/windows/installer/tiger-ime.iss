; Inno Setup Script for Tiger Mixed IME (虎码混输) — Windows x64
; Build with: iscc /DAppVersion=0.1.0 platform\windows\installer\tiger-ime.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#define AppName "Tiger Mixed IME"
#define AppDisplayName "Tiger Mixed IME (虎码混输)"
#define AppPublisher "Tiger Mixed IME Contributors"
#define AppURL "http://127.0.0.1:4399"

[Setup]
AppId={{A7C4E910-5B32-4D8A-9F11-7E2C604B3A99}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppDisplayName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
DefaultDirName={autopf}\TigerMixedIME
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir=..\..\..\dist\windows
OutputBaseFilename=TigerMixedIME-{#AppVersion}-x64-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "autostart"; Description: "Start Tiger Mixed IME daemon automatically at Windows sign-in"; GroupDescription: "Startup:"

[Dirs]
; Ensure per-user data directory exists without touching existing user_habits.db or config.json on upgrade.
Name: "{localappdata}\TigerMixedIME"; Flags: uninsneveruninstall

[Files]
; Core daemon & TSF COM DLL (built from Cargo release artifacts)
Source: "..\..\..\target\x86_64-pc-windows-msvc\release\tiger-daemon.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\x86_64-pc-windows-msvc\release\tiger_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "..\target\x86_64-pc-windows-msvc\release\render-helper.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

; Dictionary & language model assets
Source: "..\..\..\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs createallsubdirs

; Portable helper scripts
Source: "install.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "uninstall.bat"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Tiger Mixed IME Settings"; Filename: "{#AppURL}"; Comment: "Open Tiger Mixed IME Settings & Sandbox UI (http://127.0.0.1:4399)"
Name: "{group}\Start Tiger Daemon"; Filename: "{app}\tiger-daemon.exe"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "TigerMixedIMEDaemon"; ValueData: """{app}\tiger-daemon.exe"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
; Register Windows TSF Text Input Processor COM DLL
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""{app}\tiger_tsf.dll"""; StatusMsg: "Registering Tiger Mixed IME (TSF)..."; Flags: runhidden waituntilterminated
; Launch background daemon after installation completes
Filename: "{app}\tiger-daemon.exe"; WorkingDir: "{app}"; Description: "Launch Tiger Mixed IME daemon"; Flags: nowait postinstall skipifsilent

[UninstallRun]
; Stop running daemon before unregistering the TSF DLL
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM tiger-daemon.exe"; Flags: runhidden waituntilterminated; RunOnceId: "StopTigerDaemon"
Filename: "{sys}\regsvr32.exe"; Parameters: "/u /s ""{app}\tiger_tsf.dll"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregTigerTsf"

[Code]
// Stop any running tiger-daemon.exe before in-place upgrade while preserving
// %LOCALAPPDATA%\TigerMixedIME\user_habits.db and config.json untouched.
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ResultCode: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM tiger-daemon.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
  Result := '';
end;
