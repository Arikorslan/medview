; Inno Setup script for MedView (Windows)
; Build the EXE first with build_windows_nuitka.cmd, then compile this script with Inno Setup.

#define MyAppName "MedView DICOM Viewer"
#define MyAppVersion "0.2.0"
#define MyAppPublisher "MedView"
#define MyAppExeName "MedView.exe"

[Setup]
AppId={{A7F2C7D1-4F4A-4D2B-9E8B-5D6A2F1C9B10}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\MedView
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
; Output installer
OutputDir=build\installer
OutputBaseFilename=MedView-Setup-{#MyAppVersion}
SetupIconFile=medview\resources\app_icon.ico
Compression=lzma
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "build\MedView.exe"; DestDir: "{app}"; Flags: ignoreversion
; If you build standalone folder mode instead of onefile, use:
; Source: "build\run.dist\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
