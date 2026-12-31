[Setup]
AppId={{A7E28CCC-C096-4D82-B749-126AEFB34499}
AppName=Aegis Camera
AppVersion=1.0.1
AppPublisher=Lenex
AppSupportURL=https://me.lenex.dev/aegis
DefaultDirName={localappdata}\Programs\Aegis Camera
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
DisableProgramGroupPage=yes
DisableDirPage=auto
WizardStyle=modern
SetupIconFile=assets\icons\icon.ico
UninstallDisplayIcon={app}\AEGIS Camera.exe
OutputDir=release
OutputBaseFilename=Aegis-Camera-Setup
Compression=lzma2/fast
SolidCompression=yes
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; Flags: unchecked

[Files]
Source: "dist\AEGIS Camera\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion createallsubdirs

[Icons]
Name: "{userprograms}\Aegis Camera"; Filename: "{app}\AEGIS Camera.exe"
Name: "{userdesktop}\Aegis Camera"; Filename: "{app}\AEGIS Camera.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\AEGIS Camera.exe"; Description: "Open Aegis Camera"; Flags: postinstall nowait skipifsilent
