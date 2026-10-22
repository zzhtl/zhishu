Unicode true
!include "MUI2.nsh"
!include "WinMessages.nsh"
Name "知书"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\zhishu"
RequestExecutionLevel user
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
Section "Install"
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD}\*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$SMPROGRAMS\知书.lnk" "$INSTDIR\zhishu-desktop.exe"
  nsExec::ExecToLog 'powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$INSTDIR\windows-path.ps1" -Directory "$INSTDIR"'
  Pop $0
  StrCmp $0 "0" +2
    MessageBox MB_ICONEXCLAMATION "程序已安装，但 PATH 更新失败。CLI 位于 $INSTDIR\zhishu.exe。"
  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=5000
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\zhishu" "DisplayName" "知书"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\zhishu" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\zhishu" "UninstallString" '$"$INSTDIR\Uninstall.exe$"'
SectionEnd
Section "Uninstall"
  nsExec::ExecToLog 'powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$INSTDIR\windows-path.ps1" -Directory "$INSTDIR" -Remove'
  Pop $0
  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=5000
  Delete "$SMPROGRAMS\知书.lnk"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\zhishu"
  !include "${DELETE_MANIFEST}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  ; Knowledge data is deliberately retained in the separate user data directory.
SectionEnd
