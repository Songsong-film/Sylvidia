; Windows installer. Built by the "installer" target:
;   makensis /INPUTCHARSET UTF8 /DVERSION=0.1.1 /DLABEL="0.1.1 Beta" /DBUNDLE=...\Sylvidia.ofx.bundle /DOUT=...\Setup.exe installer.nsi
; Silent use: Setup.exe /S, uninstall.exe /S. Exit codes: 0 done, 2 failed, 3 the plug-in is in use.
Unicode true
ManifestDPIAware true
RequestExecutionLevel admin
SetCompressor /SOLID lzma
SetCompressorDictSize 32

!include "MUI2.nsh"
!include "x64.nsh"
!include "FileFunc.nsh"

!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\Sylvidia"
!define TARGET "$COMMONFILES64\OFX\Plugins\Sylvidia.ofx.bundle"

Name "Sylvidia ${LABEL}"
OutFile "${OUT}"
InstallDir "$PROGRAMFILES64\Sylvidia"   ; only the uninstaller lives here, OFX plug-ins have one fixed folder
BrandingText "Sylvidia ${LABEL}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "Sylvidia"
VIAddVersionKey "FileDescription" "Sylvidia ${LABEL} Setup"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${LABEL}"
VIAddVersionKey "LegalCopyright" "Sylvidia"

!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TEXT "$(Welcome)"
!define MUI_FINISHPAGE_TEXT "$(Done)"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "Korean"

LangString Welcome ${LANG_ENGLISH} "This installs the Sylvidia OpenFX plug-in for DaVinci Resolve into$\r$\n${TARGET}$\r$\n$\r$\nClose DaVinci Resolve before you continue. An older version is replaced; analyzed scenes are kept."
LangString Welcome ${LANG_KOREAN} "DaVinci Resolve용 Sylvidia OpenFX 플러그인을 다음 위치에 설치합니다.$\r$\n${TARGET}$\r$\n$\r$\n계속하기 전에 DaVinci Resolve를 종료하세요. 이전 버전은 교체되고, 장면 분석 결과는 유지됩니다."
LangString Done ${LANG_ENGLISH} "Start DaVinci Resolve and look for Sylvidia in the Effects library on the Color page."
LangString Done ${LANG_KOREAN} "DaVinci Resolve를 실행하고 Color 페이지의 Effects 목록에서 Sylvidia를 찾으세요."
LangString InUse ${LANG_ENGLISH} "Sylvidia is in use. Close DaVinci Resolve, then choose Retry."
LangString InUse ${LANG_KOREAN} "Sylvidia가 사용 중입니다. DaVinci Resolve를 종료한 다음 '다시 시도'를 누르세요."
LangString Failed ${LANG_ENGLISH} "The files could not be replaced. Restart Windows and run the installer again."
LangString Failed ${LANG_KOREAN} "파일을 교체하지 못했습니다. Windows를 다시 시작한 뒤 설치를 다시 실행하세요."
LangString Only64 ${LANG_ENGLISH} "Sylvidia needs 64-bit Windows."
LangString Only64 ${LANG_KOREAN} "Sylvidia는 64비트 Windows에서만 쓸 수 있습니다."
LangString CudaGone ${LANG_ENGLISH} "The optional CUDA depth libraries were removed with the old version. Run add_cuda_depth.py again if you want to keep using them."
LangString CudaGone ${LANG_KOREAN} "따로 추가했던 CUDA 깊이 추정 라이브러리는 이전 버전과 함께 지워졌습니다. 계속 쓰려면 add_cuda_depth.py를 다시 실행하세요."

; A loaded plug-in cannot be opened for writing
!macro WaitUntilFree
  retry:
  IfFileExists "${TARGET}\Contents\Win64\Sylvidia.ofx" 0 free
  ClearErrors
  FileOpen $0 "${TARGET}\Contents\Win64\Sylvidia.ofx" a
  IfErrors 0 close
  MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "$(InUse)" /SD IDCANCEL IDRETRY retry
  SetErrorLevel 3
  Quit
  close:
  FileClose $0
  free:
!macroend

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "$(Only64)" /SD IDOK
    SetErrorLevel 2
    Quit
  ${EndIf}
  SetRegView 64
FunctionEnd

Section "Sylvidia"
  SetShellVarContext all
  !insertmacro WaitUntilFree
  StrCpy $1 0
  IfFileExists "${TARGET}\Contents\Resources\runtime\win-x64\onnxruntime_providers_cuda.dll" 0 +2
  StrCpy $1 1

  ClearErrors
  RMDir /r "${TARGET}"
  IfFileExists "${TARGET}\*.*" failed
  ClearErrors
  SetOutPath "${TARGET}"
  File /r "${BUNDLE}\*.*"
  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\uninstall.exe"
  IfErrors failed

  WriteRegStr HKLM "${UNINST}" "DisplayName" "Sylvidia ${LABEL}"
  WriteRegStr HKLM "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKLM "${UNINST}" "Publisher" "Songsong-film"
  WriteRegStr HKLM "${UNINST}" "URLInfoAbout" "https://github.com/Songsong-film/Sylvidia"
  WriteRegStr HKLM "${UNINST}" "InstallLocation" "${TARGET}"
  WriteRegStr HKLM "${UNINST}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKLM "${UNINST}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKLM "${UNINST}" "NoModify" 1
  WriteRegDWORD HKLM "${UNINST}" "NoRepair" 1
  ${GetSize} "${TARGET}" "/S=0K" $0 $2 $3
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKLM "${UNINST}" "EstimatedSize" "$0"
  StrCmp $1 1 0 +2
  MessageBox MB_OK|MB_ICONINFORMATION "$(CudaGone)" /SD IDOK
  Goto end
  failed:
  MessageBox MB_OK|MB_ICONSTOP "$(Failed)" /SD IDOK
  SetErrorLevel 2
  Abort
  end:
SectionEnd

Function un.onInit
  SetRegView 64
FunctionEnd

Section "Uninstall"
  SetShellVarContext all
  !insertmacro WaitUntilFree
  RMDir /r "${TARGET}"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKLM "${UNINST}"
SectionEnd
