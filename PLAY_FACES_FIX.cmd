@echo off
setlocal
rem Compatibility shortcut for PLAY_FRAMEGEN.cmd.
rem Usage: PLAY_FACES_FIX.cmd [mode 1-6], default mode 1.
set "PS1=%~dp0scripts\play-gta6-framegen.ps1"
set "PSH=powershell"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=1"
where pwsh >nul 2>nul && set "PSH=pwsh"
if "%PSH%"=="powershell" if exist "C:\Program Files\PowerShell\7\pwsh.exe" set "PSH=C:\Program Files\PowerShell\7\pwsh.exe"

if not exist "%PS1%" (
  echo Not found: %PS1%
  pause
  exit /b 1
)

"%PSH%" -NoProfile -ExecutionPolicy Bypass -File "%PS1%" -Mode %MODE%
echo.
pause
