@echo off
rem Rebuild Qwen38Launcher.exe from Launcher.cs.
rem The .NET Framework csc.exe ships with Windows, so no toolchain install is needed.
setlocal
cd /d "%~dp0"
set CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe
if not exist "%CSC%" set CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe

echo building Qwen38Launcher.exe ...
tasklist /FI "IMAGENAME eq Qwen38Launcher.exe" 2>NUL | find /I "Qwen38Launcher.exe" >NUL
if not errorlevel 1 (
  echo ERROR: Qwen38Launcher.exe is still running - close the panel first, then rebuild.
  echo        the running server is not affected by closing the panel.
  exit /b 1
)

"%CSC%" /nologo /target:winexe /optimize+ /codepage:65001 /utf8output ^
  /out:Qwen38Launcher.exe /win32manifest:app.manifest ^
  /reference:System.Windows.Forms.dll /reference:System.Drawing.dll /reference:System.Core.dll ^
  Launcher.cs

if errorlevel 1 (
  echo BUILD FAILED
  exit /b 1
)
echo OK: %~dp0Qwen38Launcher.exe
endlocal
