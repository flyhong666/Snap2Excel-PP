@echo off
setlocal
where /q cl
if not errorlevel 1 goto :msvc_ready
if defined VCVARS64 (
  call "%VCVARS64%" >nul 2>&1
  goto :msvc_ready
)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do set "VSDIR=%%i"
if not defined VSDIR for /f "delims=" %%m in ('where MSBuild.exe 2^>nul') do set "MB=%%m"
if not defined VSDIR if defined MB call set "VSDIR=%%MB:\MSBuild\Current\Bin\MSBuild.exe=%%"
if defined VSDIR if not exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" set "VSDIR="
if defined VSDIR call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
:msvc_ready
cd /d "%~dp0"
if not exist obj mkdir obj
cl /nologo /std:c++17 /EHsc /MT /O2 /W4 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DMINIZ_NO_ZLIB_APIS /utf-8 /DUNICODE /D_UNICODE ^
  /I"..\..\..\src" /I"..\..\..\third_party" /I"..\..\..\third_party\miniz" /I"..\..\..\third_party\microtar" ^
  /Fo:obj\ /Fe:resume_test.exe ^
  resume_test.cpp ..\..\..\src\github_direct.cpp ^
  ..\..\..\third_party\miniz\miniz.c ..\..\..\third_party\microtar\microtar.c ^
  /link winhttp.lib ws2_32.lib secur32.lib crypt32.lib advapi32.lib user32.lib
