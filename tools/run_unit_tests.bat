@echo off
setlocal
cd /d "%~dp0.."
if not exist build mkdir build

rem Fast incremental skip when build\unit_tests.exe is newer than all tests/* and src/* files
if exist build\unit_tests.exe (
  powershell -NoProfile -Command "$exe = (Get-Item 'build\unit_tests.exe').LastWriteTimeUtc; $dirty = Get-ChildItem 'tests','src' -Recurse -File -Include *.cpp,*.h | Where-Object { $_.LastWriteTimeUtc -gt $exe } | Select-Object -First 1; if ($dirty) { exit 1 } else { exit 0 }"
  if not errorlevel 1 goto :run_ut
)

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
if not exist build\pugixml.obj cl /nologo /std:c++17 /EHsc /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /I"third_party\minidocx\3rdparty\pugixml-1.13" /Fo:build\pugixml.obj /c third_party\minidocx\3rdparty\pugixml-1.13\pugixml.cpp || exit /b 1
if not exist build\minidocx.obj cl /nologo /std:c++17 /EHsc /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /utf-8 /I"src" /I"third_party\minidocx\src" /I"third_party\minidocx\3rdparty\pugixml-1.13" /Fo:build\minidocx.obj /c third_party\minidocx\src\minidocx.cpp || exit /b 1
if not exist build\miniz.obj cl /nologo /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS /DMINIZ_NO_ZLIB_APIS /I"third_party\miniz" /Fo:build\miniz.obj /c third_party\miniz\miniz.c || exit /b 1
cl /nologo /MP /std:c++17 /EHsc /MT /O2 /W4 /WX /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DMINIZ_NO_ZLIB_APIS /utf-8 /I"src" /I"third_party" /I"third_party\miniz" /I"third_party\minidocx\src" /I"third_party\minidocx\3rdparty\pugixml-1.13" /Fo:build\ /Fe:build\unit_tests.exe tests\unit_tests.cpp src\doc_docx.cpp src\github_direct.cpp build\minidocx.obj build\pugixml.obj build\miniz.obj /link winhttp.lib ws2_32.lib secur32.lib crypt32.lib || exit /b 1

:run_ut
build\unit_tests.exe
