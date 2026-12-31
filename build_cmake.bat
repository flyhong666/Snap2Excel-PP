@echo off
setlocal
rem Force English MSVC diagnostics so Ninja parses /showIncludes accurately for incremental header tracking.
set "VSLANG=1033"
rem Incremental CMake + Ninja build (--clean or clean wipes build_cmake first).
rem Usage: build_cmake.bat [--clean] [target...]

set "DO_CLEAN=0"
set "TARGETS="
:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--clean" ( set "DO_CLEAN=1" & shift & goto :parse_args )
if /i "%~1"=="clean"   ( set "DO_CLEAN=1" & shift & goto :parse_args )
set "TARGETS=%TARGETS% %~1"
shift
goto :parse_args
:args_done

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
set "VSLANG=1033"
where /q cl
if errorlevel 1 (
  echo [!] MSVC 'cl' not found. Run from a Developer Command Prompt, or set VCVARS64 to the path of vcvars64.bat.
  exit /b 1
)

cd /d "%~dp0"
if "%DO_CLEAN%"=="1" if exist build_cmake rmdir /s /q build_cmake
if not exist build_cmake\build.ninja (
  cmake -S . -B build_cmake -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl || exit /b 1
)
rem Throttle Ninja parallelism automatically when free physical RAM is low so 4+ concurrent
rem heavy cl.exe /O2 translation units do not thrash pagefile.sys on the system SSD.
if not defined CMAKE_BUILD_PARALLEL_LEVEL (
  for /f "usebackq delims=" %%m in (`powershell -NoProfile -Command "$mb=[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024); if ($mb -lt 900) { 1 } elseif ($mb -lt 2200) { 2 } else { 0 }" 2^>nul`) do (
    if not "%%m"=="0" set "CMAKE_BUILD_PARALLEL_LEVEL=%%m"
  )
)
if defined TARGETS (
  cmake --build build_cmake --target %TARGETS% || exit /b 1
) else (
  cmake --build build_cmake || exit /b 1
)
