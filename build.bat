@echo off
setlocal
rem --- Configure the MSVC x64 environment (no absolute path hard-coded) --------
rem Skip if cl is already available (e.g. from a Developer Command Prompt).
where /q cl
if not errorlevel 1 goto :msvc_ready

if defined VCVARS64 (
  call "%VCVARS64%" >nul 2>&1
  goto :msvc_ready
)

rem Locate Visual Studio without hard-coding a drive or path:
rem  1) registered installs are reported by vswhere (under Program Files (x86));
rem  2) otherwise derive the root from MSBuild.exe on PATH (portable layout).
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do set "VSDIR=%%i"
if not defined VSDIR for /f "delims=" %%m in ('where MSBuild.exe 2^>nul') do set "MB=%%m"
if not defined VSDIR if defined MB call set "VSDIR=%%MB:\MSBuild\Current\Bin\MSBuild.exe=%%"
if defined VSDIR if not exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" set "VSDIR="
if defined VSDIR call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1

:msvc_ready
where /q cl
if errorlevel 1 echo [!] MSVC 'cl' not found. Run from a Developer Command Prompt, or set VCVARS64 to the path of vcvars64.bat.

rem Build relative to this script's directory (repository root).
cd /d "%~dp0"
if not exist build mkdir build
rem Our sources are UTF-8 (Chinese UI strings); clipper.cpp is Latin-1, so it is compiled separately.
rem /W4 /WX: highest warning level, warnings are errors. Vendored clipper.cpp is built
rem at /W0 because it is not ours to clean up.
set "LLAMA_CFLAGS="
set "LLAMA_LFLAGS="
set "LLAMA_LIBS="
if exist "third_party\llama\include\llama.h" if exist "third_party\llama\include\mtmd.h" if exist "third_party\llama\lib\llama.lib" if exist "third_party\llama\lib\mtmd.lib" (
  echo [OK] Native llama.cpp SDK detected - enabling SNAP2EXCEL_ENABLE_LLAMA
  set "LLAMA_CFLAGS=/DSNAP2EXCEL_ENABLE_LLAMA=1 /I"third_party\llama\include""
  set "LLAMA_LFLAGS=/DELAYLOAD:llama.dll /DELAYLOAD:mtmd.dll /LIBPATH:"third_party\llama\lib""
  set "LLAMA_LIBS=llama.lib mtmd.lib ggml.lib"
)
cl /nologo /MP /std:c++17 /EHsc /MT /O2 /W4 /WX /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /utf-8 %LLAMA_CFLAGS% ^
  /I"src" /I"third_party" ^
  /I"third_party\minidocx\src" /I"third_party\minidocx\3rdparty\pugixml-1.13" ^
  /I"third_party\onnxruntime\include" ^
  /I"third_party\opencv5_install\include" ^
  /I"third_party\pdfium\include" ^
  /Fo:build\ /Fd:build\vc.pdb ^
  /c src\main.cpp src\model_fetch.cpp src\mirror_fetch.cpp src\github_direct.cpp src\dl_models.cpp src\recognizer.cpp src\mineru_table.cpp src\mineru_vlm.cpp src\cloud_ocr.cpp src\tencent_ocr.cpp src\pdf_render.cpp src\pdf_text.cpp src\doc_docx.cpp src\doc_converter.cpp
if not exist build\clipper.obj cl /nologo /std:c++17 /EHsc /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /utf-8 ^
  /I"src" /I"third_party" ^
  /Fo:build\clipper.obj /c third_party\clipper.cpp
if not exist build\minidocx.obj cl /nologo /std:c++17 /EHsc /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /utf-8 ^
  /I"src" /I"third_party\minidocx\src" /I"third_party\minidocx\3rdparty\pugixml-1.13" ^
  /Fo:build\minidocx.obj /c third_party\minidocx\src\minidocx.cpp
if not exist build\pugixml.obj cl /nologo /std:c++17 /EHsc /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /utf-8 ^
  /I"third_party\minidocx\3rdparty\pugixml-1.13" ^
  /Fo:build\pugixml.obj /c third_party\minidocx\3rdparty\pugixml.cpp
if not exist build\miniz.obj cl /nologo /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS /DMINIZ_NO_ZLIB_APIS ^
  /I"third_party\miniz" ^
  /Fo:build\miniz.obj /c third_party\miniz\miniz.c
if not exist build\microtar.obj cl /nologo /MT /O2 /W0 /D_CRT_SECURE_NO_WARNINGS ^
  /I"third_party\microtar" ^
  /Fo:build\microtar.obj /c third_party\microtar\microtar.c
rem CLI exe icon: same resources/app.rc as the GUI (resources/app.ico).
rc /nologo /I resources /fo build\app.res resources\app.rc
rem paddle_inference.dll is delay-loaded so a broken local runtime (no AVX, missing
rem vcomp140.dll, enterprise policy blocking the unsigned DLL) fails on the first local
rem recognition with a readable message instead of killing the process in the loader
rem (0xc0000142) before main() runs. See src/runtime_check.h.
cl /nologo /MT /Fe:build\Snap2Excel-PP-cli.exe ^
  build\main.obj build\model_fetch.obj build\mirror_fetch.obj build\github_direct.obj build\dl_models.obj build\recognizer.obj build\mineru_table.obj build\mineru_vlm.obj build\cloud_ocr.obj build\tencent_ocr.obj build\pdf_render.obj build\pdf_text.obj build\doc_docx.obj build\doc_converter.obj build\minidocx.obj build\pugixml.obj build\clipper.obj ^
  build\miniz.obj build\microtar.obj ^
  build\app.res ^
  /link /MANIFEST:NO /WX /DELAYLOAD:onnxruntime.dll %LLAMA_LFLAGS% delayimp.lib /LIBPATH:"third_party\onnxruntime\lib" ^
  /LIBPATH:"third_party\opencv5_install\x64\vc17\staticlib" ^
  /LIBPATH:"third_party\pdfium\lib" ^
  onnxruntime.lib ^
  opencv_imgcodecs500.lib opencv_imgproc500.lib opencv_geometry500.lib opencv_flann500.lib opencv_features500.lib opencv_core500.lib ^
  libjpeg-turbo.lib libpng.lib zlib.lib libclapack.lib winhttp.lib ws2_32.lib secur32.lib windowscodecs.lib bcrypt.lib crypt32.lib ^
  user32.lib gdi32.lib ole32.lib oleaut32.lib shell32.lib advapi32.lib runtimeobject.lib shcore.lib ^
  pdfium.dll.lib %LLAMA_LIBS%

xcopy /d /y /q third_party\pdfium\bin\pdfium.dll build\ >nul
echo [OK] PDFium.dll synced next to the exe
if exist third_party\llama\bin (
  rem The native VLM backend links ggml at load time and delay-loads llama/mtmd, so
  rem those loader DLLs must sit next to the exe. Backend plugins (ggml-cpu/vulkan/
  rem cuda) load from build\llama at runtime via a zero-copy NTFS Junction (falling
  rem back to timestamp-only /D xcopy if Junction creation is unavailable).
  for %%f in (ggml.dll ggml-base.dll libomp.dll llama.dll mtmd.dll) do (
    if exist "third_party\llama\bin\%%f" xcopy /d /y /q "third_party\llama\bin\%%f" build\ >nul
  )
  if not exist build\llama (
    mklink /J "build\llama" "%~dp0third_party\llama\bin" >nul 2>&1
    if errorlevel 1 (
      mkdir build\llama
      xcopy /d /y /q third_party\llama\bin\* build\llama\ >nul
    )
  ) else (
    fsutil reparsepoint query "build\llama" >nul 2>&1
    if errorlevel 1 xcopy /d /y /q third_party\llama\bin\* build\llama\ >nul
  )
  echo [OK] llama.cpp VLM runtime: loader DLLs synced in build\, full runtime in build\llama
)

rem --- Sync the ONNX Runtime + optional OpenVINO CPU/GPU runtime next to the exes ---
xcopy /d /y /q third_party\onnxruntime\bin\*.dll build\ >nul
if exist third_party\openvino\bin (
  xcopy /d /y /q third_party\openvino\bin\*.dll build\ >nul
  if exist third_party\openvino\bin\cache.json xcopy /d /y /q third_party\openvino\bin\cache.json build\ >nul
  echo [OK] OpenVINO CPU/GPU runtime DLLs synced next to the exe
)
echo [OK] ONNX Runtime / DirectML DLLs synced next to the exe
