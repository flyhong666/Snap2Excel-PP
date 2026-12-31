cmake_minimum_required(VERSION 3.20)
project(Snap2Excel-PP LANGUAGES C CXX)

if(NOT MSVC)
  message(FATAL_ERROR "Snap2Excel-PP requires MSVC (x64) on Windows.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")

enable_testing()

# Vendored third-party C/C++ objects (compiled at /W0)
add_library(snap2excel_vendor STATIC
  third_party/clipper.cpp
  third_party/minidocx/src/minidocx.cpp
  third_party/minidocx/3rdparty/pugixml-1.13/pugixml.cpp
  third_party/miniz/miniz.c
  third_party/microtar/microtar.c
)
target_include_directories(snap2excel_vendor PUBLIC
  "${CMAKE_SOURCE_DIR}/src"
  "${CMAKE_SOURCE_DIR}/third_party"
  "${CMAKE_SOURCE_DIR}/third_party/minidocx/src"
  "${CMAKE_SOURCE_DIR}/third_party/minidocx/3rdparty/pugixml-1.13"
  "${CMAKE_SOURCE_DIR}/third_party/miniz"
  "${CMAKE_SOURCE_DIR}/third_party/microtar"
)
target_compile_definitions(snap2excel_vendor PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX MINIZ_NO_ZLIB_APIS)
target_compile_options(snap2excel_vendor PRIVATE /W0 /O2 /EHsc $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)

# Fast zero-external-DLL unit test target
add_executable(unit_tests
  tests/unit_tests.cpp
  src/doc_docx.cpp
  src/github_direct.cpp
)
target_link_libraries(unit_tests PRIVATE snap2excel_vendor winhttp.lib ws2_32.lib secur32.lib crypt32.lib)
target_compile_definitions(unit_tests PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX MINIZ_NO_ZLIB_APIS)
target_compile_options(unit_tests PRIVATE /W4 /WX /O2 /EHsc /utf-8)
add_test(NAME unit_tests COMMAND unit_tests)

# Core CLI & GUI targets (enabled when vendored ONNX/OpenCV/PDFium SDKs are present)
if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/onnxruntime/lib/onnxruntime.lib"
   AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/opencv5_install/x64/vc17/staticlib/opencv_core500.lib"
   AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/pdfium/lib/pdfium.dll.lib")

  set(HAS_LLAMA OFF)
  if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama/include/llama.h"
     AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama/include/mtmd.h"
     AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama/lib/llama.lib"
     AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama/lib/mtmd.lib")
    set(HAS_LLAMA ON)
  endif()

  set(COMMON_CORE_SRCS
    src/model_fetch.cpp
    src/mirror_fetch.cpp
    src/github_direct.cpp
    src/dl_models.cpp
    src/recognizer.cpp
    src/mineru_table.cpp
    src/mineru_vlm.cpp
    src/cloud_ocr.cpp
    src/tencent_ocr.cpp
    src/pdf_render.cpp
    src/pdf_text.cpp
    src/doc_docx.cpp
    src/doc_converter.cpp
  )

  add_library(snap2excel_core OBJECT ${COMMON_CORE_SRCS})
  target_link_libraries(snap2excel_core PUBLIC snap2excel_vendor)
  target_include_directories(snap2excel_core PUBLIC
    "${CMAKE_SOURCE_DIR}/third_party/onnxruntime/include"
    "${CMAKE_SOURCE_DIR}/third_party/opencv5_install/include"
    "${CMAKE_SOURCE_DIR}/third_party/pdfium/include"
  )
  target_compile_definitions(snap2excel_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
  target_compile_options(snap2excel_core PRIVATE /W4 /WX /O2 /EHsc /utf-8)
  if(HAS_LLAMA)
    target_compile_definitions(snap2excel_core PUBLIC SNAP2EXCEL_ENABLE_LLAMA=1)
    target_include_directories(snap2excel_core PUBLIC "${CMAKE_SOURCE_DIR}/third_party/llama/include")
  endif()

  set(COMMON_LIB_DIRS
    "${CMAKE_SOURCE_DIR}/third_party/onnxruntime/lib"
    "${CMAKE_SOURCE_DIR}/third_party/opencv5_install/x64/vc17/staticlib"
    "${CMAKE_SOURCE_DIR}/third_party/pdfium/lib"
  )
  set(COMMON_LIBS
    onnxruntime.lib
    opencv_imgcodecs500.lib opencv_imgproc500.lib opencv_geometry500.lib
    opencv_flann500.lib opencv_features500.lib opencv_core500.lib
    libjpeg-turbo.lib libpng.lib zlib.lib libclapack.lib
    winhttp.lib ws2_32.lib secur32.lib windowscodecs.lib bcrypt.lib crypt32.lib
    user32.lib gdi32.lib ole32.lib oleaut32.lib shell32.lib advapi32.lib
    runtimeobject.lib shcore.lib pdfium.dll.lib delayimp.lib
  )
  set(COMMON_LINK_OPTS /MANIFEST:NO /WX /DELAYLOAD:onnxruntime.dll)
  if(HAS_LLAMA)
    list(APPEND COMMON_LIB_DIRS "${CMAKE_SOURCE_DIR}/third_party/llama/lib")
    list(APPEND COMMON_LIBS llama.lib mtmd.lib ggml.lib)
    list(APPEND COMMON_LINK_OPTS /DELAYLOAD:llama.dll /DELAYLOAD:mtmd.dll)
  endif()

  # Track embedded JSON manifests as explicit dependencies of app.rc so Ninja/CMake
  # always recompiles app.rc.res whenever config.json or models.json changes.
  set_source_files_properties(resources/app.rc PROPERTIES
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/resources/config.json;${CMAKE_CURRENT_SOURCE_DIR}/resources/models.json"
  )

  # Stage runtime DLLs into CMAKE_BINARY_DIR via a timestamped stamp file so incremental
  # Ninja builds skip 150+ MB byte-by-byte copy_if_different reads when third_party DLLs are unchanged.
  file(GLOB _ORT_DLLS "${CMAKE_SOURCE_DIR}/third_party/onnxruntime/bin/*.dll")
  file(GLOB _OV_FILES "${CMAKE_SOURCE_DIR}/third_party/openvino/bin/*.dll" "${CMAKE_SOURCE_DIR}/third_party/openvino/bin/cache.json")
  set(_STAGE_DEPS "${CMAKE_SOURCE_DIR}/third_party/pdfium/bin/pdfium.dll")
  set(_STAGE_CMDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${CMAKE_SOURCE_DIR}/third_party/pdfium/bin/pdfium.dll" "${CMAKE_BINARY_DIR}/"
  )
  if(_ORT_DLLS)
    list(APPEND _STAGE_DEPS ${_ORT_DLLS})
    list(APPEND _STAGE_CMDS COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_ORT_DLLS} "${CMAKE_BINARY_DIR}/")
  endif()
  if(_OV_FILES)
    list(APPEND _STAGE_DEPS ${_OV_FILES})
    list(APPEND _STAGE_CMDS COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_OV_FILES} "${CMAKE_BINARY_DIR}/")
  endif()
  if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama/bin")
    foreach(_LL_DLL IN ITEMS ggml.dll ggml-base.dll libomp.dll llama.dll mtmd.dll)
      if(EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama/bin/${_LL_DLL}")
        list(APPEND _STAGE_DEPS "${CMAKE_SOURCE_DIR}/third_party/llama/bin/${_LL_DLL}")
        list(APPEND _STAGE_CMDS COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${CMAKE_SOURCE_DIR}/third_party/llama/bin/${_LL_DLL}" "${CMAKE_BINARY_DIR}/")
      endif()
    endforeach()
    list(APPEND _STAGE_CMDS
      COMMAND cmd /c "if not exist \"${CMAKE_BINARY_DIR}\\llama\" mklink /J \"${CMAKE_BINARY_DIR}\\llama\" \"${CMAKE_SOURCE_DIR}\\third_party\\llama\\bin\" >nul"
    )
  endif()
  foreach(_MSVC_DLL IN ITEMS MSVCP140.dll MSVCP140_1.dll VCRUNTIME140.dll VCRUNTIME140_1.dll)
    if(EXISTS "$ENV{SystemRoot}/System32/${_MSVC_DLL}")
      list(APPEND _STAGE_CMDS COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$ENV{SystemRoot}/System32/${_MSVC_DLL}" "${CMAKE_BINARY_DIR}/")
    endif()
  endforeach()
  set(_STAGE_STAMP "${CMAKE_BINARY_DIR}/.runtime_dlls.stamp")
  add_custom_command(
    OUTPUT "${_STAGE_STAMP}"
    DEPENDS ${_STAGE_DEPS}
    ${_STAGE_CMDS}
    COMMAND ${CMAKE_COMMAND} -E touch "${_STAGE_STAMP}"
    COMMENT "Staging runtime DLLs to ${CMAKE_BINARY_DIR}"
  )
  add_custom_target(stage_runtime_dlls DEPENDS "${_STAGE_STAMP}")

  # CLI executable
  add_executable(Snap2Excel-PP-cli src/main.cpp resources/app.rc)
  add_dependencies(Snap2Excel-PP-cli stage_runtime_dlls)
  target_include_directories(Snap2Excel-PP-cli PRIVATE "${CMAKE_SOURCE_DIR}/resources")
  target_link_libraries(Snap2Excel-PP-cli PRIVATE snap2excel_core ${COMMON_LIBS})
  target_link_directories(Snap2Excel-PP-cli PRIVATE ${COMMON_LIB_DIRS})
  target_compile_options(Snap2Excel-PP-cli PRIVATE /W4 /WX /O2 /EHsc /utf-8)
  target_link_options(Snap2Excel-PP-cli PRIVATE ${COMMON_LINK_OPTS})

  # GUI executable
  add_executable(Snap2Excel-PP WIN32 src/gui.cpp src/offline_bundle.cpp resources/app.rc)
  add_dependencies(Snap2Excel-PP stage_runtime_dlls)
  target_include_directories(Snap2Excel-PP PRIVATE "${CMAKE_SOURCE_DIR}/resources")
  target_compile_definitions(Snap2Excel-PP PRIVATE UNICODE _UNICODE)
  target_link_libraries(Snap2Excel-PP PRIVATE
    snap2excel_core ${COMMON_LIBS} comctl32.lib comdlg32.lib d2d1.lib dwrite.lib
  )
  target_link_directories(Snap2Excel-PP PRIVATE ${COMMON_LIB_DIRS})
  target_compile_options(Snap2Excel-PP PRIVATE /W4 /WX /O2 /EHsc /utf-8)
  target_link_options(Snap2Excel-PP PRIVATE /SUBSYSTEM:WINDOWS ${COMMON_LINK_OPTS})
endif()
