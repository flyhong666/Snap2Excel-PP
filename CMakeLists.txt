cmake_minimum_required(VERSION 3.20)
project(Snap2Excel-PP C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Dependencies are vendored under third_party/:
#   third_party/onnxruntime     - ONNX Runtime DirectML 1.24.4 + DirectML 1.15.4
#   third_party/openvino        - Optional OpenVINO C CPU runtime (dynamically loaded for det/cell)
#   third_party/opencv5_install - OpenCV 5.0.0 static build (core/geometry/imgproc/imgcodecs)
#   third_party/clipper.{hpp,cpp} - Clipper 6.4.2 (pyclipper's copy, for DB unclip parity)
set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
set(OPENVINO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/openvino")
set(OPENCV_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/opencv5_install")
set(PDFIUM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/pdfium")
set(LLAMA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama")
set(HAS_NATIVE_LLAMA OFF)
if (EXISTS "${LLAMA_ROOT}/include/llama.h" AND EXISTS "${LLAMA_ROOT}/include/mtmd.h" AND
    EXISTS "${LLAMA_ROOT}/lib/llama.lib" AND EXISTS "${LLAMA_ROOT}/lib/mtmd.lib")
  set(HAS_NATIVE_LLAMA ON)
  message(STATUS "Enabling native in-process llama.cpp VLM backend from ${LLAMA_ROOT}")
endif()

# resources/app.rc embeds resources/app.manifest (UTF-8 active code page). Point the
# resource compiler at the resources dir so it can find the manifest, and link the exes
# with /MANIFEST:NO so that embedded manifest is the only one.
if (MSVC)
  set(CMAKE_RC_FLAGS "${CMAKE_RC_FLAGS} /I \"${CMAKE_CURRENT_SOURCE_DIR}/resources\"")
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# Recognition core shared by the CLI and the GUI.
add_library(table_rec_core STATIC
  src/recognizer.cpp
  src/mineru_table.cpp
  src/mineru_vlm.cpp
  src/cloud_ocr.cpp
  src/tencent_ocr.cpp
  src/pdf_render.cpp
  src/pdf_text.cpp
  src/doc_docx.cpp
  src/doc_converter.cpp
  third_party/minidocx/src/minidocx.cpp
  third_party/minidocx/3rdparty/pugixml-1.13/pugixml.cpp
  third_party/clipper.cpp)

target_include_directories(table_rec_core PUBLIC
  src
  third_party
  third_party/minidocx/src
  third_party/minidocx/3rdparty/pugixml-1.13
  ${ORT_ROOT}/include
  ${OPENCV_ROOT}/include
  ${PDFIUM_ROOT}/include)

target_link_directories(table_rec_core PUBLIC
  ${ORT_ROOT}/lib
  ${OPENCV_ROOT}/x64/vc17/staticlib
  ${PDFIUM_ROOT}/lib)

target_compile_definitions(table_rec_core PUBLIC NOMINMAX)
target_compile_options(table_rec_core PUBLIC $<$<CXX_COMPILER_ID:MSVC>:/O2>)
set_source_files_properties(src/main.cpp src/recognizer.cpp src/mineru_table.cpp src/mineru_vlm.cpp src/cloud_ocr.cpp src/tencent_ocr.cpp src/pdf_render.cpp src/pdf_text.cpp src/doc_docx.cpp src/doc_converter.cpp
  PROPERTIES COMPILE_OPTIONS "/utf-8;/W4;/WX")
set_source_files_properties(third_party/clipper.cpp third_party/minidocx/src/minidocx.cpp third_party/minidocx/3rdparty/pugixml-1.13/pugixml.cpp PROPERTIES COMPILE_OPTIONS "/utf-8;/W0")

target_link_libraries(table_rec_core PUBLIC
  onnxruntime
  opencv_imgcodecs500 opencv_imgproc500 opencv_geometry500
  opencv_flann500 opencv_features500 opencv_core500
  winhttp windowscodecs ole32 bcrypt runtimeobject shcore
  libjpeg-turbo libpng zlib libclapack pdfium.dll.lib)

if (HAS_NATIVE_LLAMA)
  target_compile_definitions(table_rec_core PUBLIC SNAP2EXCEL_ENABLE_LLAMA=1)
  target_include_directories(table_rec_core PUBLIC "${LLAMA_ROOT}/include")
  target_link_directories(table_rec_core PUBLIC "${LLAMA_ROOT}/lib")
  target_link_libraries(table_rec_core PUBLIC llama mtmd ggml)
endif()

add_executable(table_rec
  src/main.cpp src/model_fetch.cpp src/mirror_fetch.cpp
  third_party/miniz/miniz.c third_party/microtar/microtar.c
  resources/app.rc)
set_target_properties(table_rec PROPERTIES OUTPUT_NAME "Snap2Excel-PP-cli")
target_compile_definitions(table_rec PRIVATE NOMINMAX)
target_link_libraries(table_rec PRIVATE table_rec_core crypt32)

add_executable(table_rec_gui WIN32
  src/gui.cpp src/model_fetch.cpp src/mirror_fetch.cpp src/offline_bundle.cpp
  third_party/miniz/miniz.c third_party/microtar/microtar.c
  resources/app.rc)
set_target_properties(table_rec_gui PROPERTIES OUTPUT_NAME "Snap2Excel-PP")
target_compile_definitions(table_rec_gui PRIVATE UNICODE _UNICODE NOMINMAX)
if (MSVC)
  set_source_files_properties(third_party/miniz/miniz.c third_party/microtar/microtar.c
    PROPERTIES COMPILE_OPTIONS "/W0")
endif()
set_source_files_properties(third_party/miniz/miniz.c
  PROPERTIES COMPILE_DEFINITIONS "MINIZ_NO_ZLIB_APIS")
set_source_files_properties(src/gui.cpp src/model_fetch.cpp src/mirror_fetch.cpp src/offline_bundle.cpp
  PROPERTIES COMPILE_OPTIONS "/utf-8;/W4;/WX")
target_link_libraries(table_rec_gui PRIVATE
  table_rec_core
  user32 gdi32 ole32 oleaut32 shell32 advapi32 comctl32 comdlg32 d2d1 dwrite windowscodecs crypt32)

if (MSVC)
  target_link_libraries(table_rec PRIVATE delayimp)
  target_link_libraries(table_rec_gui PRIVATE delayimp)
  set(_delay_flags "/MANIFEST:NO /WX /DELAYLOAD:onnxruntime.dll")
  if (HAS_NATIVE_LLAMA)
    set(_delay_flags "${_delay_flags} /DELAYLOAD:llama.dll /DELAYLOAD:mtmd.dll")
  endif()
  set_target_properties(table_rec table_rec_gui PROPERTIES LINK_FLAGS "${_delay_flags}")
endif()

set(_copy_extra_cmds "")
if (EXISTS "${OPENVINO_ROOT}/bin")
  list(APPEND _copy_extra_cmds
    COMMAND ${CMAKE_COMMAND} -E copy_directory
      "${OPENVINO_ROOT}/bin" "${CMAKE_BINARY_DIR}")
endif()

add_custom_target(copy_runtime_dlls ALL
  COMMAND ${CMAKE_COMMAND} -E copy_directory
    "${ORT_ROOT}/bin" "${CMAKE_BINARY_DIR}"
  ${_copy_extra_cmds}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${PDFIUM_ROOT}/bin/pdfium.dll" "${CMAKE_BINARY_DIR}/pdfium.dll"
  DEPENDS table_rec table_rec_gui
  COMMENT "Copying ONNX Runtime / OpenVINO / PDFium runtime DLLs")

if (EXISTS "${LLAMA_ROOT}/bin")
  add_custom_command(TARGET copy_runtime_dlls POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${LLAMA_ROOT}/bin" "${CMAKE_BINARY_DIR}/llama"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${LLAMA_ROOT}/bin/ggml.dll"      "${CMAKE_BINARY_DIR}/ggml.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${LLAMA_ROOT}/bin/ggml-base.dll" "${CMAKE_BINARY_DIR}/ggml-base.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${LLAMA_ROOT}/bin/libomp.dll"    "${CMAKE_BINARY_DIR}/libomp.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${LLAMA_ROOT}/bin/llama.dll"     "${CMAKE_BINARY_DIR}/llama.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${LLAMA_ROOT}/bin/mtmd.dll"      "${CMAKE_BINARY_DIR}/mtmd.dll"
    COMMENT "Copying llama.cpp VLM runtime binaries")
endif()
