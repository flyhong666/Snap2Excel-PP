# 从源码构建与技术说明

## 1. 从源码构建

### 依赖目录（`third_party/`）

本地推理使用 ONNX Runtime DirectML + OpenVINO + 可选 CUDA 12 EP + 进程内 `llama.cpp`，运行时无 Python 依赖：

| 依赖 | 位置与说明 |
| --- | --- |
| ONNX Runtime DirectML 1.24.4 + DirectML 1.15.4 | `third_party/onnxruntime`（`include/`、`lib/onnxruntime.lib`、`bin/onnxruntime.dll`、`bin/onnxruntime_providers_shared.dll`、`bin/DirectML.dll`） |
| OpenVINO C CPU / GPU 运行时 | `third_party/openvino/bin`（`openvino_c.dll`、`openvino.dll`、`openvino_intel_cpu_plugin.dll`、`openvino_intel_gpu_plugin.dll`、`openvino_onnx_frontend.dll`、`cache.json`、`tbb12.dll`、`tbbbind_2_5.dll`、`tbbmalloc.dll`），运行时动态加载 |
| ONNX Runtime CUDA 12 EP（可选） | `onnxruntime_providers_cuda.dll` + CUDA 12 / cuDNN 9 运行时，与 VLM 共用 CUDA 12，发布时单独打成 `Snap2Excel-PP-cuda-ocr.zip` |
| OpenCV 5.0.0 静态库 | 跑 `build_opencv5.bat <OpenCV 5.0.0 源码目录>` 编译到 `third_party/opencv5_install`（仅编 `core`/`geometry`/`imgproc`/`imgcodecs`/`flann`/`features`） |
| PDFium (Windows x64, BSD) | 仓库已内置在 `third_party/pdfium`；更新或重下跑 `python tools\fetch_pdfium.py` |
| llama.cpp Windows x64 SDK（可选） | 跑 `python tools\fetch_llama.py --backend vulkan` 下载到 `third_party/llama`；检测到头文件和库文件时自动启用 `SNAP2EXCEL_ENABLE_LLAMA=1` |
| MinerU2.5-Pro-1.2B GGUF（可选） | `python tools\fetch_llama.py --skip-runtime --download-model`，或运行时自动下载到 `models\MinerU2.5-Pro-1.2B\` |
| Clipper 6.4.2 | 内置于 `third_party/`（取自 `pyclipper 1.3.0.post6`，保证 DB `unclip` 整数截断一致） |
| nlohmann/json 3.11.3 | 内置于 `third_party/nlohmann/json.hpp` |
| miniz 3.0.2 / microtar 0.1.0 | 内置于 `third_party/miniz/` 与 `third_party/microtar/`（MIT） |

### 编译

使用 CMake（Ninja + MSVC `cl`，`/utf-8 /W4 /WX`）或批处理脚本编译。CMake 构建完会自动把运行时 DLL 复制到输出目录：

```bat
rem CMake 一次编出 GUI 和 CLI -> build_cmake\
build_cmake.bat

rem 或直接用 MSVC 脚本 -> build\
build.bat        rem CLI -> build\Snap2Excel-PP-cli.exe
build_gui.bat    rem GUI -> build\Snap2Excel-PP.exe
```

脚本按相对路径查找依赖。若未自动定位到 MSVC，在 Developer Command Prompt 里运行，或把环境变量 `VCVARS64` 指到 `vcvars64.bat`。

两个 exe 均以 `/MANIFEST:NO /WX /DELAYLOAD:onnxruntime.dll` 链接（启用 VLM 时同时延迟加载 `llama.dll` 和 `mtmd.dll`）。首次本地识别前由 `src/runtime_check.h` 在 SEH 保护下做 DLL 预检，把 `0xc0000142` / `0xc000001d` 转成可读报错。

### 耗时分析与线程调度

- 设环境变量 `SNAP2EXCEL_PROFILE=1` 后，CLI 会把各阶段的 `load_*` / `run_*` 毫秒耗时打到 stderr：

```bat
set SNAP2EXCEL_PROFILE=1
build_cmake\Snap2Excel-PP-cli.exe table.png --models models --out result.xlsx
```

- `src/engine.h` 的 `detectHardwareProfile()` 通过 `GetLogicalProcessorInformationEx` 和 `GlobalMemoryStatusEx` 读取物理核、P-Core 和可用内存：
  - 可用内存 < 3 GB 时关闭文本/表格双路并发，识别 worker 限到 1–2，高分检测上限压到 1280 px；
  - 物理核 ≥ 4 时文本支路（det → rec）与表格支路（cls → struct → cell）只读共享 `bgr` 并行，可用内存 ≥ 8 GB 时 `recWorkers` 最多开到 16；
  - `Auto` 模式下无 CUDA 12 EP 时，`det` / `cell` 动态走 OpenVINO FP32，其余轻量模型走 ONNX Runtime CPU EP。

### 发布前校验

打包前运行：

```bat
python tools\verify_release_bundle.py --dir build_cmake
```

脚本检查主包必需的 22 个文件、`llama\ggml-cpu-*.dll` 与 `llama\ggml-vulkan.dll` 是否齐全、是否都是 AMD64 PE，并验证 `Snap2Excel-PP.exe` 的普通导入表不含 `onnxruntime.dll`、延迟导入表包含 `onnxruntime.dll`。

## 2. 默认模型组合（自研 / MinerU v4.4.1 共用）

| 模块 | 模型 / 参数 |
| --- | --- |
| 表格结构 | `SLANet_plus`（`model.onnx` + `inference.yml`） |
| 文本检测 | `PP-OCRv6_medium_det`（960 / max / thresh 0.3 / box_thresh 0.4 / unclip 1.5；长边 > 1600 px 时 1440） |
| 文本识别 | `PP-OCRv6_small_rec` |
| 表格分类 | `PP-LCNet_x1_0_table_cls` |
| 单元格检测 | `RT-DETR-L_wired/wireless_table_cell_det`（threshold 0.3，NMS IoU 0.3） |
| 精度 | 默认 CPU 混合路径保持 FP32 |

## 3. Golden Test

改动识别核心、前后处理或表格重建后运行逐单元格对比：

```bat
python tools\verify_golden.py
```

脚本对 `verify\public\` 和本地 `verify\private\` 下的样例运行 CLI（`--algorithm self`），输出写到 `out\verify_actual\`，再与同目录的参考 `.xlsx` 逐格比对。MinerU v4.4.1 和 VLM 单独验收。

```text
skip (not strict): verify/private/bank_statement_complex_terminal_scan_2p.pdf — 扫描件无文本层且红章压字…
== bank_statement_complex_online_6m_encrypted.pdf
52 rows x 7 cols, 0 mismatched cell(s)
== bank_statement_simple_online_1p.pdf
13 rows x 6 cols, 0 mismatched cell(s)
== Clipboard_20261206_145958.png
6 rows x 4 cols, 0 mismatched cell(s)
== Clipboard_20261206_150103.png
11 rows x 4 cols, 0 mismatched cell(s)
== Clipboard_20261206_155229.png
12 rows x 8 cols, 0 mismatched cell(s)
== Clipboard_20261206_204203.png
12 rows x 6 cols, 0 mismatched cell(s)
== 四个一体化_考评表.png
26 rows x 13 cols, 0 mismatched cell(s)
== 测试图.png
43 rows x 15 cols, 0 mismatched cell(s)
8/8 image(s) match, 0 failed
```

需要额外参数的样例登记在 `tools\verify_golden.py` 的 `IMAGE_ARGS`（加密 PDF 传 `--pdf-password`，水印考评表传 `--enhance-watermark`）。单张图可用 `run_golden.bat <图片> <参考.xlsx>` 快速对比。详细规则见 [AGENTS.md](../AGENTS.md)。

## 4. 目录结构

```text
Snap2Excel-PP/
├── src/
│   ├── engine.h             # ONNX Runtime（CPU / DirectML / CUDA 12）+ 动态 OpenVINO 与 HardwareProfile
│   ├── yaml_lite.h          # inference.yml 轻量解析
│   ├── image_decode.h       # 图片解码（OpenCV 优先，其余回退 WIC，含 EXIF 方向）
│   ├── image_editor.h       # 图像清理编辑器（智能消除 / 橡皮擦 / 裁剪 / 红蓝章恢复 / FFT 水印）
│   ├── preprocess.h         # 14 项 CV 预处理
│   ├── orientation.h        # 0°/90°/180°/270° 自动方向判断
│   ├── win_path.h           # 宽字符 Win32 文件 I/O
│   ├── runtime_check.h      # SEH 延迟加载 DLL 预检
│   ├── logger.h             # 滚动日志（logs\snap2excel-*.log）
│   ├── profile.h            # SNAP2EXCEL_PROFILE 阶段计时
│   ├── models.h             # DB 检测、CTC 识别、SLANet 结构模型前后处理
│   ├── pipeline.h           # 表格分类、RT-DETR 单元格检测、匹配与 HTML 生成
│   ├── wired_grid.h         # 有线表框线检测、行列聚簇与并查集合并重建
│   ├── self_wired.h         # 自研有线/无线表结构恢复
│   ├── pdf_render.h/.cpp    # PDFium 加载、解密与页面渲染
│   ├── pdf_text.h/.cpp      # 电子 PDF 文本层提取与表格聚类
│   ├── pdf_merge.h          # 跨页续表合并、表头去重与页脚过滤
│   ├── mineru_table.h/.cpp  # MinerU v4.4.1 PP-OCR 表格流水线 C++ 移植
│   ├── mineru_vlm.h/.cpp    # MinerU2.5-Pro VLM（进程内 llama.cpp / 远程服务）+ OTSL→HTML
│   ├── recognizer.h/.cpp    # 识别主入口（CLI 与 GUI 共用）
│   ├── cloud_ocr.h/.cpp     # 百度 AI Studio 异步 OCR
│   ├── http_client.h        # WinHTTP 封装
│   ├── tencent_ocr.h/.cpp   # 腾讯云表格识别 v1/v2/v3
│   ├── model_fetch.h/.cpp   # 模型下载、校验与断点续传
│   ├── mirror_fetch.h/.cpp  # GitHub 镜像测速与多源校验
│   ├── binary_delta.h       # S2ED 差分补丁应用
│   ├── xlsx.h               # 无依赖 XLSX 写出（inline string + stored ZIP）
│   ├── main.cpp             # CLI 入口
│   └── gui.cpp              # Win32 + Direct2D 界面
├── resources/               # models.json、pipeline.json、config.json、版本号、图标与 manifest
├── tools/                   # 模型/依赖拉取脚本、verify_golden.py、verify_release_bundle.py 等
├── guides/                  # 用户与开发文档
├── docs/                    # 官网静态页与 DEPLOY.md
├── functions/               # Cloudflare Pages Functions（/releases/* 中转）
├── scripts/                 # build-pages.sh、package_release.py、build_diff.py
├── assets/                  # 截图与架构图
├── third_party/             # 第三方依赖
├── verify/                  # public/ 公开语料与 private/ 本地语料
└── CMakeLists.txt / *.bat / wrangler.toml / AGENTS.md
```

## 5. 实现备注

### 合并单元格修正

`rowspan` / `colspan` 取自结构模型的 `pred_html`；列宽 / 行高则遍历结构 token 流，按 `<td` 与 `bbox` 的对应关系统计边界坐标（避免空单元格在 `pred_html` 匹配中被丢弃导致错位）。结构模型与单元格检测不一致时的处理：

| 情况 | 处理 |
| --- | --- |
| 结构模型漏判 `rowspan`，某行少一列导致后续左移 | 行列数仍取自 token，把单元格检测框的边吸附到对应网格线，按覆盖范围恢复 `rowspan` / `colspan`。 |
| RT-DETR 把上下两格误合成一个跨行框 | token 结构规整且每格 1×1 时，若检测框与两格以上大半重叠，改用结构 bbox 重建网格。 |
| RT-DETR 在表外多检出一行 | token 各行等宽时，按行中心 y 过滤到结构 bbox 纵向范围内，使检测行与 token 行对齐。 |

### 数值对齐与工程细节

1. **通道顺序**：`det` / `rec` / `struct` 预处理用 `BGR`，`table_cls` 和 `cell_det` 用 `RGB`。
2. **`cv::Mat - 0.5`**：OpenCV C++ 中 `Mat - 0.5` 只减首通道，需逐通道算 `(x / 255.0 - 0.5) / 0.5`。
3. **`pyclipper` 截断**：`pyclipper`（Cython `cInt`）直接截断浮点坐标，`unclip` 必须截断取整而不是四舍五入。
4. **匹配 IoU 分母**：`cells_det_results_reprocessing` 中 IoU 分母是 OCR 文本框面积，不是单元格面积。
5. **SLANet_plus 坐标缩放**：按 `_get_bbox_scales`，非 `SLANet` 用 `pad / ratio` 缩放并截断取整。
6. **首尾空行**：导出前按 `pipeline.json` 的 tag 规则剔除 `SLANet_plus` 多预测的空行。
7. **RT-DETR 输出类型**：第二路输出（box 数）为 `int64`，读取张量时按元素类型分派。
8. **中文路径**：文件读写走 `src/win_path.h` 宽字符 Win32 API，OpenCV 读字节流后 `imdecode`，ONNX Runtime 传 `std::wstring`，并内嵌 `<activeCodePage>UTF-8</activeCodePage>` manifest。
9. **图片解码回退**：OpenCV 5.0.0 静态库编了 JPEG / PNG；`src/image_decode.h` 在 `imdecode` 为空时回退 WIC（`GUID_WICPixelFormat24bppBGR`）并应用 `System.Photo.Orientation`。
10. **宽表与长表**：`SLANet_plus` 会把长边缩到 488 px，容易并合行或丢列。`src/wired_grid.h` 和 `src/self_wired.h` 在原图分辨率提取横竖线掩码，投影聚簇行列并用并查集还原合并格；满足结构与字符量阈值时才替换。
11. **高分检测与跨列线切分**：文本检测长边默认 960，原图长边 > 1600 px 时提至 1440（低内存上限 1280）；DB 把跨竖线的相邻两列连成一框时，若竖线覆盖高度 ≥ 80% 且两侧均有墨迹则切开分识。
12. **图像清理编辑器**：进入编辑时预计算纸张底色、CIE Lab 和文字/框线保护掩码，画笔拖拽只更新脏矩形；去红/蓝章走透光通道剥离，平铺水印用二维 FFT 自相关检测。
13. **MinerU 路径**：`src/mineru_table.cpp` 移植 MinerU v4.4.1 的 `TableMatch` / `TableRecover`，与自研启发式隔离；`src/mineru_vlm.cpp` 移植 OTSL→HTML 和布局检测，走进程内 `llama.cpp` + `mtmd` 或远程 OpenAI 兼容服务。
14. **PDF 文本层与跨页合并**：电子版 PDF 由 PDFium 提取字符与坐标后聚类成表；跨页合并按表头相似度去重、过滤页眉页脚并重锚定 `CellSpan`，结构不兼容的表拆成独立工作表。
