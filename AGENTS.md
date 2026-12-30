# AGENTS.md — Snap2Excel-PP 工程与开发规范

Snap2Excel-PP 是基于 **C++17 / Win32 / Direct2D / ONNX Runtime (CPU + DirectML + CUDA 12) / OpenVINO / llama.cpp / PDFium** 的 Windows x64 零依赖离线表格识别与整页 Word（`.docx`）文档还原工具。

任何在此仓库工作的 Agent 在修改代码、运行构建或执行验证前，必须遵守以下架构契约与工程规范。

---

## 1. 核心架构红线（Hard Invariants — 动代码前必读）

1. **MinerU 模块严禁修改**
   - `src/mineru_table.h` 与 `src/mineru_table.cpp` 是 MinerU v4.4.1 PP-OCR 表格流水线的对照移植实现（受 `LICENSES/MinerU-Open-Source-License.txt` 约束）。
   - 任何识别算法优化、启发式调整或缺陷修复**只能落在内置引擎与公共管线**（`self` / `auto`：`src/wired_grid.h`、`src/self_wired.h`、`src/table_scorer.h`、`src/pipeline.h`、`src/preprocess.h`、`src/dl_models.*`、`src/recognizer.cpp` 的 `self`/`auto` 分支，以及 PDF / `.xlsx` / `.docx` / GUI / CLI 层），**严禁修改 `mineru_table.*` 的算法行为**。

2. **`.xlsx` 与 `.docx` 双管线解耦契约**
   - 中立 OOXML / ZIP / XML-1.0 原语（`CellSpan`、`CellAlign`、`ooxml::sanitizeXmlText`、`ooxml::xmlEscape`、`ooxml::colName`、`ooxml::buildZipBytes`、`ooxml::writeZipFile`）统一放在 `src/ooxml_common.h`。
   - `third_party/minidocx/src/minidocx.cpp` 与 `src/doc_docx.h` **严禁包含 `src/xlsx.h`**（仅允许 `src/doc_docx.cpp` 内部为生成原生可编辑 Word 图表内嵌工作簿而局部包含 `xlsx.h`）。

3. **编译警告、编码与第三方头文件铁律**
   - **自研代码**必须以 MSVC x64 C++17 `/MT /O2 /W4 /WX /EHsc /utf-8` 编译通过（任何警告直接视为编译失败）。
   - **第三方源码**（`third_party/clipper.cpp`、`minidocx.cpp`、`pugixml.cpp`、`miniz.c`、`microtar.c`）固定以 `/W0` 编译（包含 `src/ooxml_common.h` / `win_path.h` 的 C++ 源码必须带 `/utf-8`，`miniz` 必须定义 `MINIZ_NO_ZLIB_APIS` 防止与 OpenCV 静态库内置 `zlib.lib` 符号冲突）。
   - 定制静态库 **OpenCV 5.0**（`third_party/opencv5_install`）将 `cv::boundingRect`、`cv::minAreaRect`、`cv::convexHull` 拆分到了 `<opencv2/geometry.hpp>`，新增几何调用时注意显式引入。
   - **宽字符路径 I/O**：Windows 中文/长路径读写必须统一走 `src/win_path.h`（支持 `\\?\` 长路径前缀；图片读取走字节流 + `cv::imdecode` / WIC 回退，ONNX Runtime 传 `std::wstring`），禁止直接对外部路径调用窄字符 `fopen` / `std::ifstream` / `cv::imread`。

4. **硬件加速与运行时防崩保护（严禁削弱）**
   - **延迟加载预检**：主程序与 CLI 必须保持 `/DELAYLOAD:onnxruntime.dll`（启用本地 VLM 时含 `/DELAYLOAD:llama.dll /DELAYLOAD:mtmd.dll`），由 `src/runtime_check.h` 在首次本地推理前于 SEH 保护下做 DLL 预检，避免缺运行库或无 AVX 老机器在进程加载期直接弹 `0xC0000142`。
   - **OpenVINO CPU 除零防护**：`openvino_intel_cpu_plugin.dll` 在部分异构/虚拟化 CPU 拓扑下会触发 `0xC0000094`（整数除零），`src/engine.h` 中的 CPUID 拓扑预检与 SEH 异常回退至 ONNX Runtime CPU EP 的保护逻辑严禁移除。
   - **DirectML / 异构调度**：`src/engine.h` 负责 DXGI 显卡探测、DirectML 纯 CNN GPU 路由（如 AMD APU / Intel iGPU / NVIDIA）与多核 CPU 协同及失败自动回退，新增模型接入须复用统一 `Engine` 会话封装。

5. **本地磁盘 NTFS Junction（目录联接）保护**
   - 开发机上 `build/`、`models/`、`out/` 可能是指向大容量数据盘（如 `T:\work\Snap2Excel-PP\*`）的 **NTFS Junction**。
   - 清理产物时**只允许删除目录内部子项（或执行 `verify.bat --clean-out`），严禁对 `build`、`models`、`out` 根目录直接执行 `rmdir /s /q` 摧毁 Junction**。

6. **Golden 基线不可篡改原则**
   - `verify/golden/` 下的 `.xlsx` 为已验收参考基线，测试实际输出只能写往 `out/verify/`。
   - **严禁为了让测试变绿而覆盖参考 `.xlsx` 或擅自向 `verify/golden_manifest.json` 添加 `known_diffs` / `known_merge_diffs` 豁免**。确属算法预期演进需更新基线时，必须向用户列出逐格/合并区差异明细与原因，获明确批准后方可更新。

---

## 2. 仓库目录拓扑与职责边界

```text
Snap2Excel-PP/
├── src/                          # C++17 核心源码（按职责分为 6 个子域）
│   ├── [推理与硬件层]   engine.h, models.h, dl_models.h/.cpp, yaml_lite.h, runtime_check.h, profile.h
│   ├── [表格识别管线]   recognizer.h/.cpp, pipeline.h, wired_grid.h, self_wired.h, table_scorer.h, orientation.h
│   ├── [MinerU & VLM]   mineru_table.h/.cpp [冻结禁改], mineru_vlm.h/.cpp
│   ├── [PDF 与文档层]   pdf_render.h/.cpp, pdf_text.h/.cpp, pdf_merge.h, doc_converter.h/.cpp
│   ├── [OOXML 与导出]   ooxml_common.h, xlsx.h, doc_docx.h/.cpp, export_formats.h
│   ├── [图像编辑预处理] preprocess.h, image_decode.h, image_editor.h, table_editor.h
│   └── [网络/更新/入口] main.cpp (CLI), gui.cpp (Win32+D2D GUI), offline_bundle.h/.cpp,
│                        model_fetch.h/.cpp, mirror_fetch.h/.cpp, github_direct.h/.cpp,
│                        binary_delta.h, cloud_ocr.h/.cpp, tencent_ocr.h/.cpp, http_client.h,
│                        win_path.h, logger.h, crash_dump.h
├── resources/                    # 单一版本源 app_version.h、models.json、config.json、pipeline.json、图标与 RC
├── tests/                        # 零外部 DLL 依赖的秒级 C++17 单元测试（unit_tests.cpp）与 tests/manual/ 手工联调桩
├── verify/                       # 三层隔离真实世界验证语料库（详见 verify/README.md）
│   ├── golden_manifest.json      # 声明式 Golden 回归配置（core/dl 双 Profile 参数绑定、17 组真实样本溯源与单字容差登记）
│   ├── realworld_manifest.json   # 超长滚动表（1:12 网页长图 / 万像素水印长表）与已知局限样本防退化清单
│   ├── golden/                   # [Tier 1/2] 逐格 + 合并区域严格回归门禁（public/ 11 组已提交，private/ 6 组本地忽略）
│   ├── benchmarks/               # [Tier 3] realworld_long、复杂表格80、扩展12类、watermark_test 及 private/ 大规模评测集
│   └── triage/                   # [gitignored] 开放边界问题复现样本与真实真值对照区（如 52pojie 837# 旋转扫描 A3 稀疏表）
├── tools/                        # 开发者验证门禁与模型工具链
│   ├── verify.py                 # 统一分级验证总控入口（根目录 verify.bat 直接转发至此）
│   ├── check_consistency.py      # 版本号、models/config/pipeline 清单、Golden/RealWorld 语料与根目录整洁度校验
│   ├── run_unit_tests.bat        # 增量编译并运行 tests/unit_tests.cpp（/W4 /WX）
│   ├── compare_xlsx.py           # 多工作表 + 单元格文本 + 合并单元格区域（rowspan/colspan）比对器
│   ├── verify_golden.py          # Golden 回归执行器（支持 --profile core 严格确定性门禁与 --profile dl 全模型门禁）
│   ├── verify_realworld.py       # 超长滚动表与已知局限样本防退化验证器（行数/列数/合并数/锚点/Loose/S-TEDS 下限门禁）
│   ├── verify_docx.py            # --doc 整页转 Word (.docx) ZIP/XML-1.0/OOXML 图表与表格端到端门禁
│   ├── verify_watermark.py       # 水印抑制阳性召回与无水印阴性对照（防误伤）评测器
│   ├── verify_accuracy.py        # 通用基准集评测（Strict / Loose / Grid / S-TEDS / TEDS）
│   ├── verify_multiscale.py      # 多尺度缩放悬崖稳定性压力测试
│   ├── verify_release_bundle.py  # 发布目录 PE64 架构、/DELAYLOAD 导入表与传递 DLL 依赖闭包审计
│   ├── fetch_models.py / fetch_llama.py / fetch_pdfium.py / export_onnx.py / make_icon.py
│   └── bench_gen/                # 独立合成与外部评测集生成脚本（edge_suite / holdout / borderless / docx_samples）
├── scripts/                      # CI 依赖拉取、发布打包与站点构建脚本
│   ├── build_opencv5.bat         # OpenCV 5.0 裁剪静态库编译脚本
│   ├── fetch_build_deps.py       # 拉取 ONNX Runtime DirectML + OpenVINO + OpenCL ICD
│   ├── fetch_cuda_ocr.py         # 拉取 CUDA 12 ORT EP + cuDNN 9 运行时
│   ├── package_release.py        # 多变体发布包（win64 / cuda-vlm / cuda-ocr / cuda-full）与 update.json 打包
│   ├── build_diff.py             # S2ED v1 二进制差分更新包构建
│   └── build-pages.sh            # GitHub Pages / Cloudflare Pages 静态资源与版本元数据同步
├── docs/ & functions/            # 官网静态页（docs/）与 Cloudflare Pages Releases 下载中转（functions/releases/）
├── guides/                       # 用户使用指南、云端 OCR 配置、排障手册与内部构建技术文档
├── assets/                       # README 与官网共用的实机界面与架构演示图
├── third_party/                  # 第三方头文件与预编译依赖（clipper / minidocx / miniz / microtar / pdfium / ...）
└── build.bat / build_gui.bat / build_cmake.bat / verify.bat / CMakeLists.txt
```

---

## 3. 核心业务管线速查

1. **`.xlsx` 表格提取管线**：
   - 电子版 PDF：`extractPdfTextTables` + `inspectPdfPagesLayout`（`src/pdf_text.*`）+ `src/pdf_merge.h` 跨页续表合并 → 直接写出（毫秒级，零 OCR 开销）。
   - 图片 / 扫描件 PDF：`preprocessTableImage`（`src/preprocess.h`）+ 可选扩展 DL 模型（`src/dl_models.*`：方向 `doc_ori`、弯曲矫正 `UVDoc`、版面裁切 `PP-DocLayoutV4`、超分 `RealESRGAN`、水印检测与擦除 `WatermarkDet_YOLO11` + `LaMa`、框线分割 `WiredLineUNet`）→ `Recognizer::run` / `Recognizer::runMat`（`src/recognizer.cpp`）→ `writeXlsxMultiSheet`（`src/xlsx.h`）。
2. **`.docx` 整页文档还原管线（CLI `--doc` / GUI「整页转 Word」）**：
   - 电子版 PDF：`extractPdfSinglePageTablesLocked`（1:1 `PdfTextTable` + `PdfNormRect`）+ 原生富文本样式/矢量图表解析 → `convertDocumentToDocx`（`src/doc_converter.cpp`）→ `writeRichDocx`（`src/doc_docx.*`，支持标题层级、2 字符首行/悬挂缩进、分节横竖混排、OMML 公式 `<m:oMathPara>` 及内嵌 `.xlsx` 的原生可编辑柱/条/折/饼图）。
   - 扫描件 / 长截图：版面检测分流正文、表格（走 `auto` / 指定表格引擎）、公式（`PP-FormulaNet_plus-M` → LaTeX → OMML）与插图后汇总写入 `writeRichDocx`。
3. **水印与印章清理双入口**：
   - 预览区交互式清理编辑器：`src/image_editor.h`（`autoDetectInterference`、`applyImageCleanupFast`）。
   - 自动识别前处理：`src/preprocess.h`（`detectPreprocessMode`、`suppressTableInterference`、`preprocessPdfPageImage`）与 `src/dl_models.cpp`（YOLO11 + LaMa）。

---

## 4. 构建工作流

### MSVC 环境定位
所有构建脚本均已内置无硬编码路径的 MSVC 自动探测；若在外部 PowerShell 手动调用 `cl.exe` 且机器未安装 `vswhere.exe`，由 `MSBuild.exe` 路径反推 `vcvars64.bat`：
```powershell
$vsRoot = (Get-Command MSBuild.exe).Source -replace '\\MSBuild\\Current\\Bin\\MSBuild\.exe$',''
cmd /c "`"$vsRoot\VC\Auxiliary\Build\vcvars64.bat`" && build.bat"
```

### 两种构建方式
1. **直接 MSVC 快速构建（输出至 `build\`）**：
   - `build.bat`：编译 `build\Snap2Excel-PP-cli.exe` 并同步运行时 DLL。
   - `build_gui.bat`：编译 `build\Snap2Excel-PP.exe` 并同步运行时与 MSVC 分发 DLL。
2. **CMake + Ninja 增量构建（输出至 `build_cmake\`）**：
   - `build_cmake.bat`：默认增量构建 `unit_tests`、`Snap2Excel-PP-cli`、`Snap2Excel-PP`，并由 `stage_runtime_dlls` 自动配齐 DLL（`llama\` 采用零拷贝 Junction 指向 `third_party\llama\bin`，同时预设 `VSLANG=1033` 确保 Ninja `/showIncludes` 头文件增量追踪精确生效）。
   - 指定单目标：`build_cmake.bat unit_tests` 或 `build_cmake.bat Snap2Excel-PP-cli`。
   - 强制全量重编：`build_cmake.bat --clean`。
   - 运行 CTest：`ctest --test-dir build_cmake --output-on-failure`。

---

## 5. 分级验证门禁矩阵（`verify.bat` / `python tools/verify.py`）

根据改动影响面选择对应验证层级；**凡触及识别、PDF 或导出管线的代码改动，严禁仅凭“编译通过”宣告完成**。

| 改动范围 | 必跑命令 | 典型耗时 | 验证内容 |
| --- | --- | --- | --- |
| 文档、资源清单、`ooxml_common`、`xlsx`、`doc_docx`、`binary_delta`、`yaml_lite`、`github_direct` | `verify.bat --tier fast` | ~3–5s | 版本与 27 模型 SHA-256 清单交叉校验、根目录无残留 `.obj` 检查、`tests/unit_tests.cpp`（`/W4 /WX`）全量断言 |
| 电子版 PDF 文本层提取、跨页合并、`doc_converter` / `--doc` Word 还原 | `verify.bat --tier pdf` | ~10–15s | 加密/普通电子网银 PDF 逐格 + 合并区域比对 + 6 组多版式 `.docx`（含双栏、旋转页、三线表、原生可编辑图表）ZIP/XML-1.0/OOXML 结构门禁 |
| `self` 识别主链路、`wired_grid`、`self_wired`、`table_scorer`、`preprocess`、`models.h`、`pipeline.h` | `verify.bat`（默认 `--tier golden`） | 完整 ~75s / 增量 `--incremental` ~15s | `fast` + `pdf` + **17 组真实反馈 Golden 回归**（11 公开 + 6 私有，覆盖吾爱破解与 GitHub Issues 典型退化场景，逐单元格 + 合并区域 0 意外偏差） |
| 大尺寸分块检测（2D Tiling）、超长滚动截图、扫描 A3 / 稀疏网格后处理 | `verify.bat --tier realworld` | ~3–5min | `fast` + `golden` + `verify_realworld.py`（52pojie 386# `844x10130` 国土分类 5 表拼接长图 HTML 真值 + Issue #4 万像素水印长表 + 837# A3 稀疏表不退化下限） |
| `auto` 双门控路由、`dl_models.*`（8 个扩展 DL 模型）、`SLANeXt`、VLM 兜底策略 | `verify.bat --tier dl` | ~2–3min | 启用出厂默认 `--algorithm auto` 与全量已装扩展 DL 模型，校验 Golden 语料整体与单样本 TEDS / S-TEDS / Loose Recall 达标且零崩溃 |
| 专项泛化、去水印或缩放悬崖优化 | `verify.bat --tier bench --suite <name>` | 按数据集 | `<name>` 可选 `complex80`、`ext12`、`realworld_long`、`watermark`、`multiscale`、`shangmi`、`edge`、`holdout_pub`、`holdout_synth`；JSON 报告写入 `out/verify/reports/` |
| 构建脚本、延迟加载链接选项、DLL 分发或发版前终验 | `verify.bat --tier release` | ~15–90s | `fast` + `golden` + `verify_release_bundle.py`（检查 27 项必需二进制 AMD64 头、`onnxruntime.dll` 延迟导入表及全部 PE 传递依赖闭包） |

### 验证执行注意事项
- **确定性隔离原理**：CLI 在 `models/` 目录存在扩展模型时会自动挂载 `SLANeXt`、`PP-DocLayoutV4`、`UVDoc`、`WatermarkDet_YOLO11`、`LaMa` 等模型。`verify_golden.py --profile core` 显式固定 `--no-dl --no-slanext --no-layout --no-doc-ori`，保证无论本机安装了 6 个还是 28 个模型，逐格回归结果均 100% 稳定一致；扩展深度学习模型路径由 `--tier dl` 专门覆盖。
- **禁止重度推理并发抢占**：在本机执行 `verify_golden.py`、`verify_accuracy.py` 或 `verify_watermark.py` 时，**严禁同时并行启动多个重度 CLI 推理进程**，以免争抢 OpenVINO / DirectML 线程与核显显存导致耗时翻倍或超时。
- **临时产物清理**：统一运行 `verify.bat --clean-out` 清理 `out/verify` 及临时输出（自动保护 `out/` NTFS Junction 及 `deps` / `edge_suite` / `hf_cache` 缓存）。

---

## 6. 发布与文档同步清单（Release Checklist）

切新版本发布时，必须保持以下资产同步：
1. **版本号单一事实源**：更新 `resources/app_version.h` 中的 `APP_VERSION_MAJOR/MINOR/PATCH` 与 `APP_VERSION_STRING` / `APP_VERSION_W`（`app.rc`、标题栏与自更新器自动继承）。
2. **变更说明与用户文档同步**：同步更新 `RELEASE_NOTES.md`、`README.md`、`guides/*.md` 及官网 `docs/index.html`（若新增了可见 UI 功能或交互变更，须同步刷新 `assets/` 实机截图与功能文案）。
3. **打包与终验**：编译最新 `build\Snap2Excel-PP.exe` 与 `build\Snap2Excel-PP-cli.exe`，执行 `verify.bat --tier release` 全绿通过后，再调用 `scripts/package_release.py` 或推送 `v*` 标签触发 `.github/workflows/release.yml`（自动完成主包、CUDA 扩展包、S2ED 差分包构建及 GitHub Pages / Cloudflare Pages 双站刷新）。
