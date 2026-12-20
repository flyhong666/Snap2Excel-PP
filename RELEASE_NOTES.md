## Snap2Excel-PP v1.3.4

本版本新增「自动选择（推荐）」识别模式作为默认入口，大幅增强内置引擎在复杂/倾斜/无框/非对称表格上的泛化能力与双门控 VLM 自动兜底机制，同步升级整页转 Word（`.docx`）的表格引擎、字级富文本样式与多页页眉页脚过滤。

### 发布包

| 资产 | 说明 |
| --- | --- |
| `Snap2Excel-PP-win64.zip` | 主包（推荐）：GUI（支持 `--image --run --export / --copy`）+ ONNX Runtime DirectML 1.24.4 + OpenVINO 2026.3.1 + PDFium + `llama.cpp`（CPU + Vulkan） |
| `Snap2Excel-PP-cuda-vlm.zip` | CUDA VLM 扩展包：解压覆盖到程序目录，为 MinerU2.5-Pro Standard / Advanced 提供 CUDA 12 后端（`ggml-cuda.dll`） |
| `Snap2Excel-PP-cuda-ocr.zip` | CUDA OCR 扩展包：提供 `onnxruntime_providers_cuda.dll` 与 CUDA 12.8 / cuDNN 9.11.1 运行时 |
| `Snap2Excel-PP-win64-cuda-full.7z` | 完整 CUDA 包：主包 + CUDA OCR + CUDA VLM，无 N 卡时自动回退 OpenVINO / DirectML / Vulkan / CPU |
| `Snap2Excel-PP-diff-1.3.3-to-1.3.4-*.zip` | 差分更新包，由软件内自动更新器按当前安装变体拉取，手动下载不需要下这些 |

发布包不包含独立的 `Snap2Excel-PP-cli.exe`，脚本调用直接用 `Snap2Excel-PP.exe`；需要独立 CLI 可通过 `build_cmake.bat` 或 `build.bat` 编译。

### 主要变更

#### 自动选择（推荐）与识别泛化升级
- 新增「自动选择（推荐）」（`--algorithm auto`）并设为默认识别模式：电子 PDF 优先直提，常规表格走内置引擎，疑难/低置信度表格自动触发 MinerU / 本地 VLM 兜底；同时保留独立的「内置引擎（PP-OCR）」与各 MinerU 档位供按需切换。
- 优化内置引擎（`self`）的列边界聚类、非对称 KV 表单合并单元格恢复与有线表网格重建，并新增双门控质量评分路由，减少无框/弱框/旋转表错列。
- 界面统一显示为「内置引擎」，识别完成后在状态栏直接标明本次实际命中的识别引擎。

#### 整页文档转 Word（`.docx`）升级
- `--doc` 模式内嵌表格识别接入调用方 `tableAlgorithm`（默认 `Auto`），不再硬编码单一引擎，复杂内嵌表格可自动走 VLM 兜底。
- 电子 PDF 转 Word 支持字级富文本样式还原（粗体、斜体、下划线、有效文字颜色）以及列表项 2 字符悬挂缩进。
- 新增多页电子 PDF 重复页眉/页脚自动识别过滤，以及电子 PDF 与扫描件统一的页边距独立页码过滤。

#### 构建与配置修复
- `CMakeLists.txt` 为 `resources/app.rc` 显式声明 `config.json` / `models.json` 依赖，避免增量构建漏更新内嵌配置；并在配置解析中兜底补齐 `auto` 算法项，修复 GUI 无法选中「自动选择」的问题。

### 从 v1.3.3 升级说明

- 软件内检查更新会优先拉取 `Snap2Excel-PP-diff-1.3.3-to-1.3.4-*.zip` 增量更新包。
