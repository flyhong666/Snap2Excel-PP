## Snap2Excel-PP v1.3.3

本版本新增多文件/文件夹批量识别队列、Markdown / 纯文本 / Word（`.docx`）多格式导出、识别后自定义水印文字过滤，全面精简主工作区与预览缩放交互，新增后台默认动作（TSV / WPS）、悬浮状态 HUD 与命令行 `--copy` 模式，并大幅增强大幅面 PDF 与窄列有线表的自研识别能力。

### 发布包

| 资产 | 说明 |
| --- | --- |
| `Snap2Excel-PP-win64.zip` | 主包（推荐）：GUI（支持 `--image --run --export / --copy`）+ ONNX Runtime DirectML 1.24.4 + OpenVINO 2026.3.1 + PDFium + `llama.cpp`（CPU + Vulkan） |
| `Snap2Excel-PP-cuda-vlm.zip` | CUDA VLM 扩展包：解压覆盖到程序目录，为 MinerU2.5-Pro Standard / Advanced 提供 CUDA 12 后端（`ggml-cuda.dll`） |
| `Snap2Excel-PP-cuda-ocr.zip` | CUDA OCR 扩展包：提供 `onnxruntime_providers_cuda.dll` 与 CUDA 12.8 / cuDNN 9.11.1 运行时 |
| `Snap2Excel-PP-win64-cuda-full.7z` | 完整 CUDA 包：主包 + CUDA OCR + CUDA VLM，无 N 卡时自动回退 OpenVINO / DirectML / Vulkan / CPU |
| `Snap2Excel-PP-diff-1.3.2-to-1.3.3-*.zip` | 差分更新包，由软件内自动更新器按当前安装变体拉取，手动下载不需要下这些 |

发布包不包含独立的 `Snap2Excel-PP-cli.exe`，脚本调用直接用 `Snap2Excel-PP.exe`；需要独立 CLI 可通过 `build_cmake.bat` 或 `build.bat` 编译。

### 主要变更

#### 批量识别队列与多格式导出
- GUI 新增多文件与文件夹批量识别队列，支持一次拖入或选择多个图片 / PDF 文件及整个文件夹，按队列顺序自动识别与管理结果。
- 新增 Markdown（`.md`）、纯文本（`.txt`）与简易 Word（`.docx`）导出，GUI 导出与命令行按输出文件后缀自动选择对应格式。

#### 界面布局与预览交互升级
- 重构主工作区布局：结果表格采用底部居中悬浮缩放控件，PDF 预览工具栏精简为单行，统一顶部信息条、侧栏卡片与底部操作按钮的对齐与视觉风格。
- 预览区新增极简悬浮缩放胶囊，并支持在设置中配置文档模式与画布模式的鼠标滚轮行为。

#### 后台识别、悬浮 HUD 与命令行 `--copy`
- 后台剪贴板识别（`Ctrl+Win+V` / 托盘触发）支持配置默认完成动作（弹出导出选项 / 自动复制 TSV / 直接写入 WPS），并新增轻量级无焦点悬浮状态 HUD 实时显示识别进度与结果。
- `Snap2Excel-PP.exe` 新增 `--copy`（或 `--copy-tsv`）命令行模式，识别完成后自动将表格 TSV 写入剪贴板并退出，便于快捷键工具或外部脚本集成。

#### 识别引擎、水印过滤与 Excel 导出改进
- 自研引擎支持高分辨率大幅面 PDF 渲染与自适应二维分块（2D Tiled）DBNet 文本检测，通过 `self_wired` 恢复大幅面有线 PDF 网格并保留 OCR PDF 的合并单元格结构。
- 改进窄间距粘连相邻列的自动切分能力，减少紧凑排版的列粘连问题。
- 新增识别后自定义水印文字过滤规则（支持 GUI 设置与 CLI `--watermark-filter <rules>`），可在 OCR 后自动剔除指定水印文本。
- 修复 `.xlsx` 样式导出时首行智能数值类型转换逻辑，同时完整保留表头视觉样式。

#### 运行时兼容性与下载诊断
- 支持无 AVX 指令集 CPU 本地推理：检测到 CPU 不支持 AVX 时自动跳过 OpenVINO CPU 后端，优雅回退至 ONNX Runtime CPU（或可用 GPU）继续识别，不再崩溃。
- 改进模型下载失败时的错误诊断信息，更清晰地定位网络、代理或校验问题。

### 从 v1.3.2 升级说明

- 软件内检查更新会优先拉取 `Snap2Excel-PP-diff-1.3.2-to-1.3.3-*.zip` 增量更新包。
