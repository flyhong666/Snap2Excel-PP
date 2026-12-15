## Snap2Excel-PP v1.3.1

本版本聚焦识别与导出精度修复、图像清理编辑器水印消除升级，以及 CUDA / OpenCL / 长路径运行时兼容性加固。

### 发布包

| 资产 | 说明 |
| --- | --- |
| `Snap2Excel-PP-win64.zip` | 主包（推荐）：GUI（支持 `--image --run --export`）+ ONNX Runtime DirectML 1.24.4 + OpenVINO 2026.3.1 + PDFium + `llama.cpp`（CPU + Vulkan） |
| `Snap2Excel-PP-cuda-vlm.zip` | CUDA VLM 扩展包：解压覆盖到程序目录，为 MinerU2.5-Pro Standard / Advanced 提供 CUDA 12 后端（`ggml-cuda.dll`） |
| `Snap2Excel-PP-cuda-ocr.zip` | CUDA OCR 扩展包：提供 `onnxruntime_providers_cuda.dll` 与 CUDA 12.8 / cuDNN 9.11.1 运行时 |
| `Snap2Excel-PP-win64-cuda-full.7z` | 完整 CUDA 包：主包 + CUDA OCR + CUDA VLM，无 N 卡时自动回退 OpenVINO / DirectML / Vulkan / CPU |
| `Snap2Excel-PP-diff-1.3.0-to-1.3.1-*.zip` | 差分更新包，由软件内自动更新器按当前安装变体拉取，手动下载不需要下这些 |

发布包不包含独立的 `Snap2Excel-PP-cli.exe`，脚本调用直接用 `Snap2Excel-PP.exe`；需要独立 CLI 可通过 `build_cmake.bat` 或 `build.bat` 编译。

### 主要变更

#### 表格识别、结果渲染与导出
- 修复自研有线表模式在裁切外边框与深色表头场景下的网格恢复问题。
- 合并物理单行带内被误拆分的幻影子行，减少自研模式下的多余拆行。
- 统一 Excel 导出、剪贴板复制与 WPS 写入的表格边框、自动换行与等比列宽/行高布局。
- 修复切换或激活识别结果表时未重算列宽导致 GUI 结果网格不显示的问题。

#### 图像清理编辑器与水印去除
- 新增点击取样 RGB 连通水印消除，支持浅色底深色水印与深色底浅色水印、红章与灰印，并优化文字与深色单元格边缘的透明过渡。
- 重构周期水印消除算法，支持子像素 FFT 与滚动条带消除。
- 预览区清理计算移至后台线程并缓存底图层，提升交互流畅度；取样未检测到目标时显示纯文本提示条。

#### 推理后端与运行环境
- 升级 cuDNN 运行时至 9.11.1，并在 CUDA EP 初始化失败时自动回退到可用后端。
- 为 SLANet、SLANeXt 与全系列 PP-OCRv5 / PP-OCRv6 模型补充无损 ONNX 支持。
- 内置 OpenCL 3.0 ICD 加载器，屏蔽缺少 OpenCL 驱动时的系统插件加载错误弹窗。
- 发布包补齐 `onnxruntime.dll` 依赖的 `MSVCP140_1.dll`，并在打包校验脚本中强制检查 DLL 导入闭环。
- 文件读写、清单与运行时检查全面支持 Windows 长路径（`>MAX_PATH`）。

#### 界面、文档与许可
- `settings.json` 持久化窗口位置与更多界面状态。
- 主项目许可证调整为 Apache License 2.0，移植自 MinerU v4.4.1 的文件及包含它们的发布包分层遵循 `LICENSES/MinerU-Open-Source-License.txt`，并更新 `NOTICE`。
- 精简重写 README、使用指南与官网文案，并优化 GitHub Actions 发布构建与打包速度。

### 从 v1.3.0 升级说明

- 软件内检查更新会优先拉取 `Snap2Excel-PP-diff-1.3.0-to-1.3.1-*.zip` 增量更新包。
- 使用 CUDA OCR 扩展包的用户由于 cuDNN 升级至 9.11.1，请同步更新 `Snap2Excel-PP-cuda-ocr.zip` 或使用 `Snap2Excel-PP-win64-cuda-full.7z`。
