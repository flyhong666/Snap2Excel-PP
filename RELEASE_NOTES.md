## Snap2Excel-PP v1.3.2

本版本新增类 Excel 识别结果内联编辑与一键制作离线便携版向导，大幅优化流水线峰值内存与 GPU/模型驻留策略，并修复 1px 点线表格框线识别与多处运行时细节问题。

### 发布包

| 资产 | 说明 |
| --- | --- |
| `Snap2Excel-PP-win64.zip` | 主包（推荐）：GUI（支持 `--image --run --export`）+ ONNX Runtime DirectML 1.24.4 + OpenVINO 2026.3.1 + PDFium + `llama.cpp`（CPU + Vulkan） |
| `Snap2Excel-PP-cuda-vlm.zip` | CUDA VLM 扩展包：解压覆盖到程序目录，为 MinerU2.5-Pro Standard / Advanced 提供 CUDA 12 后端（`ggml-cuda.dll`） |
| `Snap2Excel-PP-cuda-ocr.zip` | CUDA OCR 扩展包：提供 `onnxruntime_providers_cuda.dll` 与 CUDA 12.8 / cuDNN 9.11.1 运行时 |
| `Snap2Excel-PP-win64-cuda-full.7z` | 完整 CUDA 包：主包 + CUDA OCR + CUDA VLM，无 N 卡时自动回退 OpenVINO / DirectML / Vulkan / CPU |
| `Snap2Excel-PP-diff-1.3.1-to-1.3.2-*.zip` | 差分更新包，由软件内自动更新器按当前安装变体拉取，手动下载不需要下这些 |

发布包不包含独立的 `Snap2Excel-PP-cli.exe`，脚本调用直接用 `Snap2Excel-PP.exe`；需要独立 CLI 可通过 `build_cmake.bat` 或 `build.bat` 编译。

### 主要变更

#### 识别结果类 Excel 内联编辑
- 识别结果区域支持直接键入或双击编辑单元格、拖拽选区、拖动边框调整列宽、合并/拆分单元格、插入/删除行列、TSV 粘贴与序列填充。
- 工具栏新增撤销/重做按钮，支持单元格内编辑撤销、按工作表独立的撤销/重做历史（`Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z`）以及一键还原为初始识别结果。

#### 一键制作离线便携版
- **设置 → 常规 → 离线部署** 新增「一键制作离线版」向导，支持按推荐 OCR、含 VLM 完整包、当前侧栏配置，或自由勾选任意单个模型（结构、检测、识别、辅助及 VLM）。
- 自动下载并校验缺失模型，写入关闭自动更新与默认本地模型的 `settings.json`，打包为单个 `.zip`（支持 ZIP64）或即拷即用的便携目录，便于内网/离线环境部署。

#### 内存占用与推理后端优化
- 大幅降低识别流程峰值内存：引入低内存档位（`<2 GB`）调优、非复用模式下按阶段释放结构与单元格模型、推理完成后按策略释放缓存模型并修剪进程工作集，缩小 PDF/预览及图像清理缓存上限。
- 改进 OpenVINO GPU 延迟探测与集成显卡识别，自动模式下避免对动态模型触发不必要的 OpenCL 探测；启用 ORT CPU 内存池收缩与跨克隆会话预打包权重共享。

#### 表格识别与预处理修复
- 修复 1px 点线/虚线表格边框的检测与保护逻辑，使点线有线表正确路由至有线表模式而非无线表模式，并在图像清理中保护 1px 点线与 ClearType 子像素文字边缘（Fixes #7）。
- 修复带彩色页眉/页脚的完整截图误触发透视矫正或去噪预处理的问题。

#### 命令行、网络与文件读写
- 修复 `Snap2Excel-PP.exe` 命令行模式运行后覆盖原有 `settings.json` 的问题。
- WinHTTP 请求自动遵循 Windows 系统代理配置。
- `tools/fetch_models.py` 新增 `--default-models` 参数，可仅预下载默认推荐模型。
- 文件读取启用共享模式（`FILE_SHARE_READ|WRITE|DELETE`），支持读取被其他程序打开的文件，并在打开/创建失败时提供更清晰的路径错误提示与 Win32 错误码。

### 从 v1.3.1 升级说明

- 软件内检查更新会优先拉取 `Snap2Excel-PP-diff-1.3.1-to-1.3.2-*.zip` 增量更新包。
