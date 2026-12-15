## Snap2Excel-PP v1.3.0

本版本将本地推理后端从 Paddle Inference 迁到了 ONNX Runtime（DirectML / CUDA 12）+ OpenVINO，新增交互式图像清理编辑器和 14 项可选图像预处理开关，改进了长表、宽表、无线/三线表和 PDF 表格的恢复逻辑；同时改为纯绿色便携目录存放配置，并加入了 S2ED 二进制差分更新。

### 发布包

| 资产 | 大小 | 说明 |
| --- | --- | --- |
| `Snap2Excel-PP-win64.zip` | ~78.5 MB | 主包（推荐）：GUI（支持 `--image --run --export`）+ ONNX Runtime DirectML 1.24.4 + OpenVINO 2026.3.1 + PDFium + `llama.cpp`（CPU + Vulkan） |
| `Snap2Excel-PP-cuda-vlm.zip` | ~721 MB | CUDA VLM 扩展包：解压覆盖到程序目录，为 MinerU2.5-Pro Standard / Advanced 提供 CUDA 12 后端（`ggml-cuda.dll`） |
| `Snap2Excel-PP-cuda-ocr.zip` | ~1.57 GB | CUDA OCR 扩展包：提供 `onnxruntime_providers_cuda.dll` 与 CUDA 12.8 / cuDNN 9.8 运行时 |
| `Snap2Excel-PP-win64-cuda-full.7z` | ~1.43 GB | 完整 CUDA 包：主包 + CUDA OCR + CUDA VLM，无 N 卡时自动回退 OpenVINO / DirectML / Vulkan / CPU |
| `Snap2Excel-PP-diff-1.2.0-to-1.3.0-*.zip` | 48.7 MB – 1.62 GB | 差分更新包，由软件内自动更新器按当前安装变体拉取，手动下载不需要下这些 |

发布包不包含独立的 `Snap2Excel-PP-cli.exe`，脚本调用直接用 `Snap2Excel-PP.exe`；需要独立 CLI 可通过 `build_cmake.bat` 或 `build.bat` 编译。

### 主要变更

#### 推理后端与模型下载
- 本地推理迁移至 ONNX Runtime DirectML + OpenVINO + 可选 CUDA 12 EP，模型改用 ONNX 格式（`model.onnx` + `inference.yml`）。
- 自动模式下，无 CUDA 12 EP 时 `det` 和 `cell` 走 OpenVINO FP32；Intel 显卡支持 `cell_det` / `rec` 静态形状缓存。
- 主包自带 DirectML，NVIDIA / AMD / Intel 显卡均可直接选 GPU 模式；N 卡可叠加 CUDA 12 扩展包。
- ONNX 模型与 MinerU2.5-Pro VLM GGUF 权重托管到自有 ModelScope 镜像，按文件按需下载，下载过程显示进度并支持取消。

#### 图像清理编辑器与预处理
- 预览区点击 **清理** 可展开编辑器，包含智能消除、橡皮擦、裁剪三种模式和保护笔。
- 支持红/蓝印章透明通道恢复、FFT 二维自相关周期水印消除、斜向水印检测、分屏对比、高分辨率预览缓存、长图适配、90° 旋转、撤销/重做以及多页 PDF 同步应用。
- 新增 4 组共 14 项预处理开关：构图裁剪与几何矫正（留白裁剪、去窗口边框、表格 ROI、透视纠偏、倾斜校正）、干扰与色彩（深色反色、水印、红章）、扫描画质（背景归一化、去噪、淡印增强、锐化）、识别与网格辅助，并加入自动方向校正。

#### 表格识别与 PDF
- 默认识别算法调整为自研算法（`self`），快捷模式拆分为自研 / MinerU 基础 / MinerU2.5 标准 / MinerU2.5 增强 / 百度云端 / 腾讯云端，自研逻辑与 MinerU v4.4.1 解耦。
- 极长有线表改为分段检测和原图网格重建；超宽表支持分块 DB 检测与逐格重识，修复大分块检测 OOM。
- 改进无线表与三线表的 OCR 框聚类、粘连子列切分与窄列规范化；补齐合并子行保留、表头阶梯边修复、竖排表头、多行中文单元格、复选框、单字符 `/` 与微小墨迹补识，以及低置信度二次识别。
- 完善 PDF 表格提取：电子版文本层直出、加密 PDF 密码输入、多页预览与跨页合并。

#### 导出、界面与脚本化
- XLSX、WPS 与剪贴板（TSV / HTML）统一按实测文本宽度和换行行数计算列宽/行高，兼容合并单元格。
- WPS 写入移到后台线程，改为单次 `Range.Value2` 批量写入。
- 重构侧边栏布局，修复缩放与控件状态；新增后台任务托盘通知、任务栏闪烁、任务栏/标题栏进度；加固 Direct2D / DirectComposition 设备丢失恢复。
- `Snap2Excel-PP.exe --image --run 1 --export` 默认继承 `settings.json`，新增 `--styled` / `--no-styled` 和 `--config <json>`。

#### 便携化、更新与协议
- 配置和快捷键从注册表（`HKCU\Software\PPTableOCR`）迁至程序目录 `settings.json`（云端密钥用 Windows DPAPI 加密）；日志写入 `logs/`；移除卸载脚本，删目录即可卸载。
- 移除启动时远端拉取 `config.json` / `models.json`，改为随版本内置；新增 S2ED 二进制差分更新，更新器按当前安装变体优先走增量包。
- 许可证由 AGPL-3.0 调整为分层许可：主项目自研代码采用 Apache License 2.0，移植自 MinerU v4.4.1 的 4 个文件（及包含它们的发布包）遵循 `LICENSES/MinerU-Open-Source-License.txt`，并更新 `NOTICE` 补齐全部第三方运行时声明。

### 已知限制

- 本地推理需要 CPU 支持 AVX / AVX2；虚拟机或云桌面需开启 AVX 与 XSAVE 透传（纯云端模式不受限制）。
- 扫描件 PDF 中若红章完全不透明覆盖导致底层笔画丢失，去章无法还原被遮挡的笔画，建议优先使用电子版 PDF。
- CUDA 扩展包需与同版本主包的 CUDA 12.8 / cuDNN 9.8 及 `llama.cpp` 运行时匹配。

### 从 v1.2.0 升级说明

- v1.3.0 改用程序目录 `settings.json` 存配置，旧版注册表里的设置和云端密钥需在首次启动后重新确认或填写。
- 本地推理已换为 ONNX 格式，原 Paddle 模型目录不再复用，首次识别会自动重新下载 ONNX 模型；首次用 MinerU2.5-Pro Standard / Advanced 会按需下载约 1.2 GB 的 GGUF 权重。
- CUDA 用户升级主包后，请同步替换 v1.3.0 的 `Snap2Excel-PP-cuda-vlm.zip` / `Snap2Excel-PP-cuda-ocr.zip`，或直接下 `Snap2Excel-PP-win64-cuda-full.7z`。
