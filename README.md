# Snap2Excel-PP

Windows x64 离线表格识别工具（C++17 / Win32 / Direct2D），把图片、剪贴板截图或多页 PDF 里的表格转成可编辑的 `.xlsx`（也支持 `.md` / `.txt` / `.docx`），还可以直接写进 WPS 或复制为 TSV / HTML。

运行时不依赖 Python，不需要装 VC++ 运行库，解压就能用。

[官网下载](https://snap2excel-pp.pages.dev/) · [GitHub Releases](https://github.com/x500x/Snap2Excel-PP/releases/latest) · [使用指南](guides/usage.md) · [云端配置](guides/cloud-ocr.md) · [排障与系统要求](guides/troubleshooting.md)

| 亮色模式 | 暗色模式 |
| :---: | :---: |
| ![亮色界面](assets/screenshot-light.png) | ![暗色界面](assets/screenshot-dark.png) |

上图为 `v1.3.4` 实机界面（默认「自动选择」模式）：左侧快速切换识别模式与画质修复，中间预览原图/电子 PDF，右侧直接展示可编辑的类 Excel 表格并在状态栏标明本次实际命中的识别引擎。

## 功能概览

- **本地多后端推理**：使用 ONNX Runtime 1.24、OpenVINO、DirectML 1.15、进程内 `llama.cpp` 和 PDFium。启动时按本机物理核数和可用内存分配线程与并发数；CPU 下卷积模型走 OpenVINO FP32，显卡支持 Intel GPU、DirectML、Vulkan（VLM）和可选的 CUDA 12 扩展包。
- **多种识别引擎与自动选择（默认推荐）**：
  - `auto`（默认推荐）：电子版 PDF 优先直提原生文本层，常规表走内置引擎，遇到无框/倾斜/非对称/低置信度疑难表通过双门控评分自动切换 MinerU / 本地 VLM 兜底；识别完成后在状态栏标明本次实际命中的引擎。
  - `self`（内置引擎）：`PP-LCNet_x1_0_doc_ori`（方向校正）+ `PP-DocLayout_plus-L`（版面与窗口裁切）+ PP-OCRv6 + `SLANeXt_wired` / `SLANeXt_wireless` / `SLANet_plus` + RT-DETR 单元格检测 + 物理证据评分与 CV 网格重建，覆盖有线表、无线表 / 三线表、非对称 KV 表单、复选框、窄列和多行中文单元格。
  - `mineru`：MinerU v4.4.1 PP-OCR 表格流水线的 C++ 移植（`SLANet_plus` TableMatch + TableRecover）。
  - `mineru-standard` / `mineru-advanced`：内置 `MinerU2.5-Pro-1.2B` VLM（`llama.cpp`），Standard 对电子版 PDF 优先读文本层、扫描件和复杂图片走 VLM，Advanced 全部走 VLM。
  - 可选云端：百度 AI Studio（PP-OCRv6 / PP-OCRv5）和腾讯云表格识别（V3 / V2 / V1），密钥通过 Windows DPAPI 加密存在本地 `settings.json`。
- **整页文档转 Word（`.docx`）与可编辑图表**：支持将复杂图文 PDF 或长截图还原为结构化 `.docx`，内嵌表格直接接入 `auto`/调用方表格引擎；电子 PDF 自动提取字级富文本样式（粗体、斜体、下划线、有效文字颜色）、列表 2 字符悬挂缩进与多页重复页眉/页脚及独立页码过滤；支持高清插图以及柱状图 / 条形图 / 折线图 / 饼图原生可编辑 Word 图表。
- **图像清理与预处理**：预览区内置清理编辑器，支持色相无关的彩色斜向水印闭式反混合去除、去红/蓝章（保留章下黑字、保护发票红框）、FFT 周期平铺去水印、智能消除、橡皮擦、保护笔、分屏对比、裁剪和旋转；支持识别后自定义水印文字过滤，另有 14 项可选预处理开关（默认关闭）。
- **高分辨率 PDF 与批量队列**：内置 PDFium，支持加密 PDF（密码不落盘）、翻页预览、页码范围（如 `1-3,5`）、仅当前页、72–600 DPI 自定义渲染、自适应长边、8×8 二维分块检测与 600 DPI ROI 超采样；支持旋转页、三线表/斑马纹表与多表页自动拆分，电子版 PDF 直接读原生文本层（3 页约 0.1 秒）并支持跨页合并与自动去重表头；GUI 支持多文件与文件夹批量识别队列。
- **结果编辑与一键离线打包**：右侧识别结果支持类 Excel 内联编辑（双击或直接键入编辑、单元格对齐菜单左/中/右/自动、合并/拆分单元格、插删行列、拖动列宽、序列填充、按工作表独立撤销/重做与一键还原）；**设置 → 一键制作离线版** 支持自由勾选任意模型，自动下载校验并打包成内网拷走即用的绿色离线包（`.zip` 或文件夹）。
- **直连加速、桌面体验与可靠性**：内置类 Watt Toolkit 零配置 GitHub 直连加速（空 SNI），国内网络可直接检查更新、拉取差分更新包与模型；支持全局快捷键 `Ctrl+Win+V` 后台识别剪贴板图片（可配默认动作 TSV / WPS / 弹窗）与无焦点悬浮状态 HUD；支持无 AVX CPU 自动回退、SEH 崩溃转储（Minidump）、PowerShell 安全自更新与 Zip-bomb 防护；支持导出 `.xlsx`（自动列宽行高、`--styled` 样式）、`.md`、`.txt`、`.docx`、后台 COM 写入 WPS 与复制 TSV / HTML。

## 架构简图

![识别链路与后端架构](assets/architecture-pipeline.png)

## 图像清理

![图像清理编辑器](assets/cleanup-editor.png)

遇到平铺水印、红章、阴影或多余边框时，在预览区点 **清理** 进入编辑模式：

- 去红章 / 去水印：红章按透光通道剥离印泥并保留下方黑字，平铺水印用 FFT 频域自相关处理，也可以用画笔手动涂抹。
- 橡皮擦与保护笔：用纸张底色擦掉批注或污渍，右键或保护笔恢复原始像素。
- 裁剪、旋转与多页应用：支持 90° 旋转、框选裁剪、分屏对比，以及把当前配置同步到 PDF 的其余页面。

## 多页 PDF 与跨页合并

![多页 PDF 预览与跨页合并](assets/pdf-workflow.png)

上图为 3 页加密网银回单 PDF：预览区底部可翻页或输入页码跳转，顶部可设页码范围、仅当前页、文本层、跨页合并与去页眉脚；右侧把三页合并为 52 行 × 7 列的单张表。电子版 PDF 在 `auto`、`self` 和 `mineru-standard` 下直接读文本层，扫描件或 `mineru` / `mineru-advanced` 会渲染后走 OCR / VLM。

## 合并单元格效果

![合并单元格识别对比](assets/merged-cells-demo.png)

上方为原图（`04_合并单元格表_01.png`），下方为导出的 `.xlsx` 网格渲染（蓝色为合并区域），19 行 × 12 列共 22 处合并单元格全部还原。

## 整页转 Word（`.docx`）与可编辑图表

除了纯表格导出，工具内置了独立的 Word 文档还原管线（CLI 使用 `--doc`）：

- **电子版 PDF**：直接读取 PDFium 原生文本层与矢量图形，自动划分标题层级、保留字级粗体/斜体/下划线与有效文字色、为列表项添加悬挂缩进，并自动过滤多页重复页眉/页脚与页边距独立页码；内嵌表格直接还原为原生 Word 合并单元格表格，柱状/条形/折线/饼图支持导出为带底层数据表的原生可编辑 Word 图表。
- **扫描件 PDF 与长截图**：自动经过方向校正、版面区域检测与文字/表格/插图分流，内嵌表格默认走 `Auto` 路由（常规表用内置引擎，疑难表自动触发 VLM 兜底）。
- **快速示例**：`Snap2Excel-PP-cli.exe --doc report.pdf --out report.docx`（加 `--no-editable-charts` 可将图表固定为高清插图）。

## 识别算法对比

| 算法 | 说明 | 适用场景 |
| --- | --- | --- |
| 自动选择（`auto`，默认推荐） | 电子 PDF 优先直提，常规表走内置引擎，疑难/低置信度表自动触发 MinerU / 本地 VLM 兜底 | 绝大多数日常截图、扫描件与混合 PDF 场景 |
| 内置引擎（`self`） | `PP-LCNet_x1_0_doc_ori` + `PP-DocLayout_plus-L` + PP-OCRv6 + `SLANeXt` / `SLANet_plus` + RT-DETR + CV 网格重建 | 追求快速稳定的常规截图、密集表、超长表、三线表 / 无线表 |
| MinerU v4.4.1（`mineru`） | MinerU PP-OCR 表格流水线 C++ 移植 | 常规有线表，或需要与 MinerU 原版逻辑对照时 |
| MinerU2.5-Pro Standard（`mineru-standard`） | 电子 PDF 走文本层，复杂图片和扫描件走 1.2B VLM | 电子 PDF 与扫描件混合场景 |
| MinerU2.5-Pro Advanced（`mineru-advanced`） | 图片与 PDF 全部走 1.2B VLM | 跨栏混排或传统网格模型拆不开的异形表 |

## 下载与使用

- 官网（含 Cloudflare 下载中转与 SHA-256）：[https://snap2excel-pp.pages.dev/](https://snap2excel-pp.pages.dev/)
- GitHub Releases：[最新版本](https://github.com/x500x/Snap2Excel-PP/releases/latest)

| 发布包 | 说明 |
| --- | --- |
| `Snap2Excel-PP-win64.zip` | 主包（推荐）：GUI（含 `--image` 命令行模式）+ ONNX Runtime / OpenVINO / DirectML / Vulkan / PDFium 运行时 |
| `Snap2Excel-PP-cuda-vlm.zip` | NVIDIA CUDA 12 VLM 扩展包，解压覆盖到主包目录 |
| `Snap2Excel-PP-cuda-ocr.zip` | NVIDIA CUDA 12 OCR 扩展包（ONNX Runtime CUDA EP），解压覆盖到主包目录 |
| `Snap2Excel-PP-win64-cuda-full.7z` | 完整 CUDA 包（主包 + CUDA VLM + CUDA OCR） |

### 上手步骤

1. 把 `Snap2Excel-PP-win64.zip` 完整解压到本地目录，双击 `Snap2Excel-PP.exe`。
2. 拖入图片（PNG / JPG / BMP / WebP / TIFF / HEIC）或 PDF、`Ctrl+V` 粘贴截图，或在任意窗口按 `Ctrl+Win+V` 识别剪贴板图片。
3. 按 `F5` 识别（首次使用会自动按需下载所选模型并校验 SHA-256，下载后可离线使用），完成后点 **导出 XLSX**、**写入 WPS** 或 **复制表格 (TSV)**。

系统要求：Windows 10 1803+ / Windows 11 x64（支持无 AVX 的老旧 CPU / 虚拟机，自动跳过 OpenVINO 并回退到 ONNX Runtime CPU 推理；支持 AVX / AVX2 可获得更快加速）。软件为绿色便携版，配置存在同目录 `settings.json`，日志存在 `logs\`，支持软件内增量更新；直接删除目录即可卸载。

## 命令行调用

发布包里的 `Snap2Excel-PP.exe` 支持脚本化调用，默认读取 GUI 保存的 `settings.json`（运行不会覆盖原配置），也可用 `--styled` / `--no-styled` 和 `--config <json>` 覆盖：

```bat
rem 使用当前 settings.json 配置识别并导出
Snap2Excel-PP.exe --models models --image table.png --run 1 --export result.xlsx

rem 识别完成后直接复制 TSV 到剪贴板并退出
Snap2Excel-PP.exe --models models --image table.png --run 1 --copy

rem 显式开启样式导出，或指定独立配置文件（按后缀支持 .xlsx / .md / .txt / .docx）
Snap2Excel-PP.exe --models models --image table.png --run 1 --styled --export result.xlsx
Snap2Excel-PP.exe --models models --config profile.json --image table.png --run 1 --export result.xlsx
```

批量清单处理与整页转 Word（`--doc`，支持 `Auto` 内嵌表格识别、字级富文本样式/列表缩进与多页页眉页脚过滤）用的独立 `Snap2Excel-PP-cli.exe` 可从源码编译（示例：`Snap2Excel-PP-cli.exe --doc report.pdf --out report.docx`），详见 [使用指南](guides/usage.md)。

## 相关文档

- [使用指南与命令行参数](guides/usage.md)
- [云端识别配置](guides/cloud-ocr.md)
- [系统要求与常见报错排查](guides/troubleshooting.md)
- [从源码构建与技术说明](guides/building-and-internals.md)
- [官网与下载中转部署](docs/DEPLOY.md)

## 已知限制

- 极密集小字截图下，默认的 `PP-OCRv6_small_rec` 偶尔会出现单字误识，可在侧栏换 `PP-OCRv6_medium_rec` 或 VLM。
- 扫描件 PDF 中如果红章完全不透明且压住了文字笔画，去章与 OCR 无法凭空补回缺失笔画。

## 许可证

- 主项目自研代码采用 [Apache License 2.0](LICENSE)。
- `src/mineru_table.h/.cpp` 与 `src/mineru_vlm.h/.cpp` 移植自 MinerU v4.4.1，遵循 [MinerU Open Source License](LICENSES/MinerU-Open-Source-License.txt)（Apache-2.0 附加商业门槛与在线服务标识条款）。预编译发布包包含上述模块，因此二进制分发整体同样受该附加条款约束。
- 第三方组件版权与许可声明见 [NOTICE](NOTICE)。
