# 使用指南与命令行参数

## 1. 模型下载与自动更新

### 按需下载（默认）

GUI 不需要提前手动下模型。首次点击「开始识别」时，程序按 `resources/models.json` 只下载当前选中的模型：从 ModelScope 拉取 ONNX 权重（`model.onnx` + `inference.yml`）和表格分类模型；单元格检测模型等表格分类出「有线 / 无线」后再下对应的那一个。文件会校验大小和 SHA-256，存到可执行文件同级的 `models\<id>\`。

选择 MinerU Standard / Advanced 时，只有实际走到 VLM 推理才会下载 `MinerU2.5-Pro-1.2B` 的 GGUF 解码器和视觉投影（Q8_0 共约 1.2 GB，优先 ModelScope，其次 HF-Mirror / Hugging Face），校验后存到 `models\MinerU2.5-Pro-1.2B\`。电子版 PDF 走文本层不会触发下载。`llama.cpp` 运行时已随主包提供。

离线环境或给独立 CLI 预下载模型：

```bat
rem 本地 OCR 与表格模型（内置引擎和 MinerU v4.4.1 共用）
python tools\fetch_models.py

rem 仅下载默认推荐模型组合
python tools\fetch_models.py --default-models

rem llama.cpp 运行时与 MinerU2.5-Pro GGUF 权重（Standard / Advanced 需要）
python tools\fetch_llama.py --backend vulkan --download-model
```

CLI 默认也会自动下载缺失模型，离线环境可传 `--no-auto-download` 关闭。

### 一键制作离线版

在联网电脑上打开 **⚙ 设置 → 常规 → 离线部署 → 制作离线版…**，可以把当前程序、运行时 DLL 与所选本地模型打包成拷走即用的绿色离线包：

- 支持按「推荐 OCR」、「含 VLM 完整包」、「当前侧栏配置」预设，或自由勾选任意单个模型（结构、检测、识别、辅助及 VLM）。
- 自动下载并校验缺失模型，写入关闭自动检查更新、默认本地模型的 `settings.json`，输出为单个 `.zip`（支持 ZIP64）或即拷即用的便携目录，拷到内网/离线电脑解压即可运行。

### 软件更新

- 下拉菜单选项（`resources/config.json`）和模型清单（`resources/models.json`）在编译时内嵌进 exe，随版本更新。本地调试时可在 exe 同目录放版本号不低于内置版本的同名文件覆盖。
- 启动时程序会按目录里的运行时 DLL 判断当前变体（标准版、CUDA VLM 加速版、CUDA OCR 加速版或完整 CUDA 版），并检查最新 Release 的 `update.json`。
  - 优先走差分更新：如果 `update.json` 里有对应版本和变体的差分包（`Snap2Excel-PP-diff-<旧版本>-to-<新版本>-<变体>.zip`），只下载变更文件和 S2ED 补丁，校验基准文件与还原结果的 SHA-256 后暂存到 `update\staging\`，未变动的运行时 DLL 不重下。
  - 跨版本升级或本地基准校验不通过时，自动改下当前变体对应的完整包组合，不会用 CPU 组件覆盖已装的 CUDA 扩展。
  - 暂存完成后，点「立即重启并更新」或在正常退出时，由脚本把 `update\staging\` 覆盖到程序目录，并按 `update\delete.txt` 清理旧文件。
- 发现新版本暂存后会提示一次；之后最小化到托盘时（每次会话首次）会弹托盘气泡，右键菜单也会显示「新版本 X 已就绪（退出后更新）」。窗口打开时只在顶部信息条提示，不弹气泡。
- 更新与清单从 GitHub 拉取。直连不通或太慢时自动用公共 GitHub 镜像，用目标文件分片测速选最快节点并分段下载，中途出错自动换节点。更新清单采用多源校验（直连直接采用，镜像需要两个独立镜像内容一致才采用），压缩包仍校验 SHA-256。
- 模型与更新包下载均支持 HTTP `Range` 断点续传；服务端返回 200 时丢弃半成品重下，完成后校验大小与 SHA-256。

## 2. 图形界面（GUI）

解压后双击 `Snap2Excel-PP.exe`。源码构建或需要自定义模型目录时可传参启动：

```bat
Snap2Excel-PP.exe --models models
```

不传 `--models` 时，程序依次查找 exe 同级的 `models\` 和上一级目录的 `models\`。

### 基本流程

1. 点 **打开文件**、按 `Ctrl+V` 粘贴截图，或直接把单个/多个图片、PDF 或整个文件夹拖进中间预览区（多文件/文件夹自动加入批量识别队列）。
2. 在左侧选择识别配置：
   - 识别算法：默认 `auto`（自动选择，推荐：电子 PDF 直提、常规表走内置引擎、疑难表自动切换 MinerU / VLM 兜底），也可手动切换 `内置引擎（PP-OCR）`、`MinerU v4.4.1`、`MinerU2.5-Pro Standard` 或 `MinerU2.5-Pro Advanced`；识别完成后状态栏会显示本次实际命中的引擎。
   - OCR 推理设备：`自动`（有 CUDA 12 EP 和 N 卡时优先 CUDA，否则走 OpenVINO FP32 + ONNX Runtime CPU）、`仅 GPU`（主包内置 DirectML，装了 `Snap2Excel-PP-cuda-ocr.zip` 后 N 卡走 CUDA 12）、`仅 CPU`（FP32 精度）。
   - VLM 推理设备（选 Standard / Advanced 时显示）：主包内置 Vulkan 和 CPU，装了 `Snap2Excel-PP-cuda-vlm.zip` 后 N 卡走 CUDA 12。
   - 文本来源与模型组合：默认离线本地模型，可随时点 **恢复推荐方案** 重置。
3. 原图有红/蓝章、平铺水印、多余边框或倾斜时，点预览区顶部的 **清理** 处理后再识别。
4. 右侧查看并按需微调识别结果（支持类 Excel 直接编辑与悬浮缩放控制），点 **导出**（支持 `.xlsx` / `.md` / `.txt` / `.docx`）、**写入 WPS** 或 **复制表格 (TSV)**。
5. 预览区支持悬浮缩放胶囊，可在 **⚙ 设置** 中切换文档模式与画布模式的滚轮缩放/滚动行为；如需过滤识别出的固定水印文字，可在设置中配置自定义水印文字过滤规则。

### 识别结果内联编辑（类 Excel）

识别完成后可直接在右侧结果表格里校对和修改，再导出或写入 WPS：

- **编辑与选区**：选中单元格后直接键入或双击进入编辑，支持拖拽框选多格、拖动列边框调宽、粘贴 TSV 数据与序列填充。
- **结构调整**：右键菜单支持合并/拆分单元格，以及在上方/下方插入行、在左侧/右侧插入列或删除行列。
- **撤销与重做**：工具栏与右键菜单均提供撤销/重做按钮，支持单元格内撤销与按工作表独立的撤销/重做历史（`Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z`），也可一键还原为初始识别结果。

### 图像清理编辑器

点预览区顶部的 **清理** 展开编辑器：

![图像清理编辑器](../assets/cleanup-editor.png)

- 三种模式：
  - 智能消除：沿涂抹路径分辨背景干扰与深色文字/框线，擦掉污渍或涂鸦的同时保留文字笔画。
  - 橡皮擦：用纸张底色直接擦除不需要的区域。
  - 裁剪：框选裁掉桌面背景、窗口边框或多余留白。
- 常用工具：
  - 去红章 / 蓝章：按透光通道剥离印泥色度、保留章下黑字，同时保护发票红色框线。
  - 去水印：用二维 FFT 自相关检测并消除周期性斜向平铺水印。
  - 保护笔：标记强制保留的区域，避免误擦。
- 其他操作：分屏对比、90° 旋转、撤销/重做/重置；多页 PDF 支持把当前清理配置应用到其余页。

### PDF 文档

1. 打开或拖入 PDF 后，预览区标题栏会显示是否加密、总页数和缩放比例。
2. 翻页：点底部 `‹ 1 / 3 ›` 左右箭头，或按 `PageUp` / `PageDown`、`Shift+滚轮`；点页码数字可直接跳页。
3. 预览区顶部选项：
   - 页码：1-based 范围，如 `1-3,5`、`2-`，留空识别全部；
   - 仅当前页：把范围设为当前页，再点恢复全部；
   - 文本层：电子版 PDF 优先读原生文本层（`auto` / `self` / `mineru-standard` 下有效，3 页约 0.1 秒），关闭则强制渲染后 OCR；
   - 跨页合并：拼接连续页上的同结构表格并去掉重复表头，结构不同的表拆为独立工作表；
   - 去页眉脚：合并时过滤页码、打印时间等页眉页脚行。
4. 加密 PDF 会弹窗要求输入密码，密码仅用于本次打开，不写磁盘。
5. 更多默认项在 **设置 → PDF 文档** 里配置（文本层优先、自动跨页合并、页眉页脚过滤、扫描件渲染 DPI 150/200/300）。

![多页 PDF 预览与跨页合并](../assets/pdf-workflow.png)

### 后台识别、托盘与单实例

- 全局快捷键 `Ctrl+Win+V` 可在任意程序中直接识别剪贴板最新图片，识别期间显示轻量级无焦点悬浮状态 HUD。可在设置里配置后台识别完成后的默认动作（弹出导出选项 / 自动复制 TSV / 直接写入 WPS）。窗口最小化到托盘时同样有效。
- 左侧栏的 **识别后自动复制 TSV** 只管窗口内触发的识别，设置页的后台默认动作只管全局快捷键和托盘触发的识别，互不影响。
- 托盘气泡只在窗口隐藏到托盘时弹；窗口打开时只在窗口顶部信息条提示。
- 点右上角关闭（或 `Alt+F4`）会询问最小化到托盘还是退出。单击托盘图标恢复窗口，右键菜单可恢复窗口、识别剪贴板、检查更新或退出。
- GUI 保持单实例，重复打开会唤起已有窗口；带 `--image` 的脚本化调用不受限制。

### 标题栏按钮

| 按钮 | 作用 |
| --- | --- |
| 📌 置顶 | 切换窗口置顶 |
| ☀ / 🌙 主题 | 切换亮/暗色（默认跟随系统，手动切换后固定） |
| ⚙ 设置 | 打开设置（识别与导出 / 图像增强 / PDF 文档 / 快捷键 / 常规） |
| ⟳ 检查更新 | 立即检查 GitHub 最新 Release |
| ⓘ 关于 | 打开 GitHub 仓库页面 |

### 默认快捷键

| 快捷键 | 作用 |
| --- | --- |
| `Ctrl+O` | 打开文件（图片 / PDF） |
| `Ctrl+V` | 粘贴剪贴板截图（未聚焦输入框时） |
| `F5` | 开始识别 |
| `Esc` | 取消识别 / 关闭下拉框 / 取消选中单元格 |
| `Ctrl+S` | 导出 XLSX |
| `Ctrl+C` | 复制选中单元格；未选中时复制整表 (TSV) |
| `Ctrl+Z` / `Ctrl+Y` | 撤销 / 重做表格内联修改（也支持 `Ctrl+Shift+Z`） |
| `Ctrl+T` | 聚焦云端 Token 输入框 |
| `Ctrl+Win+V` | 全局：后台识别剪贴板图片 |

所有快捷键都可在 **⚙ 设置**（或托盘右键「快捷键设置…」）里修改或清空（按 `Backspace` / `Delete` 或点 `×`），冲突时会提示，配置保存在 `settings.json`。

### GUI 脚本化调用

指定 `--export` 后，程序识别完成按后缀写出 `.xlsx` / `.md` / `.txt` / `.docx` 自动退出；指定 `--copy`（或 `--copy-tsv`）则识别后直接把表格 TSV 写入剪贴板并退出。命令行模式不会覆写原有 `settings.json`：

```bat
rem 继承程序目录的 settings.json
Snap2Excel-PP.exe --models models --image table.png --run 1 --export result.xlsx

rem 识别后直接复制 TSV 到剪贴板并退出
Snap2Excel-PP.exe --models models --image table.png --run 1 --copy

rem 导出为 Markdown / 纯文本 / Word
Snap2Excel-PP.exe --models models --image table.png --run 1 --export result.md

rem 显式开启或关闭样式导出
Snap2Excel-PP.exe --models models --image table.png --run 1 --styled --export result.xlsx
Snap2Excel-PP.exe --models models --image table.png --run 1 --no-styled --export result.xlsx

rem 使用外部 JSON 配置（兼容 settings.json 格式）
Snap2Excel-PP.exe --models models --config my_profile.json --image table.png --run 1 --export result.xlsx
```

参数优先级：命令行显式参数 > `--config` 指定文件 > 程序目录 `settings.json` > 内置默认值。

## 3. 独立命令行（CLI）

发布包从 1.2.0 起不再附带 `Snap2Excel-PP-cli.exe`。日常和单张脚本化调用直接用 `Snap2Excel-PP.exe`；需要批量清单 CLI 时可用 `build_cmake.bat` 或 `build.bat` 自行编译。

```bat
Snap2Excel-PP-cli.exe table.png --models models --out result.xlsx
```

### 批量识别

一次传多张图或用 `--list` 传路径清单时，模型只加载一次：

```bat
rem 输出到 out\<图片名>.xlsx
Snap2Excel-PP-cli.exe a.png b.png c.png --models models --out-dir out

rem 清单每行一个路径，支持 UTF-8 或 ANSI
Snap2Excel-PP-cli.exe --models models --list images.txt --out-dir out

rem 不传 --out-dir 时写到每张图同目录
Snap2Excel-PP-cli.exe a.png b.png --models models
```

- `--out` 仅限单图；批量用 `--out-dir`（不存在会自动创建）。
- 不同目录下的同名图会自动重命名为 `<图片名>-2.xlsx`。
- 单张失败不中断整批，错误打印到 stderr，全部跑完汇总成败数，有失败时退出码为 `1`。

### 命令行参数

- `--styled`：导出时将数字/百分比/金额写成数值单元格，加细边框、表头底色和对齐（默认关闭，保证逐格文本与参考文件一致）。
- `--grid-sensitivity auto|standard|adaptive|high`：网格线检测灵敏度，默认 `auto`。
- `--doc`：整页文档转 Word（`.docx`），自动还原内嵌表格（跟随 `--algorithm`，默认 `auto`）、字级粗斜体/颜色样式、列表悬挂缩进、多页页眉页脚与页码过滤及可编辑图表（可配 `--no-editable-charts`）。
- `--no-auto-download`：关闭缺失模型自动下载。
- 识别算法：
  - `--algorithm auto`（默认推荐）：自动选择（电子 PDF 直提、常规表走内置引擎、疑难表自动 VLM 兜底）；
  - `--algorithm self`：内置引擎（PP-OCR + 单元格检测 + 网格重建）；
  - `--algorithm mineru`（或 `--mineru`）：MinerU v4.4.1 C++ 移植；
  - `--algorithm standard`（或 `--mineru-standard`）：电子 PDF 走文本层，其余走 MinerU2.5-Pro VLM；
  - `--algorithm advanced`（或 `--mineru-advanced`）：全部走 VLM。
- 识别精度档位：
  - `--rec-tier fast|accurate|hybrid`：默认 `fast`；
  - `--high-acc-rec <dir>`：低置信度二次识别使用的高精度模型目录。
- OCR 设备：
  - `--ocr-device auto|gpu|cpu`：默认 `auto`（有 CUDA 12 EP 与 N 卡时优先 CUDA，否则 OpenVINO FP32 + ORT CPU；`gpu` 无 CUDA 时走内置 DirectML）；
  - `--ocr-gpu-id <n>`：GPU 编号，默认 `0`。
- VLM 选项（Standard / Advanced 有效）：
  - `--vlm-device auto|gpu|cpu`：默认 `auto`（优先 GPU，失败回退 CPU）；
  - `--vlm-model <gguf>` / `--vlm-mmproj <gguf>`：指定解码器和视觉投影权重；
  - `--vlm-gpu-layers <n>`：卸载到 GPU 的层数（默认全部）；
  - `--vlm-threads <n>`：CPU 线程数（默认全部物理 P 核）；
  - `--vlm-url <url>`：连接 OpenAI 兼容的远程 VLM 服务（llama-server / vLLM / LMDeploy）；
  - `--llama-dir <dir>`：`llama-server.exe` / `llama-mtmd-cli.exe` 目录。
- 图像预处理（默认全部关闭）：
  - `--preprocess-mode auto|clean|dark|scan|photo|watermark|color|manual`：预设模式；
  - `--auto-orient` / `--no-auto-orient`：开关自动方向检测（0°/90°/180°/270°）；
  - `--enhance-crop`：纯色留白裁剪（四周占比 ≥ 8%）；
  - `--enhance-chrome`：去窗口标题栏与边框；
  - `--enhance-table-roi`：裁出主体表格区域；
  - `--enhance-dewarp`：手机翻拍透视矫正；
  - `--enhance-deskew`：霍夫直线倾斜校正（0.6°~15°）；
  - `--enhance-invert`：深色截图反色；
  - `--enhance-watermark`：半透明水印去除；
  - `--watermark-filter <rules>`：识别后自定义水印文字过滤规则；
  - `--enhance-red-stamp`：红/蓝印章透明通道剥离；
  - `--enhance-low-quality`：一键开启以下 4 项扫描画质增强：
    - `--enhance-normalize`：光照不均背景归一化；
    - `--enhance-denoise`：椒盐噪点与纸张斑点去噪；
    - `--enhance-faded`：淡印墨迹增强；
    - `--enhance-sharpen`：轻度模糊锐化；
  - `--enhance-refine`：低置信度（< 0.85）文本框扩边放大重识；
  - `--enhance-color-rules`：低对比度彩色表格线检测；
  - `--enhance`：同时开启全部增强项。
- PDF 选项（默认开启跨页合并）：
  - `--pdf-pages <spec>`：1-based 页码范围（如 `1-5,8`、`2-`）；
  - `--pdf-password <pwd>`：打开密码（也支持环境变量 `SNAP2EXCEL_PDF_PASSWORD`）；
  - `--pdf-dpi <72..400>`：渲染分辨率，默认 `200`；
  - `--pdf-no-merge`：关闭跨页合并，每页单独一个工作表；
  - `--pdf-keep-noise`：保留页码 / 打印时间等页脚行；
  - `--pdf-force-ocr`：强制渲染成图后 OCR。
  - 示例：`Snap2Excel-PP-cli.exe statement.pdf --models models --pdf-password 123456 --pdf-pages 1-3 --algorithm self --out statement.xlsx`
- 日志：
  - `--log-level trace|debug|info|warn|error|off`；
  - `--log-file <path>`；
  - `-v` / `--verbose`：同时输出调试日志到 stderr。
- 云端参数：`--cloud PP-OCRv6|PP-OCRv5`、`--tencent v3|v2|v1`（不可混用），见 [云端识别配置](cloud-ocr.md)。

## 4. 卸载

软件不写注册表，也不在 `%LOCALAPPDATA%` 留数据：配置在 `settings.json`，日志在 `logs\`，模型在 `models\`。退出程序后直接删除整个目录即可卸载（需要留模型的话提前拷走 `models\`）。
