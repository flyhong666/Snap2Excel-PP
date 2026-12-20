# 系统要求与常见报错排查

## 系统与硬件要求

Windows 10 1803+ / Windows 11 x64。发布包自带全部运行时 DLL，不需要装 Python 或 VC++ 运行库：

- OCR / 表格推理：`onnxruntime.dll`、`onnxruntime_providers_shared.dll`、`DirectML.dll`，以及 OpenVINO 组件（`openvino_c.dll`、`openvino.dll`、`openvino_intel_cpu_plugin.dll`、`openvino_intel_gpu_plugin.dll`、`openvino_onnx_frontend.dll`、`cache.json`、`tbb12.dll`、`tbbbind_2_5.dll`、`tbbmalloc.dll`）；
- PDF 与 VLM：`pdfium.dll`、`ggml.dll`、`ggml-base.dll`、`libomp.dll`、`llama.dll`、`mtmd.dll` 及 `llama\` 后端插件目录（CPU + Vulkan）；
- MSVC 运行库：`MSVCP140.dll`、`MSVCP140_1.dll`、`VCRUNTIME140.dll`、`VCRUNTIME140_1.dll`。

`pdfium.dll` 和 `ggml.dll` 是普通导入，缺少会打不开程序；`onnxruntime.dll`、`llama.dll`、`mtmd.dll` 为延迟加载。

- **CPU**：支持标准 x64 CPU 本地离线推理。处理器支持 **AVX / AVX2**（虚拟机需透传 AVX 与 XSAVE）时自动启用 OpenVINO CPU 加速；无 AVX 的老旧 CPU 或虚拟机上会自动跳过 OpenVINO 并回退到 **ONNX Runtime CPU**（及可用的 DirectML / CUDA GPU），`llama.cpp` VLM 也会自动选择 SSE4.2 / 基础 x64 后端。仅用腾讯云识图时不依赖本地推理 DLL，但读 PDF 仍需要 `pdfium.dll`。
- **OCR 设备**：
  - `自动`：有 CUDA 12 EP 和 N 卡时优先 CUDA，否则用 OpenVINO FP32 + ONNX Runtime CPU；
  - `仅 GPU`：主包自带 DirectML（N/A/I 卡均可），N 卡需要 CUDA 12 时额外解压 `Snap2Excel-PP-cuda-ocr.zip` 或直接下完整 CUDA 包；
  - `仅 CPU`：强制纯 CPU。
- **VLM（MinerU Standard / Advanced）**：主包带 Vulkan 和 CPU 后端，显存不够或驱动不支持时自动回退 CPU。权重约 1.2 GB，CPU 推理建议至少 8 GB 可用内存。N 卡可叠加 `Snap2Excel-PP-cuda-vlm.zip` 用 CUDA 12。

### 受控 / 企业环境注意

- 必须把整个 zip 完整解压到本地目录，不要在压缩包预览窗里直接双击 exe，也不要只拷走 exe。
- 浏览器下载的 zip 解压前可右键「属性」勾选 **解除锁定**，或解压后在目录里跑 `Get-ChildItem -Recurse | Unblock-File`。
- 开了 Exploit Protection（CIG / ACG）、AppLocker / WDAC 或企业杀软 / EDR 时，需把程序目录加白名单，避免未签名的推理 DLL 被拦。
- 本地推理 DLL 缺失或被拦时，程序本身仍能打开，点「开始识别」会提示具体缺哪个 DLL 或错误码，此时仍可切腾讯云模式。

## 常见报错对照

识别报错会原样显示在界面顶部信息条（`识别失败：<原因>`），CLI 输出到 stderr 并以退出码 `1` 结束。

### 无法读取图片

失败时提示 `无法读取图片：<原因>`：

| 提示 | 原因 | 处理 |
| --- | --- | --- |
| 文件不存在或路径无效 | 文件被移走/删除，或路径非法 | 重新选择文件 |
| 没有访问权限 | 文件被 ACL 限制或目录无权访问 | 复制到可写目录重试 |
| 文件正被其他程序占用 | 其他程序独占打开了该文件 | 关掉占用程序重试 |
| 文件过大（超过 1 GiB） | 超过单文件 1 GiB 上限 | 压缩或拆分图片 |
| 文件为空（0 字节） | 下载或导出中断留下空文件 | 重新获取文件 |
| 格式不受支持或文件已损坏 | 扩展名不对或文件截断 | 用看图软件确认，必要时另存为 PNG |

内置 OpenCV 5.0.0 静态库处理 JPEG / PNG；WebP、TIFF、BMP、GIF、HEIC 会先试 OpenCV，失败后回退 Windows Imaging Component（WIC）并按 EXIF 方向旋转。两者都解不开才会报格式不支持或损坏。

### 其他报错

| 提示 | 原因 | 处理 |
| --- | --- | --- |
| 未找到模型文件：`<目录>` | `models\` 缺模型或目录缺 `model.onnx` / `inference.yml` | GUI 点「开始识别」会自动下；CLI 先跑 `python tools\fetch_models.py` |
| 未知模型：`<id>` | 选了不在 `resources/models.json` 里的模型 | 点「恢复推荐方案」或更新 `models.json` |
| 模型下载失败（HTTP `xxx` / 诊断信息） | 断网、代理问题、远端暂不可用或证书/超时错误 | 按界面给出的详细诊断信息检查网络与系统代理设置（程序自动遵循 Windows 代理）后重试，支持断点续传 |
| 模型 SHA-256 校验失败 / 模型大小校验失败 | 文件下坏了或被劫持 | 删掉残缺文件或对应模型目录重试 |
| 请先在「云端 Token」中填写访问令牌 | 选了百度云端但没填 Token | 见 [云端识别配置](cloud-ocr.md)，或切回本地 |
| 云端识别失败：`<errorMsg>` | AI Studio 返回失败（配额、文件过大、模型不匹配） | 按提示处理；单文件上限 50 MB |
| 云端任务超时，仍在排队 | `PP-OCRv6` 高峰排队超 10 分钟 | 稍后重试，或换 `PP-OCRv5` / 本地模式 |
| 无法连接云端服务 / 云端请求发送失败 | 无网、代理或防火墙拦截 | 确认能访问 `paddleocr.aistudio-app.com` |
| 腾讯云识别失败：`<Message>`（`<Code>`） | 密钥错误、未开通服务、欠费、限频或图片过大 | 按错误码处理，检查 `TENCENTCLOUD_REGION` |
| 未配置腾讯云 SecretId / SecretKey | 选了腾讯云但没填密钥也没设环境变量 | 在 GUI 填写保存，或设 `TENCENTCLOUD_SECRET_ID` / `TENCENTCLOUD_SECRET_KEY` |
| 腾讯云未返回单元格坐标 | V2/V3 没返回有效 Cells（或 V1 只有无坐标表头） | 换 V2/V3，或确认图里有表格 |
| PDF 已加密，请提供打开密码（命令行使用 `--pdf-password`） | 加密 PDF 未传密码，脚本模式无法弹窗 | GUI 弹窗输入；CLI 传 `--pdf-password` 或设 `SNAP2EXCEL_PDF_PASSWORD` |
| PDF 密码错误，请检查后重试 | 密码不对 | 检查大小写重新输入 |
| 无法读取 PDF：`<原因>` | 文件损坏或 PDFium 加载失败 | 用 PDF 阅读器确认文件正常，必要时重导出 |
| PDF 页码范围无效：`<原因>` | 超出总页数或语法错 | 用 `1-3,5`、`2-` 这类 1-based 格式 |
| MinerU VLM 模型不可用 / VLM 下载失败 | 未下 MinerU2.5-Pro GGUF，或网络/磁盘空间不足 | 联网自动下载，或跑 `python tools\fetch_llama.py --backend vulkan --download-model` |
| 缺少 llama.cpp 运行时（llama.dll / mtmd.dll / ggml*.dll） | 压缩包没解压完整或只拷了 exe | 完整解压发布包（含 `llama\` 目录），或切回内置引擎 / MinerU v4.4.1 / 腾讯云 |
| 扫描件红/蓝印章或平铺水印导致漏识/错识 | 印章或水印压住文字和框线 | 点预览区 **清理** 用去章 / 去水印处理后再识；印章完全不透明压死笔画时建议用电子版 PDF |
| 导出失败 / cannot write xlsx | 路径不可写或文件被 Excel/WPS 占着 | 关掉占用文件或换保存路径 |
| 程序目录缺少本地推理组件 `onnxruntime.dll` | 没完整解压或只拷了 exe | 完整解压整个发布包 |
| 本地推理组件 `<dll>` 初始化失败（0xc0000142） | 企业策略（AppLocker / WDAC / 杀软 / EDR）拦截，或没解除下载锁定 | 解除下载锁定并加目录白名单，或换腾讯云 |
| 本地推理组件 `<dll>` 加载时崩溃（异常码 0x…） | 驱动异常或安全软件 Hook 导致崩溃 | 更新驱动，把程序目录加杀软白名单 |
| 本地推理组件 `<dll>` 的依赖文件缺失（错误 126） | 缺 DLL | 重新下载并完整解压 |
| 本地推理组件 `<dll>` 被系统拒绝加载（错误 5） | 被杀软隔离或目录无权限 | 检查隔离区和目录权限 |
| 本地推理组件 `<dll>` 与当前程序架构不符（错误 193） | 混入了 32 位 DLL | 使用 win64 发布包，不要混用 32 位 DLL |
