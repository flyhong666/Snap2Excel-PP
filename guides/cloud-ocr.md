# 云端识别配置（可选）

程序默认完全离线。如果机器不支持 AVX，或者需要用云端接口，可以配置以下两种云端方式。

## 1. 百度 AI Studio 云端 PP-OCR

在 GUI 的 **文本来源** 选 `云端 PP-OCRv6` 或 `云端 PP-OCRv5`，或 CLI 传 `--cloud`。该模式只把**文本检测和文本识别**交给 PaddleOCR AI Studio 异步接口，表格结构、分类和单元格检测仍在本地运行。

1. 到 [AI Studio 访问令牌](https://aistudio.baidu.com/account/accessToken) 获取 Token。
2. GUI 配置：切到云端模式后填入「云端 Token」，点 **保存 Token** 或按 `Enter`（`Ctrl+T` 可快速聚焦）。Token 用 Windows DPAPI 加密存在程序目录 `settings.json`，仅当前 Windows 用户可解密；未保存时会读取环境变量 `PADDLEOCR_TOKEN`。
3. CLI / 脚本调用：

```bat
set PADDLEOCR_TOKEN=你的token
Snap2Excel-PP-cli.exe table.png --models models --cloud PP-OCRv6 --out result.xlsx
Snap2Excel-PP.exe --models models --image table.png --cloud PP-OCRv6 --run 1 --export result.xlsx
```

注意事项：

- `PP-OCRv6` 对相邻表头的切分通常比 `PP-OCRv5` 准确（`PP-OCRv5` 有时会把相邻表头粘在一起）。
- `PP-OCRv6` 高峰期可能排队较久（返回 `10010` 或一直 `pending`），客户端会重试并显示状态，可随时取消；超过 10 分钟会提示换 `PP-OCRv5` 或本地模式。
- 每个模型每天 20,000 页配额，单文件上限 50 MB，超限返回 `429`。
- 图片会上传到百度 AI Studio，敏感数据不要用云端模式。
- 云端结果不保证与本地 Golden Test 逐格一致，`tools\verify_golden.py` 只测本地模型。

## 2. 腾讯云表格识别

把整张表交给腾讯云表格识别接口：V3 `RecognizeTableAccurateOCR`、V2 `RecognizeTableOCR`、V1 `TableOCR`（旧版，仅老账号可用）。接口直接返回单元格坐标、合并范围和文字，不加载本地表格结构 / 分类 / 单元格检测模型。

V2 和 V3 支持单图多表，每张表存成一个工作表（`Sheet1`、`Sheet2`…），GUI 结果区右上角用 `<` / `>` 切换；导出 XLSX 写出全部工作表，复制 TSV 和写入 WPS 针对当前选中的表。

1. 在腾讯云控制台「访问管理 → API 密钥管理」创建 `SecretId` / `SecretKey`，并确认已开通文字识别服务。
2. GUI 配置：在 **文本来源** 选腾讯云 V3 / V2 / V1，填入 `SecretId` / `SecretKey` 点 **保存腾讯云密钥**（或按 `Enter`）。密钥同样通过 Windows DPAPI 加密存在 `settings.json`，未保存时回退读环境变量。
3. CLI / 脚本调用：

```bat
set TENCENTCLOUD_SECRET_ID=你的SecretId
set TENCENTCLOUD_SECRET_KEY=你的SecretKey
rem 可选：set TENCENTCLOUD_REGION=ap-guangzhou
Snap2Excel-PP-cli.exe table.png --tencent v3 --out result.xlsx
```

腾讯云模式不需要 `--models`，不能与 `--cloud` 同时用；GUI 选腾讯云后，识别算法下拉框禁用。

注意事项：

- `ImageBase64` 大小上限：V3 10 MB、V2 7 MB、V1 3 MB。客户端先试 PNG，超限再转 JPEG 降质量并缩放，仍超限则报错。
- 限频：V3 默认 2 次/秒，V2/V1 10 次/秒，批量识别遇限频会自动退避重试。
- V1 为旧版接口，新账号可能返回 `FailedOperation.UnOpenError`；无行列坐标的表头单元格会被跳过。
- 图片会上传到腾讯云且按调用计费，敏感数据请用本地离线模式。
- 腾讯云结果不参与 `tools\verify_golden.py`。
