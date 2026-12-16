# verify/public — 公开验证语料

本目录是随仓库公开提交的验证语料。每个图片 / PDF 都有一个**同名 `.xlsx` 参考结果**
（已验收版本生成，逐单元格比对用），参考结果**不得覆盖**，实际输出只写到
`out/verify_actual/`。

## 内容

| 条目 | 说明 |
| --- | --- |
| `Clipboard_*.png` | 通用截图样例（4 组） |
| `测试图.png` / `四个一体化_考评表.png` | 通用表格样例（考评表需 `--enhance-watermark`） |
| `复杂表格80/` | 24 类 × 5 的复杂表格基准（120 对） |
| `复杂表格_扩展12类/` | 追加 12 类复杂表格基准 |

含敏感 / 真实数据的语料（银行流水、人事汇总等）不放在这里，而是留在本地
`verify/private/`（已在 `.gitignore` 中忽略）。

## 用法

- 复杂表格基准评分（report-only）：

  ```bat
  python tools\verify_accuracy.py --gt-dir verify/public/复杂表格80 --metric loose --algorithms self
  ```
