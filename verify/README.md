# `verify/` — 验证语料与评测基准目录

本目录采用**三层隔离结构**（`golden/` 回归门禁、`benchmarks/` 泛化评测、`triage/` 待排查样本），由根目录 `verify.bat`（即 `python tools/verify.py`）统一驱动。所有测试实际产物统一输出到 `out/verify/`，**严禁在任何测试流程中覆盖 `verify/` 下的参考 `.xlsx` 基线**。

## 目录层次

```text
verify/
├── README.md                     # 本说明文档
├── golden_manifest.json          # 声明式 Golden 回归清单（参数绑定、已知差异容差、排除项说明）
├── golden/                       # [Tier 1 & Tier 2] 逐单元格 + 合并区域严格回归门禁
│   ├── public/                   # 随仓库提交的公开 Golden 语料（6 组 PNG + 参考 .xlsx）
│   └── private/                  # [gitignored] 本地私有 Golden 语料（加密/普通电子网银 PDF + issue7 表格）
├── benchmarks/                   # [Tier 3] 大规模准确率、抗干扰与泛化压力评测集（TEDS / S-TEDS / Grid / Loose）
│   ├── 复杂表格80/               # 随仓库提交：24 类 × 5 张复杂表格公开基准（120 组）
│   ├── 复杂表格_扩展12类/        # 随仓库提交：追加 12 类复杂场景公开基准（25~36 类）
│   ├── watermark_test/           # [gitignored] 28 组水印检测与清理基准（26 阳性 + 2 阴性对照 + ground_truth）
│   └── private/                  # [gitignored] 本地私有评测集（holdout_public / holdout_synth / shangmi / docx_suite）
└── triage/                       # [gitignored] 临时复现与待归档疑难样本（隔离存放，不进入自动门禁）
```

## 快速命令速查

在仓库根目录直接运行 `verify.bat` 或 `python tools/verify.py`：

| 层级 | 命令 | 耗时 | 覆盖内容 |
| --- | --- | --- | --- |
| **Tier 0 (`fast`)** | `verify.bat --tier fast` | ~2s | 版本/模型清单一致性校验 + 根目录整洁度检查 + C++17 核心单元测试（`/W4 /WX`） |
| **Tier 1 (`pdf`)** | `verify.bat --tier pdf` | ~4s | 电子版 PDF 原生文本层逐格/合并单元格回归 + `--doc` 整页转 `.docx` OOXML 结构与 XML 1.0 合法性门禁 |
| **Tier 2 (`golden`，默认)** | `verify.bat` | ~40s | `fast` + `pdf` + 锁定核心 6 模型参数的确定性 OCR 逐格 & 合并区域回归门禁 |
| **Tier 3 (`dl`)** | `verify.bat --tier dl` | ~90s | 默认 `auto` + 全量扩展深度学习模型（SLANeXt / DocLayoutV4 / UVDoc / LaMa 等）TEDS 结构与文本门禁 |
| **Tier 3 (`bench`)** | `verify.bat --tier bench --suite complex80` | 按集 | 指定基准集评测（可选 `complex80`、`ext12`、`watermark`、`multiscale`、`shangmi`、`edge`） |
| **Tier 4 (`release`)** | `verify.bat --tier release` | ~45s | `fast` + `golden` + 发布目录 PE64 / `/DELAYLOAD` / 传递 DLL 依赖闭包校验 |

## 基线维护准则

1. **为什么 `golden_manifest.json` 要显式锁定 `core` 参数？**
   CLI 默认在 `models/` 下检测到可选扩展模型（如 `SLANeXt`、`PP-DocLayoutV4`、`WatermarkDet_YOLO11`、`LaMa`）时会自动挂载。`core` Profile 显式传入 `--no-dl --no-slanext --no-layout --no-doc-ori`，确保无论开发机下载了 6 个还是 28 个模型，Golden 逐格对比都 100% 确定可复现；全量扩展模型则由 `--tier dl` 独立验证。
2. **新增或更新 Golden 样例**：
   - 公开无脱敏风险的样例放入 `verify/golden/public/`，含敏感数据的样例放入 `verify/golden/private/`。
   - 若参考 `.xlsx` 使用非默认参数生成（如 `--enhance-watermark`、`--pdf-password`），必须同步登记到 `verify/golden_manifest.json` 的 `sample_overrides`。
   - 未经用户明确同意，**严禁为了消除回归报错而重刷参考 `.xlsx` 或往 `known_diffs` 中塞入新豁免项**。
