# `verify/` — 验证语料与真实世界防退化基准目录

本目录采用**三层隔离结构**（`golden/` 严格逐格回归门禁、`benchmarks/` 泛化与超长表评测、`triage/` 待攻克缺陷复现样本），整合了来自 **吾爱破解 85 页反馈帖（`tid=2141336`）**、**GitHub Issues（`#1`~`#10`）** 以及项目历史真实业务样本，由根目录 `verify.bat`（即 `python tools/verify.py`）统一驱动。

所有测试实际产物统一输出到 `out/verify/`，**严禁在任何测试流程中覆盖 `verify/` 下的参考 `.xlsx` 基线**。

## 目录层次

```text
verify/
├── README.md                     # 本说明文档
├── golden_manifest.json          # 声明式 Golden 回归清单（双 Profile 参数绑定、逐样本溯源 provenance、已知单字容差）
├── realworld_manifest.json       # 超长滚动表（1:12 长图 / 水印万像素长表）与已知局限样本防退化清单
├── golden/                       # [Tier 1 & Tier 2] 逐单元格文本 + 合并区域（rowspan/colspan）严格回归门禁
│   ├── public/                   # 随仓库提交的公开 Golden 语料（11 组真实图片 + 人工逐格核验 .xlsx）
│   └── private/                  # [gitignored] 本地私有 Golden 语料（电子网银 PDF + Issue #7 + 无线详单 + 车间排产表）
├── benchmarks/                   # [Tier 3] 大规模准确率、超长滚动表、抗水印与泛化压力评测集
│   ├── realworld_long/           # 随仓库提交：52pojie 386# 文成县国土调查 844x10130 超长表 + 官方 HTML 精确真值 .xlsx
│   ├── 复杂表格80/               # 随仓库提交：24 类 × 5 张复杂表格公开基准（120 组）
│   ├── 复杂表格_扩展12类/        # 随仓库提交：追加 12 类复杂场景公开基准（25~36 类）
│   ├── watermark_test/           # [gitignored] 28 组水印检测与清理基准（26 阳性 + 2 阴性对照 + ground_truth）
│   └── private/                  # [gitignored] 本地私有评测集（shangmi Issue #4 万像素水印长表 / holdout_* / docx_suite）
└── triage/                       # [gitignored] 已建档的开放边界问题复现区（如 52pojie 837# 旋转扫描 A3 稀疏空打卡表）
```

## 真实用户反馈样本覆盖矩阵（Golden + Real-World）

### 1. Golden 严格逐格与合并区域门禁（`verify/golden/`，共 17 组活跃对）

| 语料分库 | 样本名 | 来源溯源 | 规格 / 形态 | 重点守护的历史退化风险 |
| --- | --- | --- | --- | --- |
| `public` | `Clipboard_20261206_145958.png` | 早期真实剪贴板基线 | 有线密集数值表 | 多列数值对齐与表头合并 |
| `public` | `Clipboard_20261206_150103.png` | 早期真实剪贴板基线 | 紧凑表格裁切图 | 外框贴边漏行与文本截断 |
| `public` | `Clipboard_20261206_155229.png` | 早期真实剪贴板基线 | 多行跨列合并表 | `rowspan` / `colspan` 重建漂移 |
| `public` | `Clipboard_20261206_204203.png` | 早期真实剪贴板基线 | 跨列货币表头 | 幽灵尾列生成与金额列误拆 |
| `public` | `四个一体化_考评表.png` | GitHub Issue #2 (`backdreamliu`) | `2904x3902` 滚动长截图 | 大表尾列丢失与半透明页码章（`第1页`）干扰 |
| `public` | `测试图.png` | 52pojie 194# (`winshaw` 蓝奏云) | 38 行行政多级合并表 | 多级纵向跨行合并错位 |
| `public` | `52pj_373_emotion_appraisal.webp` | 52pojie 373# (`虞美人草`) | `1055x704` WebP，`7x2` | WIC WebP 解码退化、单元格内多行折行长段落误拆成 18 行 |
| `public` | `52pj_528_highway_inspection.png` | 52pojie 528# (`泡菜久坛`) | `792x432` 桩号检测表，`15x6` | 底部斜杠 `/` 被误识为 `1`、带正负号小数与道路桩号对齐 |
| `public` | `52pj_808_exhibition_booth_form.jpg` | 52pojie 185# & 808# (`wuloveyou`) | `1182x242` 蓝底渐变空表单，`4x4` | 首行（`参展企业名称`）整行丢失（`4x4 -> 3x4`）及空格斜线干扰 |
| `public` | `52pj_835_kpi_wide_eval.png` | 52pojie 835# #1 (`Tillagesoft`) | `1835x783` 超宽彩头表，`20x45`（72 处合并） | 45 列 8 层嵌套表头合并（尤其 `AF-AK` 第 32~37 列）及黄/青/绿底框线丢失 |
| `public` | `52pj_835_tax_form_a.png` | 52pojie 835# #2 (`Tillagesoft`) | `1189x843` 个税申报 A 表，`13x23`（19 处合并） | `B-I` 列标题串列、23 列竖排窄表头合并与带 Word 编辑标记表格结构稳定性 |
| `private` | `bank_statement_simple_online_1p.pdf` | 本地电子网银流水 | 单页原生文本层 PDF | PDFium 原生文本层坐标聚类退化 |
| `private` | `bank_statement_complex_online_6m_encrypted.pdf` | 本地加密多页流水 | RC4 加密 3 页电子 PDF | PDF 密码解密、跨页续表合并与重复表头去重 |
| `private` | `issue7_colored_header_table.png` | GitHub Issue #7 #1 (`backdreamliu`) | `1537x669` 深蓝反白表头 | 深色底白字表头整行漏检与列边界错位 |
| `private` | `issue7_dotted_grid_merged.png` | GitHub Issue #7 #2 (`backdreamliu`) | `1083x1150` 虚线框跨行表 | 浅色虚线网格断裂与纵向合并丢失 |
| `private` | `52pj_539_telecom_call_log.jpg` | 52pojie 407# & 539# (`fysxq`) | `1169x827` 无线通话详单，`33x12` | 纯无线表左起「序号」与「手机号」粘连同格、12 列横向串位及红章干扰 |
| `private` | `52pj_836_assembly_plan_1206.png` | 52pojie 836# (`123help`) | `1570x558` 高饱和黄底排产表，`17x18` | 高饱和黄色填充区 BGR 色度框线断裂与 18 列工业编号对齐 |

### 2. 超长滚动表与开放边界样本门禁（`verify/realworld_manifest.json`）

| 样本 ID | 路径 | 来源 | 状态与守护策略 |
| --- | --- | --- | --- |
| `52pj_386_wencheng_land_survey` | `verify/benchmarks/realworld_long/` | 52pojie 386# (`whitetiger28`，文成县政府网《国土变更调查工作分类》) | **公开提交**：`844x10130`（1:12 纵横比）5 段拼接长图 + **官方网页 HTML DOM 解析的 92 行精确真值 `.xlsx`**；守住行数/列数/合并数、首尾锚点编码与 Loose / S-TEDS 下限 |
| `gh_issue4_shangmi_provincial` | `verify/benchmarks/private/shangmi/` | GitHub Issue #4 (`backdreamliu`) | **私有本地**：`1657x11857` 带水印长滚动表（曾退化为 `12x2`），配合人工真值 `.xlsx` 守住 `--enhance-watermark` 下 `S-TEDS >= 90%` |
| `gh_issue4_shangmi_head_office` | `verify/benchmarks/private/shangmi/` | GitHub Issue #4 同批长表 | **私有本地**：`196x14` 超长带水印汇总表，守住 `rows >= 185` 与 `Loose >= 90%` |
| `52pj_837_a3_habit_tracker` | `verify/triage/a3_56379996/` | 52pojie 837# (`花生牛奶饮料`) | **已知局限跟踪**：90° 旋转扫描版 A3 稀疏打卡表（1,488 个无文字 3mm 空方格），配齐真实 `51x34` 真值 `a3_test.xlsx`，守住零崩溃、方向回正与关键表头锚点不退化 |

## 快速命令速查

在仓库根目录直接运行 `verify.bat` 或 `python tools/verify.py`：

| 层级 | 命令 | 耗时 | 覆盖内容 |
| --- | --- | --- | --- |
| **Tier 0 (`fast`)** | `verify.bat --tier fast` | ~5s | 版本/模型清单一致性 + Golden/RealWorld 清单校验 + 根目录整洁度 + C++17 核心单测（`/W4 /WX`） |
| **Tier 1 (`pdf`)** | `verify.bat --tier pdf` | ~10s | 电子版 PDF 原生文本层逐格/合并单元格回归 + `--doc` 整页转 `.docx` OOXML 合法性门禁 |
| **Tier 2 (`golden`，默认)** | `verify.bat` | ~75s（增量 `--incremental` ~15s） | `fast` + `pdf` + **17 组真实反馈 Golden 语料**锁定核心 6 模型确定性逐格 & 合并区域回归门禁 |
| **Tier 2+ (`realworld`)** | `verify.bat --tier realworld` | ~4min | `fast` + `golden` + 超长滚动表（386# 国土分类 + Issue #4 万像素水印表）与 837# A3 稀疏表防退化门禁 |
| **Tier 3 (`dl`)** | `verify.bat --tier dl` | ~3min | 默认 `auto` + 全量扩展深度学习模型（SLANeXt / DocLayoutV4 / UVDoc / LaMa 等）TEDS 结构与文本门禁 |
| **Tier 3 (`bench`)** | `verify.bat --tier bench --suite <name>` | 按集 | 指定基准集评测（可选 `complex80`、`ext12`、`realworld_long`、`watermark`、`multiscale`、`shangmi`、`edge`） |
| **Tier 4 (`release`)** | `verify.bat --tier release` | ~80s | `fast` + `golden` + 发布目录 PE64 / `/DELAYLOAD` / 传递 DLL 依赖闭包校验 |

## 基线维护准则

1. **真值优先 + 已知单字容差显式登记**：
   `verify/golden/` 中的 `.xlsx` 必须代表**人工逐格核验的真实表格内容与合并结构**（绝不把 OCR 错别字当成真值固化进 `.xlsx`）。对于当前 OCR 模型已存在且尚未修复的个别单字偏差（如低分黄底斜杠 `/` 误识、窄列单个字符粘连），统一在 `verify/golden_manifest.json` 的 `known_diffs` / `known_merge_diffs` 中逐格精确登记——这样一旦后续模型改进修复了该单字，测试会**自动无感通过**；而一旦任何已正确单元格退化或已知偏差恶化为其他错误值，测试会**立即拦截报错**。
2. **为什么 `golden_manifest.json` 要显式锁定 `core` 参数？**
   CLI 默认在 `models/` 下检测到可选扩展模型时会自动挂载。`core` Profile 显式传入 `--no-dl --no-slanext --no-layout --no-doc-ori`，确保无论开发机安装了 6 个还是 28 个模型，Golden 逐格对比都 100% 确定可复现；全量扩展模型则由 `--tier dl` 独立验证。
3. **严禁篡改基线掩盖退化**：
   未经用户明确同意，**严禁为了消除回归报错而重刷参考 `.xlsx` 或往 `known_diffs` / `realworld_manifest.json` 中塞入新豁免项或调低阈值**。
