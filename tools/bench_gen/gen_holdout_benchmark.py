"""Multi-engine randomized hold-out benchmark generator for Snap2Excel-PP.

Generates a diverse, non-templated hold-out corpus under verify/private/holdout_synth/
using THREE distinct rendering engines so generalization is tested across engines,
fonts, layouts, and physical degradations rather than a single PIL template:

  1. Chrome Headless HTML/CSS -> PDF -> PyMuPDF rasterization (real browser CSS layout)
  2. ReportLab vector PDF -> PyMuPDF rasterization (authentic print/report typesetting)
  3. PIL + OpenCV physical degradation (varied fonts, perspective warp, uneven shadow,
     JPEG compression, Gaussian blur, translucent watermarks / stamps)

Usage:
    python tools/gen_holdout_benchmark.py [--per-cat 15] [--seed 20261212]
"""
import argparse
import html as html_mod
import io
import math
import pathlib
import random
import subprocess
import sys
import tempfile

import cv2
import fitz
import numpy as np
import openpyxl
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors as rl_colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "verify" / "benchmarks" / "private" / "holdout_synth"
CHROME_EXE = pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

FONT_DIR = pathlib.Path(r"C:\Windows\Fonts")
CN_PIL_FONTS = [
    str(FONT_DIR / p) for p in (
        "msyh.ttc", "msyhbd.ttc", "NotoSansSC-VF.ttf", "NotoSerifSC-VF.ttf",
        "hyswlongfangsong.ttf", "simsun.ttc",
    ) if (FONT_DIR / p).exists()
]
CN_CSS_FAMILIES = [
    "'Microsoft YaHei', sans-serif",
    "'Noto Sans SC', 'Microsoft YaHei', sans-serif",
    "'Noto Serif SC', 'SimSun', serif",
    "'SimSun', 'Songti SC', serif",
    "'Arial', 'Microsoft YaHei', sans-serif",
    "'Calibri', 'Microsoft YaHei', sans-serif",
]

# Register ReportLab TrueType Chinese fonts
RL_FONTS = []
for fname, fpath, sub_idx in [
    ("RL_NotoSans", FONT_DIR / "NotoSansSC-VF.ttf", None),
    ("RL_NotoSerif", FONT_DIR / "NotoSerifSC-VF.ttf", None),
    ("RL_FangSong", FONT_DIR / "hyswlongfangsong.ttf", None),
    ("RL_MSYH", FONT_DIR / "msyh.ttc", 0),
]:
    if fpath.exists():
        try:
            if sub_idx is not None:
                pdfmetrics.registerFont(TTFont(fname, str(fpath), subfontIndex=sub_idx))
            else:
                pdfmetrics.registerFont(TTFont(fname, str(fpath)))
            RL_FONTS.append(fname)
        except Exception:
            pass
if not RL_FONTS:
    RL_FONTS = ["Helvetica"]

# Diverse Chinese/bilingual vocabularies (disjoint from existing public dev tables)
DEPTS = ["华东研发中心", "西南交付部", "数据平台组", "智能制造事业部", "供应链金融部",
         "云原生架构组", "质量保障中心", "海外业务一部", "政企解决方案部", "风控算法组"]
PRODUCTS = ["工业视觉相机 A200", "边缘推理盒 X8", "高精度激光雷达 L4", "伺服驱动器 S12",
            "智能网关 G50", "温湿度传感节点 T9", "PLC 控制器 M6", "电池管理模块 B3",
            "光纤交换机 F24", "固态继电器 R18", "工业平板 P15", "无线数传电台 W7"]
CITIES = ["苏州", "成都", "杭州", "深圳", "合肥", "武汉", "南京", "青岛", "西安", "宁波"]
NAMES = ["林致远", "周婉清", "陈默然", "许嘉禾", "沈书瑶", "顾明哲", "陆景行", "唐知微",
         "宋清晏", "谢安宁", "梁怀瑾", "韩知远", "范思齐", "魏明朗", "曹嘉树"]
STATUSES = ["已完成", "审批中", "待复核", "已驳回", "延期预警", "正常推进"]
CLAUSES = [
    "乙方应在收到书面验收通知后五个工作日内完成现场联调并提交完整测试报告，逾期按日万分之三计违约金。",
    "本合同项下所有源代码及衍生技术文档之知识产权均归甲方独占所有，未经许可不得向第三方披露。",
    "如因不可抗力导致交付延迟超过十五日，双方应以书面形式协商顺延工期或按实结算已完成里程碑。",
    "质保期内出现非人为硬件故障，乙方须在二十四小时内响应并于七十二小时内提供备机替换服务。",
    "付款条件为合同签订后预付百分之三十，初验合格付百分之五十，终验满一年无遗留缺陷付清尾款。",
    "双方对在履约过程中获知的商业秘密及客户数据承担严格保密义务，保密期限自合同终止后延续三年。",
]
ACADEMIC_METRICS = ["ResNet-50", "ConvNeXt-T", "Swin-S", "ViT-B/16", "DeiT-III",
                    "Eva-02", "InternImage", "MambaOut", "MobileNetV4", "RepViT-M2"]
DATASETS = ["ImageNet-1K", "COCO val", "ADE20K", "DocVQA", "PubTabNet", "WTW-Test"]


def save_xlsx(path, grid, merges=None):
    wb = openpyxl.Workbook()
    ws = wb.active
    for r_idx, row in enumerate(grid, 1):
        for c_idx, val in enumerate(row, 1):
            if val is not None and val != "":
                ws.cell(r_idx, c_idx, val)
    for r1, c1, r2, c2 in (merges or []):
        ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def crop_whitespace(im, bg_color=(255, 255, 255), pad=18, tol=14):
    arr = np.asarray(im.convert("RGB"))
    bg = np.array(bg_color, dtype=np.int16)
    diff = np.abs(arr.astype(np.int16) - bg).max(axis=2)
    mask = diff > tol
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return im
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
    y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
    return im.crop((x0, y0, x1, y1))


def grid_to_html_table(grid, merges=None, header_rows=1, table_class="", cell_html_fn=None):
    merges = merges or []
    span_map = {}
    covered = set()
    for r1, c1, r2, c2 in merges:
        span_map[(r1 - 1, c1 - 1)] = (r2 - r1 + 1, c2 - c1 + 1)
        for r in range(r1 - 1, r2):
            for c in range(c1 - 1, c2):
                if (r, c) != (r1 - 1, c1 - 1):
                    covered.add((r, c))

    parts = [f'<table class="{table_class}">']
    for r_idx, row in enumerate(grid):
        parts.append("<tr>")
        tag = "th" if r_idx < header_rows else "td"
        for c_idx, val in enumerate(row):
            if (r_idx, c_idx) in covered:
                continue
            rs, cs = span_map.get((r_idx, c_idx), (1, 1))
            attrs = ""
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            if cs > 1:
                attrs += f' colspan="{cs}"'
            txt = "" if val is None else str(val)
            inner = cell_html_fn(r_idx, c_idx, txt) if cell_html_fn else html_mod.escape(txt).replace("\n", "<br>")
            parts.append(f"<{tag}{attrs}>{inner}</{tag}>")
        parts.append("</tr>")
    parts.append("</table>")
    return "\n".join(parts)


def render_html_batch_chrome(items, page_w_in=14.0, page_h_in=11.0):
    """Render a list of (html_body, css, dpi, bg_rgb) via ONE Chrome headless --print-to-pdf call."""
    if not items:
        return []
    blocks = []
    for idx, (body_html, css, _dpi, bg_rgb) in enumerate(items):
        bg_hex = "#{:02x}{:02x}{:02x}".format(*bg_rgb)
        blocks.append(f'<div class="page-wrap" id="p{idx}" style="background:{bg_hex};"><style>#p{idx} {{ {css} }}</style>{body_html}</div>')

    full_html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
@page {{ size: {page_w_in}in {page_h_in}in; margin: 0; }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
html, body {{ margin: 0; padding: 0; }}
.page-wrap {{ width: {page_w_in}in; height: {page_h_in}in; padding: 28px; page-break-after: always; overflow: hidden; }}
.page-wrap:last-child {{ page-break-after: auto; }}
table {{ border-collapse: collapse; }}
</style>
</head>
<body>
{''.join(blocks)}
</body>
</html>"""

    with tempfile.TemporaryDirectory() as td:
        html_p = pathlib.Path(td) / "batch.html"
        pdf_p = pathlib.Path(td) / "batch.pdf"
        html_p.write_text(full_html, encoding="utf-8")
        cmd = [
            str(CHROME_EXE),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--run-all-compositor-stages-before-draw",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_p}",
            html_p.as_uri(),
        ]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        if rc != 0 or not pdf_p.exists():
            raise RuntimeError(f"Chrome headless PDF failed (rc={rc})")

        doc = fitz.open(str(pdf_p))
        images = []
        for idx, (_body, _css, dpi, bg_rgb) in enumerate(items):
            if idx >= len(doc):
                break
            pix = doc[idx].get_pixmap(dpi=dpi, alpha=False)
            im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(crop_whitespace(im, bg_color=bg_rgb, pad=20))
        doc.close()
        return images


def render_reportlab_pdf(grid, merges, rng, style_mode="full", dpi=160):
    """Render a table using ReportLab vector PDF and rasterize with PyMuPDF."""
    font_name = rng.choice(RL_FONTS)
    font_size = rng.choice([8.5, 9, 9.5, 10, 10.5])
    nrows = len(grid)
    ncols = len(grid[0])

    p_style = ParagraphStyle(
        "cell",
        fontName=font_name,
        fontSize=font_size,
        leading=font_size * 1.35,
        textColor=rl_colors.HexColor("#1a1a1a"),
    )
    h_style = ParagraphStyle(
        "hdr",
        fontName=font_name,
        fontSize=font_size,
        leading=font_size * 1.35,
        textColor=rl_colors.HexColor("#111111"),
    )

    covered = set()
    for r1, c1, r2, c2 in (merges or []):
        for r in range(r1 - 1, r2):
            for c in range(c1 - 1, c2):
                if (r, c) != (r1 - 1, c1 - 1):
                    covered.add((r, c))

    data = []
    for r_idx, row in enumerate(grid):
        r_out = []
        for c_idx, val in enumerate(row):
            if (r_idx, c_idx) in covered:
                r_out.append("")
            else:
                txt = html_mod.escape("" if val is None else str(val)).replace("\n", "<br/>")
                r_out.append(Paragraph(txt, h_style if r_idx == 0 else p_style))
        data.append(r_out)

    pagesize = landscape(A4) if ncols >= 7 else A4
    avail_w = pagesize[0] - 48
    col_w = [avail_w / ncols] * ncols
    # Adjust width slightly by max text length per column
    lens = [max(4, max(len(str(grid[r][c] or "")) for r in range(nrows))) for c in range(ncols)]
    tot_l = sum(lens)
    col_w = [max(36, avail_w * (l / tot_l)) for l in lens]
    scale = avail_w / sum(col_w)
    col_w = [w * scale for w in col_w]

    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), rng.randint(4, 7)),
        ("RIGHTPADDING", (0, 0), (-1, -1), rng.randint(4, 7)),
        ("TOPPADDING", (0, 0), (-1, -1), rng.randint(4, 6)),
        ("BOTTOMPADDING", (0, 0), (-1, -1), rng.randint(4, 6)),
    ]
    if style_mode == "full":
        hdr_hex = rng.choice(["#e8eef5", "#f0f4f8", "#e6f2ec", "#f5efe6"])
        line_hex = rng.choice(["#555555", "#777777", "#999999"])
        cmds += [
            ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor(hdr_hex)),
            ("GRID", (0, 0), (-1, -1), rng.choice([0.5, 0.75, 1.0]), rl_colors.HexColor(line_hex)),
        ]
    elif style_mode == "three_line":
        cmds += [
            ("LINEABOVE", (0, 0), (-1, 0), 1.4, rl_colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, rl_colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 1.4, rl_colors.black),
        ]
    elif style_mode == "wireless":
        cmds += [
            ("LINEBELOW", (0, 0), (-1, 0), 0.6, rl_colors.HexColor("#cccccc")),
        ]
    elif style_mode == "zebra":
        hdr_hex = rng.choice(["#2c5282", "#2b6cb0", "#2f855a", "#4a5568"])
        z_hex = rng.choice(["#f7fafc", "#edf2f7", "#f0fff4"])
        cmds += [
            ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor(hdr_hex)),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, rl_colors.HexColor("#cbd5e0")),
        ]
        for r in range(1, nrows):
            if r % 2 == 0:
                cmds.append(("BACKGROUND", (0, r), (-1, r), rl_colors.HexColor(z_hex)))
        # White header text
        for c_idx in range(ncols):
            if (0, c_idx) not in covered:
                txt = html_mod.escape("" if grid[0][c_idx] is None else str(grid[0][c_idx]))
                ws_style = ParagraphStyle("wh", parent=h_style, textColor=rl_colors.white)
                data[0][c_idx] = Paragraph(txt, ws_style)

    for r1, c1, r2, c2 in (merges or []):
        cmds.append(("SPAN", (c1 - 1, r1 - 1), (c2 - 1, r2 - 1)))

    with tempfile.TemporaryDirectory() as td:
        pdf_p = pathlib.Path(td) / "rl.pdf"
        doc = SimpleDocTemplate(str(pdf_p), pagesize=pagesize,
                                leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24)
        tbl = Table(data, colWidths=col_w)
        tbl.setStyle(TableStyle(cmds))
        doc.build([tbl])

        fdoc = fitz.open(str(pdf_p))
        pix = fdoc[0].get_pixmap(dpi=dpi, alpha=False)
        im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        fdoc.close()
        return crop_whitespace(im, bg_color=(255, 255, 255), pad=18)


def degrade_phone_photo(im, rng):
    """Apply realistic perspective warp, uneven lighting shadow, and mild blur."""
    arr = np.asarray(im.convert("RGB")).copy()
    h, w = arr.shape[:2]
    # Add outer paper margin
    pad = rng.randint(24, 48)
    bg_val = rng.randint(220, 245)
    canvas = np.full((h + 2 * pad, w + 2 * pad, 3), bg_val, dtype=np.uint8)
    canvas[pad:pad + h, pad:pad + w] = arr
    ch, cw = canvas.shape[:2]

    # Mild perspective warp (2-4% corner jitter)
    jx, jy = cw * rng.uniform(0.015, 0.035), ch * rng.uniform(0.015, 0.035)
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    dst = np.float32([
        [rng.uniform(0, jx), rng.uniform(0, jy)],
        [cw - rng.uniform(0, jx), rng.uniform(0, jy)],
        [cw - rng.uniform(0, jx), ch - rng.uniform(0, jy)],
        [rng.uniform(0, jx), ch - rng.uniform(0, jy)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(canvas, M, (cw, ch), borderValue=(bg_val - 20,) * 3)

    # Uneven directional shadow gradient
    yy, xx = np.mgrid[0:ch, 0:cw]
    angle = rng.uniform(0, 2 * math.pi)
    grad = (xx / cw) * math.cos(angle) + (yy / ch) * math.sin(angle)
    grad = (grad - grad.min()) / max(1e-6, grad.max() - grad.min())
    shade = 1.0 - rng.uniform(0.18, 0.36) * grad
    warped = np.clip(warped.astype(np.float32) * shade[:, :, None], 0, 255).astype(np.uint8)

    # Mild blur + noise + JPEG
    if rng.random() < 0.7:
        warped = cv2.GaussianBlur(warped, (3, 3), rng.uniform(0.4, 0.9))
    noise = np.random.default_rng(rng.randint(0, 99999)).normal(0, rng.uniform(2.0, 5.5), warped.shape)
    warped = np.clip(warped.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(warped).save(buf, format="JPEG", quality=rng.randint(50, 75))
    return Image.open(buf).convert("RGB")


def degrade_wechat_watermark(im, rng):
    """Apply WeChat-style downscale/JPEG compression and/or translucent watermark/stamp."""
    out = im.convert("RGB")
    if rng.random() < 0.75:
        # Translucent diagonal watermark
        overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        w, h = out.size
        f_path = CN_PIL_FONTS[0] if CN_PIL_FONTS else None
        font = ImageFont.truetype(f_path, rng.randint(24, 38)) if f_path else ImageFont.load_default()
        wm_txt = rng.choice(["内部资料 严禁外传", "机密文件 仅供审阅", "DRAFT 2026-Q4", "财务复核专用"])
        alpha = rng.randint(28, 55)
        for y in range(-h // 4, h + h // 4, rng.randint(130, 190)):
            for x in range(-w // 4, w + w // 4, rng.randint(240, 320)):
                d.text((x, y), wm_txt, fill=(130, 130, 150, alpha), font=font)
        overlay = overlay.rotate(rng.uniform(-25, 25), expand=False)
        out = Image.alpha_composite(out.convert("RGBA"), overlay).convert("RGB")

    # Slight downscale + JPEG compression
    scale = rng.uniform(0.72, 0.90)
    nw, nh = max(320, int(out.width * scale)), max(160, int(out.height * scale))
    out = out.resize((nw, nh), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(32, 58))
    return Image.open(buf).convert("RGB")


# ----------------- Table Data Generators (12 Categories) -----------------

def gen_merged_multilevel(rng):
    nrows_data = rng.randint(5, 9)
    grid = [
        ["区域", "部门", "Q1 业绩", None, "Q2 业绩", None, "合计(万)"],
        [None, None, "目标", "实际", "目标", "实际", None],
    ]
    merges = [(1, 1, 2, 1), (1, 2, 2, 2), (1, 3, 1, 4), (1, 5, 1, 6), (1, 7, 2, 7)]
    regions = rng.sample(CITIES, 3)
    row_idx = 3
    for reg in regions:
        cnt = rng.randint(2, 3)
        start_r = row_idx
        for k in range(cnt):
            dept = rng.choice(DEPTS)
            t1, a1 = rng.randint(80, 300), rng.randint(70, 320)
            t2, a2 = rng.randint(80, 300), rng.randint(70, 320)
            grid.append([reg if k == 0 else None, dept, str(t1), str(a1), str(t2), str(a2), f"{a1 + a2:.1f}"])
            row_idx += 1
        if cnt > 1:
            merges.append((start_r, 1, row_idx - 1, 1))
    return grid, merges, 2


def gen_three_line_academic(rng):
    ncols = rng.choice([5, 6, 7])
    headers = ["Model", "Params(M)", "FLOPs(G)", "Top-1(%)", "Top-5(%)", "mIoU(%)", "FPS"][:ncols]
    grid = [headers]
    models = rng.sample(ACADEMIC_METRICS, rng.randint(5, 9))
    for m in models:
        row = [
            m,
            f"{rng.uniform(8.2, 88.5):.1f}",
            f"{rng.uniform(1.4, 18.9):.2f}",
            f"{rng.uniform(76.0, 86.5):.2f}±{rng.uniform(0.05, 0.35):.2f}",
            f"{rng.uniform(92.5, 98.2):.2f}",
            f"{rng.uniform(42.0, 54.8):.1f}",
            f"{rng.randint(45, 420)}",
        ][:ncols]
        grid.append(row)
    return grid, [], 1


def gen_wireless_space(rng):
    nrows = rng.randint(6, 11)
    grid = [["单据号", "日期", "项目名称", "城市", "负责人", "金额(元)"]]
    for i in range(nrows):
        grid.append([
            f"INV-{rng.randint(202601, 202612)}-{i + 1:03d}",
            f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            rng.choice(PRODUCTS),
            rng.choice(CITIES),
            rng.choice(NAMES),
            f"{rng.uniform(1200, 98000):,.2f}",
        ])
    return grid, [], 1


def gen_dense_wide(rng):
    ncols = rng.randint(9, 12)
    nrows = rng.randint(7, 12)
    headers = ["编号", "物料名称"] + [f"{m}月" for m in range(1, ncols - 2)] + ["年度合计"]
    grid = [headers]
    for i in range(nrows):
        vals = [rng.randint(10, 999) for _ in range(ncols - 3)]
        row = [f"M{100 + i}", rng.choice(PRODUCTS)] + [str(v) for v in vals] + [str(sum(vals))]
        grid.append(row)
    return grid, [], 1


def gen_dark_ui(rng):
    nrows = rng.randint(6, 10)
    grid = [["节点ID", "区域", "CPU%", "内存%", "延迟(ms)", "状态", "负责人"]]
    for i in range(nrows):
        grid.append([
            f"srv-{rng.choice(['sh', 'sz', 'cd', 'hz'])}-{i + 1:02d}",
            rng.choice(CITIES),
            f"{rng.uniform(12, 92):.1f}%",
            f"{rng.uniform(25, 88):.1f}%",
            f"{rng.uniform(4.2, 68.5):.1f}",
            rng.choice(STATUSES),
            rng.choice(NAMES),
        ])
    return grid, [], 1


def gen_zebra_color(rng):
    nrows = rng.randint(6, 10)
    grid = [["序号", "部门", "季度预算(万)", "已执行(万)", "执行率", "状态"]]
    for i in range(1, nrows + 1):
        b = rng.randint(50, 500)
        u = rng.randint(20, b)
        grid.append([str(i), rng.choice(DEPTS), f"{b:.1f}", f"{u:.1f}", f"{100 * u / b:.1f}%", rng.choice(STATUSES)])
    return grid, [], 1


def gen_kv_form(rng):
    name = rng.choice(NAMES)
    dept = rng.choice(DEPTS)
    city = rng.choice(CITIES)
    prod = rng.choice(PRODUCTS)
    amt = f"{rng.uniform(5000, 180000):,.2f}"
    grid = [
        ["设备采购审批单", None, None, None],
        ["申请人", name, "申请部门", dept],
        ["所在城市", city, "申请日期", f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"],
        ["采购物品", prod, "预计金额(元)", amt],
        ["采购事由", rng.choice(CLAUSES)[:38], None, None],
        ["部门意见", "同意采购，请按预算执行", "审批状态", rng.choice(STATUSES)],
    ]
    merges = [(1, 1, 1, 4), (5, 2, 5, 4)]
    return grid, merges, 1


def gen_long_paragraph(rng):
    nrows = rng.randint(4, 6)
    grid = [["条款编号", "条款主题", "约定内容", "责任方"]]
    topics = ["验收标准", "知识产权", "不可抗力", "售后服务", "付款节点", "保密约定"]
    for i in range(nrows):
        grid.append([
            f"第{i + 1}条",
            topics[i % len(topics)],
            CLAUSES[(i + rng.randint(0, 5)) % len(CLAUSES)],
            rng.choice(["甲方", "乙方", "双方"]),
        ])
    return grid, [], 1


def gen_rich_checkbox(rng):
    nrows = rng.randint(6, 9)
    days = ["周一", "周二", "周三", "周四", "周五"]
    grid = [["姓名", "部门"] + days + ["状态"]]
    for _ in range(nrows):
        marks = [rng.choice(["✓", "✓", "✓", "×", ""]) for _ in days]
        grid.append([rng.choice(NAMES), rng.choice(DEPTS)] + marks + [rng.choice(STATUSES)])
    return grid, [], 1


def gen_browser_chrome(rng):
    nrows = rng.randint(5, 8)
    grid = [["工单号", "产品型号", "客户城市", "处理人", "耗时(h)", "状态"]]
    for i in range(nrows):
        grid.append([
            f"TK-2026-{rng.randint(1000, 9999)}",
            rng.choice(PRODUCTS),
            rng.choice(CITIES),
            rng.choice(NAMES),
            f"{rng.uniform(0.5, 24.0):.1f}",
            rng.choice(STATUSES),
        ])
    return grid, [], 1


# ----------------- CSS Templates for Chrome Engine -----------------

def build_chrome_spec(cat, grid, merges, header_rows, rng):
    fam = rng.choice(CN_CSS_FAMILIES)
    fsize = rng.choice([12, 13, 14, 15])
    pad_v, pad_h = rng.randint(5, 9), rng.randint(7, 13)
    bg_rgb = (255, 255, 255)
    body_prefix = ""
    body_suffix = ""
    cell_fn = None

    if cat == "05_dark_mode_ui":
        bg_rgb = rng.choice([(18, 20, 26), (24, 28, 36), (15, 23, 42)])
        hdr_bg = rng.choice(["#1e293b", "#263042", "#27272a"])
        bdr = rng.choice(["#334155", "#3f3f46", "#475569"])
        fg = rng.choice(["#e2e8f0", "#f1f5f9", "#e5e7eb"])
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:{fg};"
            f"table {{ width:auto; border-collapse:collapse; }}"
            f"th, td {{ border:1px solid {bdr}; padding:{pad_v}px {pad_h}px; text-align:left; white-space:nowrap; }}"
            f"th {{ background:{hdr_bg}; font-weight:600; color:#ffffff; }}"
        )
    elif cat == "02_three_line_academic":
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:#111;"
            f"table {{ border-top:2px solid #000; border-bottom:2px solid #000; }}"
            f"th {{ border-bottom:1px solid #000; padding:{pad_v}px {pad_h}px; font-weight:700; text-align:center; }}"
            f"td {{ padding:{pad_v}px {pad_h}px; text-align:center; }}"
        )
    elif cat == "03_wireless_space_aligned":
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:#1f2937;"
            f"th {{ padding:{pad_v}px {pad_h + 6}px; font-weight:700; text-align:left; border-bottom:1px solid #d1d5db; }}"
            f"td {{ padding:{pad_v}px {pad_h + 6}px; text-align:left; white-space:nowrap; }}"
        )
    elif cat == "06_zebra_color_header":
        hdr_bg = rng.choice(["#1d4ed8", "#0f766e", "#374151", "#dbeafe", "#fef3c7"])
        hdr_fg = "#ffffff" if hdr_bg in ("#1d4ed8", "#0f766e", "#374151") else "#111827"
        z_bg = rng.choice(["#f3f4f6", "#eff6ff", "#ecfdf5", "#fffbeb"])
        bdr = rng.choice(["#d1d5db", "#e5e7eb", "#cbd5e1"])
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:#111827;"
            f"th {{ background:{hdr_bg}; color:{hdr_fg}; padding:{pad_v}px {pad_h}px; border:1px solid {bdr}; }}"
            f"td {{ padding:{pad_v}px {pad_h}px; border:1px solid {bdr}; }}"
            f"tr:nth-child(even) td {{ background:{z_bg}; }}"
        )
    elif cat == "08_long_paragraph_wrap":
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:#1f2937;"
            f"table {{ width:780px; }}"
            f"th, td {{ border:1px solid #9ca3af; padding:{pad_v}px {pad_h}px; vertical-align:top; text-align:left; line-height:1.45; }}"
            f"th {{ background:#f1f5f9; font-weight:700; }}"
            f"td:nth-child(3) {{ width:440px; }}"
        )
    elif cat == "09_rich_ui_checkbox_matrix":
        def badge_fn(r, c, txt):
            if r >= header_rows and c == len(grid[0]) - 1:
                col = {"已完成": "#dcfce7", "审批中": "#dbeafe", "待复核": "#fef9c3",
                       "已驳回": "#fee2e2", "延期预警": "#ffedd5"}.get(txt, "#f3f4f6")
                return f'<span style="background:{col};padding:2px 8px;border-radius:10px;font-size:12px;">{html_mod.escape(txt)}</span>'
            return html_mod.escape(txt)
        cell_fn = badge_fn
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:#1e293b;"
            f"th, td {{ border:1px solid #cbd5e1; padding:{pad_v}px {pad_h}px; text-align:center; white-space:nowrap; }}"
            f"th {{ background:#f8fafc; font-weight:600; }}"
        )
    elif cat == "10_browser_window_chrome":
        body_prefix = (
            '<div style="background:#e5e7eb;padding:8px 14px;border-radius:8px 8px 0 0;font-size:12px;color:#374151;'
            'display:flex;justify-content:space-between;border:1px solid #d1d5db;border-bottom:none;width:760px;">'
            '<span>● ● ● &nbsp; https://ops.internal.local/tickets?page=1</span><span>管理员 | 退出</span></div>'
            '<div style="background:#f9fafb;padding:8px 14px;border-left:1px solid #d1d5db;border-right:1px solid #d1d5db;'
            'font-size:12px;color:#6b7280;width:760px;">首页 / 工单管理 / 本周列表 &nbsp;&nbsp; [导出] [筛选]</div>'
        )
        body_suffix = (
            '<div style="background:#f9fafb;padding:6px 14px;border:1px solid #d1d5db;border-top:none;'
            'font-size:11px;color:#6b7280;width:760px;text-align:right;">共 128 条 &nbsp; &lt; 1 2 3 4 &gt;</div>'
        )
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:#111827;"
            f"table {{ width:760px; }}"
            f"th, td {{ border:1px solid #d1d5db; padding:{pad_v}px {pad_h}px; text-align:left; }}"
            f"th {{ background:#f3f4f6; font-weight:600; }}"
        )
    else:
        bdr = rng.choice(["#6b7280", "#9ca3af", "#4b5563", "#cbd5e1"])
        hbg = rng.choice(["#eef2f7", "#f3f4f6", "#e0f2fe", "#f1f5f9"])
        css = (
            f"font-family:{fam}; font-size:{fsize}px; color:#111827;"
            f"th, td {{ border:1px solid {bdr}; padding:{pad_v}px {pad_h}px; text-align:center; white-space:nowrap; }}"
            f"th {{ background:{hbg}; font-weight:600; }}"
        )

    tbl_html = grid_to_html_table(grid, merges, header_rows=header_rows, cell_html_fn=cell_fn)
    dpi = rng.choice([130, 145, 160, 180])
    return (body_prefix + tbl_html + body_suffix, css, dpi, bg_rgb)


CATEGORIES = [
    ("01_merged_multilevel_header", gen_merged_multilevel, ["chrome", "reportlab"]),
    ("02_three_line_academic", gen_three_line_academic, ["chrome", "reportlab"]),
    ("03_wireless_space_aligned", gen_wireless_space, ["chrome", "reportlab"]),
    ("04_dense_wide_numeric", gen_dense_wide, ["chrome", "reportlab"]),
    ("05_dark_mode_ui", gen_dark_ui, ["chrome"]),
    ("06_zebra_color_header", gen_zebra_color, ["chrome", "reportlab"]),
    ("07_kv_asymmetric_form", gen_kv_form, ["chrome", "reportlab"]),
    ("08_long_paragraph_wrap", gen_long_paragraph, ["chrome", "reportlab"]),
    ("09_rich_ui_checkbox_matrix", gen_rich_checkbox, ["chrome"]),
    ("10_browser_window_chrome", gen_browser_chrome, ["chrome"]),
    ("11_phone_photo_shadow_skew", gen_merged_multilevel, ["chrome", "reportlab"]),
    ("12_wechat_compress_watermark", gen_zebra_color, ["chrome", "reportlab"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-cat", type=int, default=15, help="images per category (12 cats -> 180 default)")
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    chrome_jobs = []  # (cat, seq, stem, grid, merges, spec, degrade_kind)
    rl_count = 0

    for cat, gen_fn, engines in CATEGORIES:
        cdir = OUT_ROOT / cat
        cdir.mkdir(parents=True, exist_ok=True)
        for seq in range(1, args.per_cat + 1):
            grid, merges, hdr_rows = gen_fn(rng)
            engine = engines[(seq - 1) % len(engines)]
            stem = f"{cat}_{seq:02d}"
            degrade_kind = None
            if cat == "11_phone_photo_shadow_skew":
                degrade_kind = "phone"
            elif cat == "12_wechat_compress_watermark":
                degrade_kind = "wechat"

            if engine == "chrome":
                spec = build_chrome_spec(cat, grid, merges, hdr_rows, rng)
                chrome_jobs.append((cat, stem, grid, merges, spec, degrade_kind))
            else:
                rl_mode = "full"
                if cat == "02_three_line_academic":
                    rl_mode = "three_line"
                elif cat == "03_wireless_space_aligned":
                    rl_mode = "wireless"
                elif cat in ("06_zebra_color_header", "12_wechat_compress_watermark"):
                    rl_mode = "zebra"
                im = render_reportlab_pdf(grid, merges, rng, style_mode=rl_mode,
                                          dpi=rng.choice([130, 150, 175, 200]))
                if degrade_kind == "phone":
                    im = degrade_phone_photo(im, rng)
                elif degrade_kind == "wechat":
                    im = degrade_wechat_watermark(im, rng)
                im.save(cdir / f"{stem}.png")
                save_xlsx(cdir / f"{stem}.xlsx", grid, merges)
                rl_count += 1

    print(f"[reportlab] generated {rl_count} tables", flush=True)

    # Render Chrome jobs in batches of 30 pages
    chrome_done = 0
    for start in range(0, len(chrome_jobs), 30):
        batch = chrome_jobs[start:start + 30]
        specs = [j[4] for j in batch]
        imgs = render_html_batch_chrome(specs)
        for (cat, stem, grid, merges, _spec, degrade_kind), im in zip(batch, imgs):
            if degrade_kind == "phone":
                im = degrade_phone_photo(im, rng)
            elif degrade_kind == "wechat":
                im = degrade_wechat_watermark(im, rng)
            cdir = OUT_ROOT / cat
            im.save(cdir / f"{stem}.png")
            save_xlsx(cdir / f"{stem}.xlsx", grid, merges)
            chrome_done += 1
        print(f"[chrome] rendered {chrome_done}/{len(chrome_jobs)} tables", flush=True)

    print(f"Done. Generated {rl_count + chrome_done} multi-engine hold-out tables in {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
