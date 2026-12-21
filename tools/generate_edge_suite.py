#!/usr/bin/env python3
"""Generate an orthogonal edge-case benchmark suite (PNG + exact GT XLSX)
targeting real-world blind spots of Snap2Excel-PP's built-in (`self`) engine.

Output layout matches tools/verify_accuracy.py (--gt-dir out/edge_suite):
  out/edge_suite/<category>/<sample>.png
  out/edge_suite/<category>/<sample>.xlsx
"""

from __future__ import annotations

import argparse
import io
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import openpyxl
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_REG_PATH = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD_PATH = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_FALLBACK = r"C:\Windows\Fonts\arial.ttf"

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD_PATH if bold and os.path.exists(FONT_BOLD_PATH) else FONT_REG_PATH
    if not os.path.exists(path):
        path = FONT_FALLBACK
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    if not text:
        return (0, 0)
    bbox = draw.textbbox((0, 0), text, font=font)
    return (bbox[2] - bbox[0], bbox[3] - bbox[1])


def wrap_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    if not text:
        return [""]
    out: List[str] = []
    for para in text.split("\n"):
        if not para:
            out.append("")
            continue
        cur = ""
        for ch in para:
            cand = cur + ch
            w, _ = text_size(draw, cand, font)
            if w <= max_w or not cur:
                cur = cand
            else:
                out.append(cur)
                cur = ch
        if cur:
            out.append(cur)
    return out or [""]


@dataclass
class TableSpec:
    rows: List[List[str]]
    col_widths: List[int]
    row_heights: List[int]
    merges: List[Tuple[int, int, int, int]] = field(default_factory=list)  # 0-based (r1, c1, r2, c2) inclusive
    cell_bg: Dict[Tuple[int, int], Tuple[int, int, int]] = field(default_factory=dict)
    cell_fg: Dict[Tuple[int, int], Tuple[int, int, int]] = field(default_factory=dict)
    cell_bold: Dict[Tuple[int, int], bool] = field(default_factory=dict)
    cell_align: Dict[Tuple[int, int], str] = field(default_factory=dict)  # left / center / right
    font_size: int = 12
    title_font_size: int = 16
    grid_color: Tuple[int, int, int] = (140, 140, 140)
    outer_border_color: Optional[Tuple[int, int, int]] = (80, 80, 80)
    grid_style: str = "solid"  # solid | dashed | dotted | threeline | borderless
    header_rows: int = 1
    pad_x: int = 4
    pad_y: int = 3
    margin: int = 16
    bg_color: Tuple[int, int, int] = (255, 255, 255)
    target_width: Optional[int] = None
    jpeg_quality: Optional[int] = None
    dpi_blur: Optional[float] = None  # e.g. 0.78 then resize back to simulate DPI scaling softness


def render_table(spec: TableSpec) -> Image.Image:
    n_rows = len(spec.rows)
    n_cols = len(spec.col_widths)

    # Precompute covered cells for merges
    merge_map: Dict[Tuple[int, int], Tuple[int, int, int, int]] = {}
    covered: set[Tuple[int, int]] = set()
    for r1, c1, r2, c2 in spec.merges:
        merge_map[(r1, c1)] = (r1, c1, r2, c2)
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                if (r, c) != (r1, c1):
                    covered.add((r, c))

    xs = [spec.margin]
    for w in spec.col_widths:
        xs.append(xs[-1] + w)
    ys = [spec.margin]
    for h in spec.row_heights:
        ys.append(ys[-1] + h)

    total_w = xs[-1] + spec.margin
    total_h = ys[-1] + spec.margin
    img = Image.new("RGB", (total_w, total_h), spec.bg_color)
    draw = ImageDraw.Draw(img)

    # 1. Cell backgrounds
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) in covered:
                continue
            r1, c1, r2, c2 = merge_map.get((r, c), (r, c, r, c))
            bg = spec.cell_bg.get((r, c))
            if bg is not None:
                draw.rectangle([xs[c1], ys[r1], xs[c2 + 1], ys[r2 + 1]], fill=bg)

    # 2. Grid lines
    def draw_h_line(x0: int, x1: int, y: int, color: Tuple[int, int, int], width: int = 1, style: str = "solid"):
        if style == "solid":
            draw.line([(x0, y), (x1, y)], fill=color, width=width)
        elif style == "dashed":
            x = x0
            while x < x1:
                draw.line([(x, y), (min(x + 6, x1), y)], fill=color, width=width)
                x += 10
        elif style == "dotted":
            x = x0
            while x < x1:
                draw.line([(x, y), (min(x + 2, x1), y)], fill=color, width=width)
                x += 5

    def draw_v_line(x: int, y0: int, y1: int, color: Tuple[int, int, int], width: int = 1, style: str = "solid"):
        if style == "solid":
            draw.line([(x, y0), (x, y1)], fill=color, width=width)
        elif style == "dashed":
            y = y0
            while y < y1:
                draw.line([(x, y), (x, min(y + 5, y1))], fill=color, width=width)
                y += 9
        elif style == "dotted":
            y = y0
            while y < y1:
                draw.line([(x, y), (x, min(y + 2, y1))], fill=color, width=width)
                y += 5

    if spec.grid_style in ("solid", "dashed", "dotted"):
        # Build owner grid to avoid drawing interior lines inside merged cells
        owner = [[(r, c) for c in range(n_cols)] for r in range(n_rows)]
        for r1, c1, r2, c2 in spec.merges:
            for r in range(r1, r2 + 1):
                for c in range(c1, c2 + 1):
                    owner[r][c] = (r1, c1)

        # Horizontal internal lines
        for r in range(1, n_rows):
            for c in range(n_cols):
                if owner[r - 1][c] != owner[r][c]:
                    draw_h_line(xs[c], xs[c + 1], ys[r], spec.grid_color, 1, spec.grid_style)
        # Vertical internal lines
        for c in range(1, n_cols):
            for r in range(n_rows):
                if owner[r][c - 1] != owner[r][c]:
                    draw_v_line(xs[c], ys[r], ys[r + 1], spec.grid_color, 1, spec.grid_style)
        # Outer border
        if spec.outer_border_color is not None:
            oc = spec.outer_border_color
            draw_h_line(xs[0], xs[-1], ys[0], oc, 1, "solid")
            draw_h_line(xs[0], xs[-1], ys[-1], oc, 1, "solid")
            draw_v_line(xs[0], ys[0], ys[-1], oc, 1, "solid")
            draw_v_line(xs[-1], ys[0], ys[-1], oc, 1, "solid")
    elif spec.grid_style == "threeline":
        draw_h_line(xs[0], xs[-1], ys[0], (30, 30, 30), 2, "solid")
        hr = max(1, min(spec.header_rows, n_rows - 1))
        draw_h_line(xs[0], xs[-1], ys[hr], (60, 60, 60), 1, "solid")
        draw_h_line(xs[0], xs[-1], ys[-1], (30, 30, 30), 2, "solid")
    elif spec.grid_style == "borderless":
        pass

    # 3. Text
    for r in range(n_rows):
        for c in range(n_cols):
            if (r, c) in covered:
                continue
            txt = spec.rows[r][c]
            if not txt:
                continue
            r1, c1, r2, c2 = merge_map.get((r, c), (r, c, r, c))
            x0, y0, x1, y1 = xs[c1], ys[r1], xs[c2 + 1], ys[r2 + 1]
            cell_w = x1 - x0
            cell_h = y1 - y0
            is_title = (r == 0 and c1 == 0 and c2 == n_cols - 1 and n_cols >= 4)
            fsize = spec.title_font_size if is_title else spec.font_size
            bold = spec.cell_bold.get((r, c), is_title)
            font = get_font(fsize, bold=bold)
            fg = spec.cell_fg.get((r, c), (20, 20, 20))
            align = spec.cell_align.get((r, c), "center" if (is_title or r < spec.header_rows) else "center")

            max_tw = max(8, cell_w - 2 * spec.pad_x)
            lines = wrap_lines(draw, txt, font, max_tw)
            line_hs = [max(fsize, text_size(draw, ln, font)[1]) for ln in lines]
            line_gap = 2
            total_th = sum(line_hs) + line_gap * max(0, len(lines) - 1)
            cur_y = y0 + max(spec.pad_y, (cell_h - total_th) // 2)
            for ln, lh in zip(lines, line_hs):
                tw, _ = text_size(draw, ln, font)
                if align == "left":
                    tx = x0 + spec.pad_x
                elif align == "right":
                    tx = x1 - spec.pad_x - tw
                else:
                    tx = x0 + max(spec.pad_x, (cell_w - tw) // 2)
                draw.text((tx, cur_y), ln, fill=fg, font=font)
                cur_y += lh + line_gap

    # 4. Optional target_width scaling
    if spec.target_width is not None and img.width != spec.target_width:
        ratio = spec.target_width / float(img.width)
        new_h = max(64, int(round(img.height * ratio)))
        img = img.resize((spec.target_width, new_h), Image.Resampling.BICUBIC)

    # 5. Optional DPI scaling blur degradation
    if spec.dpi_blur is not None:
        dw = max(64, int(round(img.width * spec.dpi_blur)))
        dh = max(32, int(round(img.height * spec.dpi_blur)))
        img = img.resize((dw, dh), Image.Resampling.BILINEAR).resize((img.width, img.height), Image.Resampling.BILINEAR)

    # 6. Optional JPEG compression artifact
    if spec.jpeg_quality is not None:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=spec.jpeg_quality, subsampling=2)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    return img


def save_gt_xlsx(spec: TableSpec, path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    for r, row in enumerate(spec.rows, start=1):
        for c, val in enumerate(row, start=1):
            if val is not None and val != "":
                ws.cell(row=r, column=c, value=val)
    for r1, c1, r2, c2 in spec.merges:
        if r1 != r2 or c1 != c2:
            ws.merge_cells(
                start_row=r1 + 1,
                start_column=c1 + 1,
                end_row=r2 + 1,
                end_column=c2 + 1,
            )
    wb.save(path)


def save_sample(out_root: Path, cat: str, name: str, spec: TableSpec) -> None:
    cat_dir = out_root / cat
    cat_dir.mkdir(parents=True, exist_ok=True)
    img = render_table(spec)
    img.save(cat_dir / f"{name}.png")
    save_gt_xlsx(spec, cat_dir / f"{name}.xlsx")


# ---------- Realistic Chinese ERP / Financial / Office data pools ----------

WORKSHOPS = ["装配一班", "装配二班", "电装三班", "总装四班", "调试五班"]
FACTORIES = ["艾立特", "科力", "扬柴", "利莱", "法拉第", "康富", "孚创", "三元", "新亚通", "潍柴牌", "无锡宏盛", "河南康奥", "山东盛茂"]
PROJECTS = ["哥伦比亚", "潍坊宝利", "储备", "连江潍柴", "印尼雅加达", "南通顺达", "唐山海港", "舟山船厂", "中交三航"]
INSPECTIONS = ["陆机", "入级CCS", "入级BV", "船检ZC", "非入级"]
POWERS = ["4-8L", "10-13L", "16-20L", "扬柴", "2-3L"]
STATUSES = ["已完成", "待审核", "进行中", "异常", "已入库"]


def make_erp_rows(rng: random.Random, n_data: int, n_cols: int, title: str,
                  include_wrapped: bool = False) -> Tuple[List[List[str]], List[str]]:
    base_headers = [
        "日期", "班组", "型号", "订货号", "订单号", "检验", "数量",
        "水箱厂家", "底盘厂家", "屏厂家", "功率段", "柴油机订货号",
        "电机型号", "电机件号", "水箱件号", "控制屏件号", "底盘件号", "项目名称",
        "交期", "状态", "负责人", "仓库", "批次号", "备注", "单价", "金额"
    ]
    headers = base_headers[:n_cols]
    rows: List[List[str]] = [[title] + [""] * (n_cols - 1), headers]
    for i in range(n_data):
        d = f"12月{rng.randint(1, 28)}日"
        ws_name = rng.choice(WORKSHOPS)
        model = f"WPG{rng.randint(40, 550)}/{rng.choice(['B1', 'F94', 'L8', 'B9'])}"
        if include_wrapped and i % 4 == 0:
            model = f"CCFJ{rng.randint(50, 300)}J-VQ（台架试验）（船检未做，按编号装配）"
        order_no = f"DHP{rng.randint(4, 13):02d}FL{rng.choice('XDGK')}{rng.randint(50, 400):04d}A{rng.randint(1, 999):03d}"
        po_no = f"SDPL2026{rng.randint(10000000, 12999999)}"
        insp = rng.choice(INSPECTIONS)
        qty = str(rng.choice([1, 1, 1, 2, 2, 3, 5, 9]))
        f1 = "/" if rng.random() < 0.45 else rng.choice(FACTORIES)
        f2 = "/" if rng.random() < 0.25 else rng.choice(FACTORIES)
        f3 = rng.choice(FACTORIES)
        pwr = rng.choice(POWERS)
        eng = f"DHP{rng.randint(4, 13):02d}D{rng.randint(100, 999):04d}*01"
        mot = rng.choice(FACTORIES[:7])
        p_mot = f"10{rng.randint(10000000, 29999999)}"
        p_rad = "" if f1 == "/" else f"10{rng.randint(10000000, 29999999)}"
        p_ctrl = f"10{rng.randint(10000000, 29999999)}"
        p_chas = f"P0{rng.randint(1000000000, 3999999999)}"
        proj = rng.choice(PROJECTS)
        due = f"12/{rng.randint(10, 30)}"
        st = rng.choice(STATUSES)
        owner = rng.choice(["张伟", "李明", "王芳", "赵磊", "陈晨"])
        wh = rng.choice(["A区01", "B区03", "C区08"])
        batch = f"B{rng.randint(2601, 2699)}"
        note = "加急发运" if i % 3 == 0 else ("/" if i % 2 == 0 else "常规")
        price = f"{rng.randint(1200, 98000):,}"
        amt = f"{rng.randint(5000, 290000):,}"
        full = [d, ws_name, model, order_no, po_no, insp, qty, f1, f2, f3, pwr, eng, mot,
                p_mot, p_rad, p_ctrl, p_chas, proj, due, st, owner, wh, batch, note, price, amt]
        rows.append(full[:n_cols])
    return rows, headers


def build_cat01_wide_cliff(out_root: Path, rng: random.Random) -> None:
    cat = "01_宽表分辨率悬崖"
    widths = [1200, 1400, 1570, 1601, 1800, 2199, 2201, 2600]
    col_counts = [14, 16, 18, 18, 20, 20, 22, 24]
    for idx, (tw, nc) in enumerate(zip(widths, col_counts), start=1):
        rows, _ = make_erp_rows(rng, n_data=14, n_cols=nc, title=f"装配车间12月{idx}日生产计划分配表", include_wrapped=True)
        col_w = [56, 68, 128, 118, 122, 62, 34, 68, 68, 56, 54, 108, 58, 86, 86, 86, 94, 78, 54, 58, 56, 56, 56, 70, 66, 74][:nc]
        row_h = [32, 26] + [28 if len(r[2]) < 20 else 44 for r in rows[2:]]
        cell_bg = {(0, 0): (217, 225, 242)}
        for c in range(nc):
            cell_bg[(1, c)] = (189, 215, 238)
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=[(0, 0, 0, nc - 1)],
            cell_bg=cell_bg,
            font_size=11,
            title_font_size=15,
            header_rows=2,
            target_width=tw,
        )
        save_sample(out_root, cat, f"wide_cliff_{idx:02d}_w{tw}_c{nc}", spec)


def build_cat02_highlight_narrow(out_root: Path, rng: random.Random) -> None:
    cat = "02_强高亮底色与窄列单数字"
    palettes = [
        ((255, 255, 0), (31, 78, 120), (255, 255, 255)),   # Bright yellow + dark blue white text
        ((0, 255, 0), (68, 114, 196), (255, 255, 255)),    # Bright green + medium blue white text
        ((255, 242, 0), (189, 215, 238), (20, 20, 20)),    # Excel yellow + light blue
        ((255, 199, 206), (47, 85, 151), (255, 255, 255)), # Red alert + navy white text
        ((255, 255, 0), (84, 130, 53), (255, 255, 255)),   # Yellow + dark green white text
        ((255, 230, 153), (32, 55, 100), (255, 255, 255)), # Gold + deep blue white text
    ]
    for idx, (hi_bg, hdr_bg, hdr_fg) in enumerate(palettes, start=1):
        nc = 18
        rows, _ = make_erp_rows(rng, n_data=15, n_cols=nc, title=f"高亮预警排产清单-{idx:02d}", include_wrapped=(idx % 2 == 0))
        col_w = [56, 66, 124, 118, 122, 60, 30, 66, 66, 54, 52, 106, 56, 86, 86, 86, 94, 76]
        row_h = [32, 26] + [26 if len(r[2]) < 20 else 44 for r in rows[2:]]
        cell_bg: Dict[Tuple[int, int], Tuple[int, int, int]] = {(0, 0): (237, 237, 237)}
        cell_fg: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        for c in range(nc):
            cell_bg[(1, c)] = hdr_bg
            cell_fg[(1, c)] = hdr_fg
        # Highlight last row and 2 middle rows
        for hr in (4, 10, len(rows) - 1):
            for c in range(nc):
                cell_bg[(hr, c)] = hi_bg
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=[(0, 0, 0, nc - 1)],
            cell_bg=cell_bg,
            cell_fg=cell_fg,
            font_size=11,
            title_font_size=15,
            header_rows=2,
            target_width=1560 + idx * 15,
        )
        save_sample(out_root, cat, f"highlight_narrow_{idx:02d}", spec)


def build_cat03_complex_merge(out_root: Path, rng: random.Random) -> None:
    cat = "03_复杂多级合并与跨列标题"
    for idx in range(1, 7):
        nc = 10
        rows: List[List[str]] = [
            [f"2026年Q{(idx - 1) % 4 + 1} 部门经营指标汇总表（区域{idx}）"] + [""] * (nc - 1),
            ["大区", "省份", "销售指标", "", "", "成本指标", "", "", "利润", "备注"],
            ["", "", "目标", "实际", "达成率", "人力", "物料", "合计", "", ""],
        ]
        merges = [
            (0, 0, 0, nc - 1),
            (1, 0, 2, 0),
            (1, 1, 2, 1),
            (1, 2, 1, 4),
            (1, 5, 1, 7),
            (1, 8, 2, 8),
            (1, 9, 2, 9),
        ]
        regions = [("华东", ["上海", "江苏", "浙江"]), ("华南", ["广东", "福建", "广西"]), ("华北", ["北京", "天津", "河北"])]
        cur_r = 3
        for reg, provs in regions:
            start_r = cur_r
            for p_i, prov in enumerate(provs):
                tgt = rng.randint(200, 900)
                act = rng.randint(180, 950)
                rate = f"{act / tgt * 100:.1f}%"
                c1 = rng.randint(40, 180)
                c2 = rng.randint(60, 260)
                ctot = c1 + c2
                prof = act - ctot
                note = "" if p_i == 1 else rng.choice(["正常", "超额", "待复核"])
                rows.append([reg if p_i == 0 else "", prov, str(tgt), str(act), rate, str(c1), str(c2), str(ctot), str(prof), note])
                cur_r += 1
            merges.append((start_r, 0, cur_r - 1, 0))
            # Subtotal row with colspan on cols 0..1
            rows.append([f"{reg}小计", "", str(rng.randint(1000, 2200)), str(rng.randint(1000, 2300)),
                         f"{rng.uniform(92, 108):.1f}%", str(rng.randint(200, 450)), str(rng.randint(300, 600)),
                         str(rng.randint(500, 1050)), str(rng.randint(400, 1200)), ""])
            merges.append((cur_r, 0, cur_r, 1))
            cur_r += 1

        col_w = [76, 72, 82, 82, 78, 76, 76, 82, 82, 96]
        row_h = [34, 26, 26] + [26] * (len(rows) - 3)
        cell_bg = {(0, 0): (217, 225, 242)}
        for r in (1, 2):
            for c in range(nc):
                cell_bg[(r, c)] = (232, 238, 245)
        for r in range(3, len(rows)):
            if rows[r][0].endswith("小计"):
                for c in range(nc):
                    cell_bg[(r, c)] = (255, 242, 204)
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=merges,
            cell_bg=cell_bg,
            font_size=12,
            title_font_size=15,
            header_rows=3,
            target_width=1050 + idx * 90,
        )
        save_sample(out_root, cat, f"complex_merge_{idx:02d}", spec)


def build_cat04_multiline_wrap(out_root: Path, rng: random.Random) -> None:
    cat = "04_同格多行换行与长文本"
    long_notes = [
        "客户要求出厂前完成48小时满载老化测试，并附带第三方检测报告原件随货同行。",
        "需核对防爆等级ExdIIBT4与船级社认证编号，未通过检验禁止装箱发运。",
        "本批次物料由无锡仓库直发青岛港，联系人张工13800138000，到货前24小时预约。",
        "注意：控制屏接线端子需更换为镀金防盐雾型号（P/N: 1027962594），严禁混用。",
        "常规备货，无需额外包装。",
        "/",
    ]
    for idx in range(1, 7):
        headers = ["序号", "工单号", "设备规格型号", "技术要求与检验说明", "数量", "交货地点与备注"]
        rows = [headers]
        row_h = [30]
        for i in range(1, 13):
            spec_str = f"CCFJ{rng.randint(50, 350)}J-VQ（台架试验）（按编号#{i:02d}装配）" if i % 2 == 1 else f"WPG{rng.randint(100, 400)}/F94"
            req_str = rng.choice(long_notes)
            loc_str = rng.choice(["山东省潍坊市高新区工业园3号门收货处", "江苏南通通州湾重装码头B区", "上海外高桥保税区仓库"])
            rows.append([str(i), f"WO-2026-{rng.randint(10000, 99999)}", spec_str, req_str, str(rng.randint(1, 9)), loc_str])
            row_h.append(66 if len(req_str) > 25 else 34)
        col_w = [48, 128, 165, 280, 46, 185]
        cell_bg = {(0, c): (221, 235, 247) for c in range(6)}
        cell_align = {(r, 3): "left" for r in range(1, len(rows))}
        cell_align.update({(r, 5): "left" for r in range(1, len(rows))})
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            cell_bg=cell_bg,
            cell_align=cell_align,
            font_size=12,
            header_rows=1,
            target_width=1100 + idx * 120,
        )
        save_sample(out_root, cat, f"multiline_wrap_{idx:02d}", spec)


def build_cat05_faint_dashed_grid(out_root: Path, rng: random.Random) -> None:
    cat = "05_极细浅灰与虚线网格"
    configs = [
        ("faint_d9", (217, 217, 217), (217, 217, 217), "solid"),
        ("faint_e4", (228, 228, 228), None, "solid"),
        ("dashed_gray", (160, 160, 160), (120, 120, 120), "dashed"),
        ("dotted_gray", (150, 150, 150), (100, 100, 100), "dotted"),
        ("blue_form_line", (130, 170, 220), (80, 130, 195), "solid"),
        ("green_no_outer", (140, 195, 150), None, "solid"),
    ]
    for idx, (tag, gc, oc, style) in enumerate(configs, start=1):
        nc = 10
        rows, _ = make_erp_rows(rng, n_data=12, n_cols=nc, title=f"浅色网格测试单-{tag}")
        col_w = [64, 78, 124, 132, 134, 72, 42, 78, 78, 68]
        row_h = [32, 28] + [28] * 12
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=[(0, 0, 0, nc - 1)],
            grid_color=gc,
            outer_border_color=oc,
            grid_style=style,
            font_size=12,
            header_rows=2,
            target_width=1250 + idx * 60,
        )
        save_sample(out_root, cat, f"grid_{idx:02d}_{tag}", spec)


def build_cat06_degraded_screenshot(out_root: Path, rng: random.Random) -> None:
    cat = "06_截屏退化与压缩"
    degradations = [
        ("jpeg_q65", 1550, 65, None),
        ("jpeg_q45", 1550, 45, None),
        ("dpi125_blur", 1500, None, 0.80),
        ("dpi150_blur", 1620, None, 0.68),
        ("dpi_and_q60", 1580, 60, 0.78),
        ("small_q50", 1320, 50, 0.82),
    ]
    for idx, (tag, tw, jq, blur) in enumerate(degradations, start=1):
        nc = 14
        rows, _ = make_erp_rows(rng, n_data=13, n_cols=nc, title=f"微信转发截图退化测试-{tag}")
        col_w = [56, 68, 118, 120, 124, 62, 34, 68, 68, 56, 54, 108, 58, 86]
        row_h = [32, 26] + [26] * 13
        cell_bg = {(1, c): (189, 215, 238) for c in range(nc)}
        for c in range(nc):
            cell_bg[(len(rows) - 1, c)] = (255, 255, 0)
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=[(0, 0, 0, nc - 1)],
            cell_bg=cell_bg,
            font_size=11,
            header_rows=2,
            target_width=tw,
            jpeg_quality=jq,
            dpi_blur=blur,
        )
        save_sample(out_root, cat, f"degraded_{idx:02d}_{tag}", spec)


def build_cat07_color_text_zebra(out_root: Path, rng: random.Random) -> None:
    cat = "07_彩色字体与斑马纹"
    zebra_colors = [(242, 245, 249), (234, 242, 248), (255, 249, 230), (237, 247, 237), (245, 240, 250), (242, 242, 242)]
    for idx, zc in enumerate(zebra_colors, start=1):
        headers = ["科目代码", "费用项目", "预算(元)", "实际发生(元)", "差异(元)", "同比", "状态", "审批单号"]
        rows = [headers]
        cell_bg: Dict[Tuple[int, int], Tuple[int, int, int]] = {(0, c): (47, 85, 151) for c in range(8)}
        cell_fg: Dict[Tuple[int, int], Tuple[int, int, int]] = {(0, c): (255, 255, 255) for c in range(8)}
        items = ["差旅交通费", "研发材料费", "云服务租赁", "市场推广费", "设备折旧费", "测试认证费",
                 "办公耗材费", "外协加工费", "仓储物流费", "售后维修费", "招聘培训费", "水电物业费"]
        for r_i, item in enumerate(items, start=1):
            bud = rng.randint(10000, 150000)
            act = rng.randint(8000, 170000)
            diff = bud - act
            yoy = rng.uniform(-18.5, 24.5)
            st = "超支" if diff < 0 else "正常"
            apv = f"APV-2026-{rng.randint(1000, 9999)}"
            rows.append([f"6602.{r_i:02d}", item, f"{bud:,.2f}", f"{act:,.2f}", f"{diff:,.2f}", f"{yoy:+.1f}%", st, apv])
            if r_i % 2 == 0:
                for c in range(8):
                    cell_bg[(r_i, c)] = zc
            if diff < 0:
                cell_fg[(r_i, 4)] = (192, 0, 0)
                cell_fg[(r_i, 6)] = (192, 0, 0)
            else:
                cell_fg[(r_i, 6)] = (0, 128, 0)
            cell_fg[(r_i, 7)] = (0, 102, 204)
        col_w = [84, 120, 110, 114, 106, 78, 68, 120]
        row_h = [30] + [27] * len(items)
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            cell_bg=cell_bg,
            cell_fg=cell_fg,
            font_size=12,
            header_rows=1,
            target_width=1150 + idx * 80,
        )
        save_sample(out_root, cat, f"color_zebra_{idx:02d}", spec)


def build_cat08_wireless_financial(out_root: Path, rng: random.Random) -> None:
    cat = "08_无线与三线财务报表"
    for idx in range(1, 7):
        style = "threeline" if idx <= 4 else "borderless"
        cur = rng.choice(["¥", "$", "€"])
        headers = ["项目 / Line Item", "2024年", "2025年", "2026年Q1", "变动率", "附注"]
        rows = [headers]
        labels = [
            "营业收入 Revenue", "营业成本 Cost of Sales", "毛利 Gross Profit",
            "研发费用 R&D Expenses", "销售费用 Selling Expenses", "管理费用 G&A Expenses",
            "财务费用 Finance Costs", "营业利润 Operating Income", "所得税 Income Tax", "净利润 Net Income"
        ]
        cell_align: Dict[Tuple[int, int], str] = {}
        for r_i, lb in enumerate(labels, start=1):
            v1 = rng.randint(-15000, 95000)
            v2 = rng.randint(-15000, 98000)
            v3 = rng.randint(-5000, 35000)
            def fmt(v: int) -> str:
                if v < 0:
                    return f"({cur}{abs(v):,}.00)"
                return f"{cur}{v:,}.00"
            chg = f"{rng.uniform(-25, 35):+.1f}%"
            note = f"注{r_i}" if r_i % 2 == 1 else ""
            rows.append([lb, fmt(v1), fmt(v2), fmt(v3), chg, note])
            cell_align[(r_i, 0)] = "left"
            for c in (1, 2, 3, 4):
                cell_align[(r_i, c)] = "right"
        col_w = [230, 128, 128, 128, 86, 68]
        row_h = [32] + [28] * len(labels)
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            cell_align=cell_align,
            grid_style=style,
            font_size=13,
            header_rows=1,
            target_width=1000 + idx * 70,
        )
        save_sample(out_root, cat, f"financial_{idx:02d}_{style}", spec)


def build_cat09_ultra_wide_tall(out_root: Path, rng: random.Random) -> None:
    cat = "09_超大超宽与超长表"
    # 3 ultra-wide (24..26 cols)
    for idx, nc in enumerate([24, 25, 26], start=1):
        rows, _ = make_erp_rows(rng, n_data=14, n_cols=nc, title=f"超宽ERP总表-{nc}列")
        col_w = [56, 66, 108, 114, 118, 58, 32, 66, 66, 54, 52, 102, 56, 84, 84, 84, 92, 74, 52, 56, 54, 54, 54, 66, 64, 70][:nc]
        row_h = [34, 26] + [26] * 14
        cell_bg = {(1, c): (189, 215, 238) for c in range(nc)}
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=[(0, 0, 0, nc - 1)],
            cell_bg=cell_bg,
            font_size=11,
            header_rows=2,
            target_width=2400 + idx * 150,
        )
        save_sample(out_root, cat, f"ultra_wide_{idx:02d}_c{nc}", spec)

    # 2 ultra-tall (42 & 52 rows)
    for idx, nd in enumerate([42, 52], start=4):
        nc = 10
        rows, _ = make_erp_rows(rng, n_data=nd, n_cols=nc, title=f"超长明细表-{nd}行")
        col_w = [62, 76, 120, 128, 132, 68, 40, 76, 76, 64]
        row_h = [34, 28] + [26] * nd
        cell_bg = {(1, c): (217, 225, 242) for c in range(nc)}
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=[(0, 0, 0, nc - 1)],
            cell_bg=cell_bg,
            font_size=12,
            header_rows=2,
            target_width=1100,
        )
        save_sample(out_root, cat, f"ultra_tall_{idx:02d}_r{nd}", spec)


def build_cat10_combo_hell(out_root: Path, rng: random.Random) -> None:
    cat = "10_边缘混合地狱"
    widths = [1480, 1570, 1680, 1850, 2150]
    for idx, tw in enumerate(widths, start=1):
        nc = 18
        rows, _ = make_erp_rows(rng, n_data=16, n_cols=nc, title=f"综合地狱压力表-{idx:02d}（宽表+高亮+窄数字+换行+浅线+压缩）", include_wrapped=True)
        col_w = [54, 66, 128, 118, 122, 60, 28, 66, 66, 54, 50, 106, 56, 84, 84, 84, 92, 74]
        row_h = [32, 26] + [26 if len(r[2]) < 20 else 46 for r in rows[2:]]
        cell_bg: Dict[Tuple[int, int], Tuple[int, int, int]] = {(0, 0): (217, 225, 242)}
        cell_fg: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
        for c in range(nc):
            cell_bg[(1, c)] = (31, 78, 120)
            cell_fg[(1, c)] = (255, 255, 255)
        for r in range(2, len(rows)):
            if r % 2 == 1:
                for c in range(nc):
                    cell_bg[(r, c)] = (242, 246, 252)
        for hr in (5, len(rows) - 1):
            for c in range(nc):
                cell_bg[(hr, c)] = (255, 255, 0)
        for c in range(nc):
            cell_bg[(11, c)] = (255, 199, 206)
            cell_fg[(11, c)] = (156, 0, 6)
        spec = TableSpec(
            rows=rows,
            col_widths=col_w,
            row_heights=row_h,
            merges=[(0, 0, 0, nc - 1)],
            cell_bg=cell_bg,
            cell_fg=cell_fg,
            grid_color=(205, 205, 205),
            outer_border_color=(150, 150, 150),
            font_size=11,
            title_font_size=14,
            header_rows=2,
            target_width=tw,
            jpeg_quality=65 if idx % 2 == 1 else 55,
            dpi_blur=0.84 if idx >= 3 else None,
        )
        save_sample(out_root, cat, f"combo_hell_{idx:02d}_w{tw}", spec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Snap2Excel-PP edge-case benchmark suite")
    parser.add_argument("--out-dir", default="out/edge_suite", help="Output directory for PNG + GT XLSX")
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    build_cat01_wide_cliff(out_root, rng)
    build_cat02_highlight_narrow(out_root, rng)
    build_cat03_complex_merge(out_root, rng)
    build_cat04_multiline_wrap(out_root, rng)
    build_cat05_faint_dashed_grid(out_root, rng)
    build_cat06_degraded_screenshot(out_root, rng)
    build_cat07_color_text_zebra(out_root, rng)
    build_cat08_wireless_financial(out_root, rng)
    build_cat09_ultra_wide_tall(out_root, rng)
    build_cat10_combo_hell(out_root, rng)

    pngs = sorted(out_root.rglob("*.png"))
    xlsxs = sorted(out_root.rglob("*.xlsx"))
    print(f"Generated {len(pngs)} PNGs and {len(xlsxs)} GT XLSXs in {out_root}")
    for cat_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
        cnt = len(list(cat_dir.glob("*.png")))
        print(f"  {cat_dir.name}: {cnt} samples")


if __name__ == "__main__":
    main()
