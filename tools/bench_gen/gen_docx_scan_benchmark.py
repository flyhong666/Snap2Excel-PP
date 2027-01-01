"""Generate a comprehensive 36-document commercial scanned PDF-to-Word (--doc) stress benchmark.

Every generated PDF is PURE RASTER (zero PDF text layer) rendered at realistic scan DPI
with authentic physical artifacts (skew, 90/180/270 rotation, perspective phone keystone,
uneven flash/shadow lighting, flatbed lid borders, copier speckles, low-DPI blur, faded ink,
red circular/blue rectangular stamps, dense tiled diagonal watermarks, thin-paper duplex
bleed-through, and landscape 2-page book spreads with spine shadows) alongside clean
negative controls (wide landscape tables that MUST NOT be split, subtle gray captions that
MUST NOT be erased, cover/photo pages).

Outputs 36 scanned PDFs + exact unified ground-truth manifest.json under:
  verify/benchmarks/private/docx_scan_bench/

Usage:
    python tools/bench_gen/gen_docx_scan_benchmark.py [--seed 20261212]
"""
from __future__ import annotations

import argparse
import io
import json
import math
import pathlib
import sys
from typing import Any

import cv2
import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "verify" / "benchmarks" / "private" / "docx_scan_bench"

FONT_DIR = pathlib.Path(r"C:\Windows\Fonts")
F_YH = str(FONT_DIR / "msyh.ttc")
F_YHB = str(FONT_DIR / "msyhbd.ttc")
F_SIMSUN = str(FONT_DIR / "simsun.ttc")
F_SIMHEI = str(FONT_DIR / "simhei.ttf")
F_FANG = str(FONT_DIR / "simfang.ttf")
F_KAI = str(FONT_DIR / "simkai.ttf")
F_TIMES = str(FONT_DIR / "times.ttf")
F_TIMESB = str(FONT_DIR / "timesbd.ttf")
F_CONSOLA = str(FONT_DIR / "consola.ttf")

# A4 portrait / landscape at 200 DPI
A4_W, A4_H = 1654, 2339
A4L_W, A4L_H = 2339, 1654


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.truetype(F_YH, size)


def register_pdf_fonts(page: fitz.Page) -> None:
    page.insert_font(fontname="yh", fontfile=F_YH)
    page.insert_font(fontname="yhb", fontfile=F_YHB)
    page.insert_font(fontname="song", fontfile=F_SIMSUN)
    page.insert_font(fontname="hei", fontfile=F_SIMHEI)
    page.insert_font(fontname="fang", fontfile=F_FANG)
    page.insert_font(fontname="kai", fontfile=F_KAI)
    page.insert_font(fontname="tm", fontfile=F_TIMES)
    page.insert_font(fontname="tmb", fontfile=F_TIMESB)
    page.insert_font(fontname="mono", fontfile=F_CONSOLA)


def rasterize_fitz_doc(doc: fitz.Document, dpi: int = 200) -> list[np.ndarray]:
    """Render all pages of an in-memory PyMuPDF doc to RGB numpy arrays (zero text layer)."""
    imgs: list[np.ndarray] = []
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        imgs.append(arr)
    return imgs


def save_scanned_pdf(pages_rgb: list[np.ndarray], out_path: pathlib.Path, jpeg_quality: int = 90) -> None:
    """Wrap raster RGB images into a pure-image PDF (no text layer whatsoever)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for arr in pages_rgb:
        h, w = arr.shape[:2]
        # Map pixel aspect ratio cleanly to A4 portrait (595x842) or landscape (842x595)
        if w > h * 1.05:
            pw, ph = 842.0, 842.0 * h / w
        else:
            pw, ph = 595.0, 595.0 * h / w
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=jpeg_quality)
        page = doc.new_page(width=pw, height=ph)
        page.insert_image(fitz.Rect(0, 0, pw, ph), stream=buf.getvalue())
    doc.save(str(out_path), garbage=4, deflate=True)
    doc.close()


# =============================================================================
# Realistic Physical Scan Degradation Filters
# =============================================================================
def add_paper_grain(img: np.ndarray, rng: np.random.Generator, tint=(252, 250, 245), sigma=3.5) -> np.ndarray:
    arr = img.astype(np.float32)
    # Apply subtle warm paper tint to bright background
    bg_mask = (arr.mean(axis=2, keepdims=True) > 235)
    tint_arr = np.array(tint, dtype=np.float32).reshape(1, 1, 3)
    arr = np.where(bg_mask, arr * (tint_arr / 255.0), arr)
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0, 255).astype(np.uint8)


def apply_skew(img: np.ndarray, angle_deg: float, border_color=(245, 243, 238)) -> np.ndarray:
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_color)


def apply_uneven_lighting(img: np.ndarray, strength: float = 0.16, angle_rad: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1, w)) - 0.5
    ny = (yy / max(1, h)) - 0.5
    grad = nx * math.cos(angle_rad) + ny * math.sin(angle_rad)
    # Smooth vignette + directional shadow
    r2 = nx * nx + ny * ny
    factor = 1.0 - strength * (grad + 0.5) - 0.10 * r2
    factor = np.clip(factor, 0.62, 1.03)[:, :, None]
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_lid_border(img: np.ndarray, left=28, right=18, top=22, bottom=24) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    out[:, :left] = (34, 34, 36)
    out[:, w - right:] = (38, 38, 40)
    out[:top, :] = (32, 32, 35)
    out[h - bottom:, :] = (36, 36, 38)
    return out


def apply_salt_pepper(img: np.ndarray, rng: np.random.Generator, density: float = 0.0022) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    n = int(h * w * density)
    ys = rng.integers(0, h, size=n)
    xs = rng.integers(0, w, size=n)
    out[ys, xs] = (45, 45, 45)
    # A few 2x2 dust specks
    n2 = max(10, n // 12)
    ys2 = rng.integers(0, h - 2, size=n2)
    xs2 = rng.integers(0, w - 2, size=n2)
    for y, x in zip(ys2, xs2):
        out[y:y + 2, x:x + 2] = (55, 55, 55)
    return out


def apply_perspective_phone(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    # Subtle realistic handheld camera trapezoid (narrower top, wider bottom, small desk margin)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([
        [w * 0.045, h * 0.032],
        [w * 0.955, h * 0.022],
        [w * 0.980, h * 0.972],
        [w * 0.018, h * 0.982],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(165, 152, 138))
    warped = apply_uneven_lighting(warped, strength=0.22, angle_rad=0.95)
    warped = cv2.GaussianBlur(warped, (3, 3), 0.75)
    return warped


def overlay_red_seal(img: np.ndarray, cx: int, cy: int, radius: int = 125, org: str = "星辰科技有限公司", tag: str = "合同专用章") -> np.ndarray:
    """Alpha-blend a realistic red circular official seal over the scanned page."""
    base = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    red = (212, 34, 34, 165)
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=red, width=6)
    draw.ellipse([cx - radius + 12, cy - radius + 12, cx + radius - 12, cy + radius - 12], outline=red, width=2)
    # 5-point star in center
    pts = []
    for k in range(10):
        ang = math.radians(-90 + k * 36)
        r = radius * 0.30 if k % 2 == 0 else radius * 0.12
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=red)
    f_org = load_font(F_SIMSUN, max(18, int(radius * 0.21)))
    f_tag = load_font(F_SIMHEI, max(16, int(radius * 0.19)))
    # Place org chars along top arc
    n_ch = len(org)
    for i, ch in enumerate(org):
        ang = math.radians(-165 + 150.0 * i / max(1, n_ch - 1))
        px = cx + (radius - 28) * math.cos(ang) - 10
        py = cy + (radius - 28) * math.sin(ang) - 12
        draw.text((px, py), ch, fill=red, font=f_org)
    draw.text((cx - radius * 0.48, cy + radius * 0.36), tag, fill=red, font=f_tag)
    comp = Image.alpha_composite(base, ov).convert("RGB")
    return np.array(comp)


def overlay_blue_stamp(img: np.ndarray, x0: int, y0: int, w: int = 230, h: int = 86, text: str = "已审核 2026.12") -> np.ndarray:
    base = Image.fromarray(img).convert("RGBA")
    ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    blue = (32, 86, 198, 165)
    draw.rectangle([x0, y0, x0 + w, y0 + h], outline=blue, width=5)
    f = load_font(F_SIMHEI, 28)
    draw.text((x0 + 18, y0 + 26), text, fill=blue, font=f)
    return np.array(Image.alpha_composite(base, ov).convert("RGB"))


def overlay_tiled_watermark(img: np.ndarray, text: str, color=(190, 190, 196, 108), font_size=56, step_x=560, step_y=360, angle=32) -> np.ndarray:
    h, w = img.shape[:2]
    base = Image.fromarray(img).convert("RGBA")
    diag = int(math.hypot(w, h)) + 200
    wm = Image.new("RGBA", (diag, diag), (0, 0, 0, 0))
    draw = ImageDraw.Draw(wm)
    f = load_font(F_YHB, font_size)
    for yy in range(0, diag, step_y):
        for xx in range(0, diag, step_x):
            draw.text((xx + ((yy // step_y) % 2) * (step_x // 2), yy), text, fill=color, font=f)
    wm = wm.rotate(angle, resample=Image.BICUBIC)
    ox = (diag - w) // 2
    oy = (diag - h) // 2
    wm_crop = wm.crop((ox, oy, ox + w, oy + h))
    return np.array(Image.alpha_composite(base, wm_crop).convert("RGB"))


def overlay_duplex_bleedthrough(recto_rgb: np.ndarray, verso_lines: list[str], opacity: float = 0.27) -> np.ndarray:
    """Blend mirrored verso page text onto recto scan at realistic thin-paper opacity."""
    h, w = recto_rgb.shape[:2]
    verso = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(verso)
    f_h = load_font(F_SIMHEI, 46)
    f_b = load_font(F_SIMSUN, 32)
    y = 180
    for idx, ln in enumerate(verso_lines):
        draw.text((150, y), ln, fill=(18, 18, 18), font=f_h if idx == 0 else f_b)
        y += 66 if idx == 0 else 56
    # Mirror horizontally like real duplex bleed-through from the back side of thin paper
    verso_mirrored = verso.transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(radius=0.8))
    v_arr = np.array(verso_mirrored, dtype=np.float32)
    r_arr = recto_rgb.astype(np.float32)
    # Darken recto only where verso has ink
    verso_ink = np.clip((255.0 - v_arr) * opacity, 0.0, 255.0)
    blended = np.clip(r_arr - verso_ink, 0.0, 255.0).astype(np.uint8)
    return blended


def add_book_spine_shadow(spread_rgb: np.ndarray, spine_width: int = 110, darkness: float = 0.42) -> np.ndarray:
    """Add realistic dark curved binding spine shadow down the center of a landscape 2-page spread."""
    h, w = spread_rgb.shape[:2]
    cx = w / 2.0
    xs = np.arange(w, dtype=np.float32)
    dist = np.abs(xs - cx)
    # Smooth cosine darkening near spine + subtle dark line right at center crease
    shadow = np.where(dist < spine_width, 1.0 - darkness * (0.5 * (1.0 + np.cos(math.pi * dist / spine_width))), 1.0)
    crease = np.where(dist < 4.0, 0.55, 1.0)
    mult = (shadow * crease)[None, :, None]
    return np.clip(spread_rgb.astype(np.float32) * mult, 0, 255).astype(np.uint8)


def render_latex_png(latex: str, fontsize: int = 18, dpi: int = 220) -> bytes:
    """Render clean high-res math equation via matplotlib mathtext."""
    fig = plt.figure(figsize=(6.2, 0.95), dpi=dpi)
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.5, f"${latex}$", ha="center", va="center", fontsize=fontsize, color="#111111")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def draw_pdf_table(
    page: fitz.Page,
    x0: float,
    y0: float,
    col_ws: list[float],
    row_hs: list[float],
    data: list[list[str]],
    merges: list[tuple[int, int, int, int]] | None = None,
    header_rows: int = 1,
    header_fill=(0.90, 0.94, 0.98),
    zebra_fill=None,
    border_color=(0.22, 0.22, 0.22),
    font_reg="yh",
    font_hdr="yhb",
    fs_body=9.2,
    fs_hdr=9.6,
    text_color=(0.10, 0.10, 0.10),
    hdr_text_color=None,
    right_align_cols: set[int] | None = None,
) -> float:
    merges = merges or []
    right_align_cols = right_align_cols or set()
    xs = [x0]
    for cw in col_ws:
        xs.append(xs[-1] + cw)
    ys = [y0]
    for rh in row_hs:
        ys.append(ys[-1] + rh)

    covered = set()
    merge_map: dict[tuple[int, int], tuple[int, int]] = {}
    for r0, c0, r1, c1 in merges:
        merge_map[(r0, c0)] = (r1, c1)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) != (r0, c0):
                    covered.add((r, c))

    for r in range(len(row_hs)):
        for c in range(len(col_ws)):
            if (r, c) in covered:
                continue
            r1, c1 = merge_map.get((r, c), (r, c))
            rect = fitz.Rect(xs[c], ys[r], xs[c1 + 1], ys[r1 + 1])
            fill = None
            if r < header_rows and header_fill is not None:
                fill = header_fill
            elif zebra_fill is not None and (r - header_rows) % 2 == 1:
                fill = zebra_fill
            if fill is not None:
                page.draw_rect(rect, color=None, fill=fill)
            if border_color is not None:
                page.draw_rect(rect, color=border_color, width=0.8)
            txt = data[r][c] if r < len(data) and c < len(data[r]) else ""
            if txt:
                is_hdr = r < header_rows
                fn = font_hdr if is_hdr else font_reg
                fs = fs_hdr if is_hdr else fs_body
                tc = (hdr_text_color or text_color) if is_hdr else text_color
                lines = txt.split("\n")
                total_h = len(lines) * (fs + 2.4)
                ty = rect.y0 + (rect.height - total_h) / 2.0 + fs
                for li, ln in enumerate(lines):
                    if (not is_hdr) and c in right_align_cols and c == c1:
                        # Right-align numeric amounts neatly
                        est_w = sum(fs * (0.55 if ord(ch) < 128 else 1.0) for ch in ln)
                        tx = max(rect.x0 + 4, rect.x1 - est_w - 6)
                    else:
                        tx = rect.x0 + 5
                    page.insert_text((tx, ty + li * (fs + 2.4)), ln, fontname=fn, fontsize=fs, color=tc)
    return ys[-1]


def draw_three_line_table(page: fitz.Page, x0: float, y0: float, col_ws: list[float], data: list[list[str]], row_h=24.0, font_reg="song", font_hdr="hei") -> float:
    w_tot = sum(col_ws)
    xs = [x0]
    for cw in col_ws:
        xs.append(xs[-1] + cw)
    y_mid = y0 + row_h + 2
    y_bot = y_mid + (len(data) - 1) * row_h + 4
    page.draw_line((x0, y0), (x0 + w_tot, y0), color=(0, 0, 0), width=1.5)
    page.draw_line((x0, y_mid), (x0 + w_tot, y_mid), color=(0, 0, 0), width=0.8)
    page.draw_line((x0, y_bot), (x0 + w_tot, y_bot), color=(0, 0, 0), width=1.5)
    for ri, row in enumerate(data):
        ry = (y0 + row_h - 6) if ri == 0 else (y_mid + ri * row_h - 4)
        fn = font_hdr if ri == 0 else font_reg
        for ci, val in enumerate(row):
            page.insert_text((xs[ci] + 5, ry), val, fontname=fn, fontsize=9.5, color=(0.08, 0.08, 0.08))
    return y_bot


def to_gt_table(rows: list[list[str]], merges_0based: list[tuple[int, int, int, int]] | None = None) -> dict[str, Any]:
    m1 = [[r0 + 1, c0 + 1, r1 + 1, c1 + 1] for (r0, c0, r1, c1) in (merges_0based or [])]
    return {"rows": rows, "merges": m1}


def make_photo_placeholder(w=860, h=520) -> bytes:
    """Create a realistic colorful landscape/architecture photo-like illustration (no text!)."""
    img = Image.new("RGB", (w, h), (130, 175, 225))
    draw = ImageDraw.Draw(img)
    # Sky gradient
    for y in range(int(h * 0.62)):
        t = y / max(1, int(h * 0.62))
        c = (int(78 + 115 * t), int(138 + 75 * t), int(210 + 35 * t))
        draw.line([(0, y), (w, y)], fill=c)
    # Sun
    draw.ellipse([w - 190, 55, w - 90, 155], fill=(255, 236, 158))
    # Mountains
    draw.polygon([(0, int(h * 0.65)), (220, int(h * 0.28)), (460, int(h * 0.65))], fill=(76, 108, 138))
    draw.polygon([(290, int(h * 0.65)), (560, int(h * 0.22)), (860, int(h * 0.65))], fill=(58, 92, 122))
    # Foreground meadow & river
    draw.rectangle([0, int(h * 0.62), w, h], fill=(64, 132, 74))
    draw.polygon([(w * 0.42, int(h * 0.62)), (w * 0.56, int(h * 0.62)), (w * 0.78, h), (w * 0.24, h)], fill=(72, 148, 206))
    # Trees
    for tx in (95, 165, 730, 795):
        draw.rectangle([tx - 6, int(h * 0.64), tx + 6, int(h * 0.76)], fill=(96, 62, 38))
        draw.ellipse([tx - 32, int(h * 0.52), tx + 32, int(h * 0.68)], fill=(34, 98, 48))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_case(
    cid: str,
    category: str,
    desc: str,
    rel_input: str,
    blocks: list[tuple[str, str]],
    anchors: list[str],
    forbidden: list[str] | None = None,
    tables: list[dict[str, Any]] | None = None,
    equations: list[str] | None = None,
    charts: list[dict[str, Any]] | None = None,
    structure: dict[str, Any] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    rbs = [{"order": i, "type": tp, "text": txt} for i, (tp, txt) in enumerate(blocks)]
    return {
        "id": cid,
        "category": category,
        "source": "Snap2Excel-PP-Commercial-Scan-Bench",
        "description": desc,
        "input": rel_input,
        "extra_args": extra_args or [],
        "reading_blocks": rbs,
        "full_text": "\n".join(txt for _, txt in blocks),
        "required_anchors": anchors,
        "forbidden_tokens": forbidden or [],
        "tables": tables or [],
        "equations": equations or [],
        "footnotes": [],
        "charts": charts or [],
        "structure": structure or {},
    }


# =============================================================================
# Build All 36 Commercial Scanned Document Cases
# =============================================================================
def build_all_cases(out_root: pathlib.Path, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    cases: list[dict[str, Any]] = []

    def save_pdf_case(cat: str, cid: str, pages: list[np.ndarray], q: int = 90) -> str:
        rel = f"{cat}/{cid}.pdf"
        save_scanned_pdf(pages, out_root / rel, jpeg_quality=q)
        return rel

    # -------------------------------------------------------------------------
    # Category 1: GB/T 9704 Official Docs (01 - 03)
    # -------------------------------------------------------------------------
    def build_official_page(skew_deg=0.0, add_wm=False, add_shadow=False):
        doc = fitz.open()
        p = doc.new_page(width=595, height=842)
        register_pdf_fonts(p)
        p.insert_text((95, 92), "国家智能制造数字化推进办公室文件", fontname="song", fontsize=22, color=(0.82, 0.08, 0.08))
        p.insert_text((215, 134), "国数推办〔2026〕48号", fontname="fang", fontsize=12, color=(0.12, 0.12, 0.12))
        p.draw_line((62, 152), (284, 152), color=(0.82, 0.08, 0.08), width=2.2)
        p.insert_text((290, 158), "★", fontname="song", fontsize=14, color=(0.82, 0.08, 0.08))
        p.draw_line((310, 152), (533, 152), color=(0.82, 0.08, 0.08), width=2.2)
        p.insert_text((102, 202), "关于开展2026年度工业文档数字化归档验收的通知", fontname="song", fontsize=16, color=(0.08, 0.08, 0.08))
        p.insert_text((62, 242), "各省、自治区、直辖市工业和信息化主管部门：", fontname="fang", fontsize=12.5)
        b1 = "    为全面提升重点行业纸质档案电子化质量，加快推动扫描文档向可编辑结构化格式转换，现决定在2026年第四季度开展全国示范项目验收评估工作。有关事项通知如下："
        p.insert_textbox(fitz.Rect(62, 258, 533, 345), b1, fontname="fang", fontsize=12.5, lineheight=1.55)
        p.insert_text((62, 368), "一、验收范围与重点任务", fontname="hei", fontsize=13)
        b2 = "    本次验收覆盖装备制造、能源电力与轨道交通三大领域，重点抽查历史红头文件、技术标准图册与财务审计底稿的扫描还原精度，要求版面保真率不低于95%。"
        p.insert_textbox(fitz.Rect(62, 384, 533, 470), b2, fontname="fang", fontsize=12.5, lineheight=1.55)
        p.insert_text((62, 492), "二、材料报送与时间安排", fontname="hei", fontsize=13)
        b3 = "    请各单位于2026年12月25日前完成自查报告汇总，并将电子版材料与盖章扫描件一并报送至推进办公室综合协调组。"
        p.insert_textbox(fitz.Rect(62, 508, 533, 588), b3, fontname="fang", fontsize=12.5, lineheight=1.55)
        p.insert_text((318, 660), "国家智能制造数字化推进办公室", fontname="fang", fontsize=12.5)
        p.insert_text((365, 690), "2026年11月18日", fontname="fang", fontsize=12.5)
        img = rasterize_fitz_doc(doc, dpi=200)[0]
        doc.close()
        img = add_paper_grain(img, rng)
        img = overlay_red_seal(img, cx=1150, cy=1840, radius=132, org="国家智能制造推进办", tag="行政专用章")
        if add_wm:
            img = overlay_tiled_watermark(img, "内部资料 严禁外传", color=(188, 178, 182, 112), font_size=54)
        if add_shadow:
            img = apply_uneven_lighting(img, strength=0.18, angle_rad=0.5)
        if abs(skew_deg) > 0.1:
            img = apply_skew(img, skew_deg)
        return img

    off_blocks = [
        ("title", "国家智能制造数字化推进办公室文件"),
        ("text", "国数推办〔2026〕48号"),
        ("title", "关于开展2026年度工业文档数字化归档验收的通知"),
        ("text", "各省、自治区、直辖市工业和信息化主管部门："),
        ("text", "为全面提升重点行业纸质档案电子化质量，加快推动扫描文档向可编辑结构化格式转换，现决定在2026年第四季度开展全国示范项目验收评估工作。有关事项通知如下："),
        ("title", "一、验收范围与重点任务"),
        ("text", "本次验收覆盖装备制造、能源电力与轨道交通三大领域，重点抽查历史红头文件、技术标准图册与财务审计底稿的扫描还原精度，要求版面保真率不低于95%。"),
        ("title", "二、材料报送与时间安排"),
        ("text", "请各单位于2026年12月25日前完成自查报告汇总，并将电子版材料与盖章扫描件一并报送至推进办公室综合协调组。"),
        ("text", "国家智能制造数字化推进办公室"),
        ("text", "2026年11月18日"),
    ]
    off_anchors = ["国家智能制造数字化推进办公室", "国数推办", "数字化归档验收", "装备制造", "95%", "2026年12月25日", "2026年11月18日"]

    rel01 = save_pdf_case("official_doc", "01_official_gbt9704_clean", [build_official_page(0.0, False, False)])
    cases.append(make_case(
        "01_official_gbt9704_clean", "official_doc",
        "Standard GB/T 9704 red-header official document with red stamp & FangSong/SimHei typography",
        rel01, off_blocks, off_anchors,
        structure={"min_headings": 1, "has_colored_runs": True, "has_serif_font": True, "min_pages": 1, "max_pages": 1},
    ))

    rel02 = save_pdf_case("official_doc", "02_official_skew_stamp_watermark", [build_official_page(2.2, True, True)])
    cases.append(make_case(
        "02_official_skew_stamp_watermark", "official_doc",
        "Skewed (+2.2deg) red-header official doc with overlapping red stamp, diagonal watermark & uneven lighting",
        rel02, off_blocks, off_anchors,
        forbidden=["内部资料", "严禁外传"],
        structure={"min_headings": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 03: 3-page official doc with attachment table + running header/footer
    doc = fitz.open()
    att_tbl = [
        ["序号", "验收指标项", "权重", "达标阈值", "核验方式"],
        ["1", "正文字符识别准确率", "30%", "≥98.5%", "抽样逐字比对"],
        ["2", "表格结构与合并还原", "25%", "≥95.0%", "S-TEDS评测"],
        ["3", "红头与层级字体保真", "20%", "≥92.0%", "人工复核"],
        ["4", "印章水印抗干扰能力", "15%", "零文本泄漏", "黑白样本对照"],
        ["5", "大文件批量转换稳定性", "10%", "100%无崩溃", "连续压测"],
    ]
    p3_blocks = []
    for pno in range(1, 4):
        p = doc.new_page(width=595, height=842)
        register_pdf_fonts(p)
        p.insert_text((62, 42), "工业文档数字化归档技术验收规范（2026版）", fontname="fang", fontsize=9, color=(0.45, 0.45, 0.45))
        p.draw_line((62, 48), (533, 48), color=(0.75, 0.75, 0.75), width=0.6)
        p.insert_text((275, 812), f"- {pno} -", fontname="fang", fontsize=9, color=(0.45, 0.45, 0.45))
        if pno == 1:
            t = "工业文档数字化归档验收实施细则"
            p.insert_text((135, 105), t, fontname="hei", fontsize=16)
            b = "    第一条 为规范扫描类历史档案的电子化转换流程，特制定本实施细则。各承担单位在提交成果前必须完成完整性校验与格式合规性检查，确保所有生成的Word文档可直接编辑排版。"
            p.insert_textbox(fitz.Rect(62, 138, 533, 250), b, fontname="fang", fontsize=12, lineheight=1.6)
            b2 = "    第二条 电子化交付成果应严格保持原文阅读顺序，禁止出现双栏交叉串行、表头遗漏或页眉页脚混入正文的低级排版缺陷。"
            p.insert_textbox(fitz.Rect(62, 268, 533, 360), b2, fontname="fang", fontsize=12, lineheight=1.6)
            p3_blocks += [("title", t), ("text", b.strip()), ("text", b2.strip())]
        elif pno == 2:
            t = "附件1：数字化转换质量验收评分表"
            p.insert_text((62, 96), t, fontname="hei", fontsize=13.5)
            draw_pdf_table(p, 62, 118, [45, 155, 58, 95, 118], [28, 28, 28, 28, 28, 28], att_tbl, header_rows=1, font_reg="song", font_hdr="hei")
            note = "说明：单项指标未达到最低要求时，整体项目视为整改后复验。"
            p.insert_text((62, 320), note, fontname="fang", fontsize=11.5)
            p3_blocks += [("title", t), ("text", note)]
        else:
            t = "附件2：验收结论与签字确认"
            p.insert_text((62, 96), t, fontname="hei", fontsize=13.5)
            b = "    经专家组现场抽检核验，本次报送的示范工程数字化归档成果结构完整、版面清晰、数据准确，同意通过2026年度正式验收。"
            p.insert_textbox(fitz.Rect(62, 132, 533, 230), b, fontname="fang", fontsize=12, lineheight=1.6)
            p3_blocks += [("title", t), ("text", b.strip())]
    imgs03 = [add_paper_grain(im, rng) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel03 = save_pdf_case("official_doc", "03_official_multipage_attachment", imgs03)
    cases.append(make_case(
        "03_official_multipage_attachment", "official_doc",
        "3-page official specification with running header/footer and bordered attachment table",
        rel03, p3_blocks,
        ["实施细则", "完整性校验", "附件1", "正文字符识别准确率", "98.5%", "同意通过2026年度正式验收"],
        tables=[to_gt_table(att_tbl)],
        structure={"min_tables": 1, "min_headings": 2, "has_header_or_footer": True, "min_pages": 3, "max_pages": 3},
    ))

    # -------------------------------------------------------------------------
    # Category 2: Multi-Column Publications (04 - 06)
    # -------------------------------------------------------------------------
    # 04: Two-column CN academic paper + 3-line table + hanging refs
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t04 = "基于多尺度版面分析的中文扫描文档结构重建"
    abs04 = "摘要：针对复杂中文学术期刊与报告扫描件中的双栏阅读顺序错乱、三线表漏检及参考文献格式丢失问题，本文提出一种融合几何投影与深度学习版面解析的混合重建框架。"
    l1 = "1. 引言"
    lp1 = "随着历史纸质文献大规模数字化，将扫描图像高保真还原为可编辑Word文档成为办公自动化核心需求。与电子版PDF不同，扫描件缺乏矢量字形与坐标流，传统按行排序算法极易把左右两栏文字拼接为错乱长行。"
    l2 = "2. 双栏沟槽检测与阅读顺序"
    lp2 = "系统首先基于视觉投影直方图定位页面纵向空白沟槽，当左栏与右栏均具备连续长句与标点密度特征时，判定为双栏正文并严格遵循先左栏后右栏顺序输出，同时保留通栏标题与摘要区域。"
    r1 = "3. 实验结果"
    rp1 = "在公开与自建双栏中文期刊评测集上，本文方法实现了99.1%的阅读顺序准确率。表1展示了不同模块组合的对比结果。"
    tbl04 = [
        ["方法名称", "阅读顺序", "表格TEDS"],
        ["基线行排序", "71.4%", "82.3%"],
        ["投影分栏", "94.6%", "91.8%"],
        ["本文方法", "99.1%", "96.4%"],
    ]
    r2 = "参考文献"
    ref04 = "[1] 张明, 李华. 复杂版面文档理解综述. 计算机学报, 2025, 48(3): 412-428.\n[2] Wang X, Chen Y. Layout-Aware Document Reconstruction. ICDAR, 2025."
    p.insert_text((98, 60), t04, fontname="hei", fontsize=15)
    p.insert_text((210, 82), "王晓明，陈思雨（智能文档研究所）", fontname="song", fontsize=9.5)
    p.insert_textbox(fitz.Rect(48, 98, 547, 154), abs04, fontname="song", fontsize=9.5, lineheight=1.45)
    p.draw_line((48, 158), (547, 158), color=(0.4, 0.4, 0.4), width=0.7)
    p.insert_text((48, 182), l1, fontname="hei", fontsize=11)
    p.insert_textbox(fitz.Rect(48, 194, 286, 375), lp1, fontname="song", fontsize=9.5, lineheight=1.55)
    p.insert_text((48, 396), l2, fontname="hei", fontsize=11)
    p.insert_textbox(fitz.Rect(48, 408, 286, 610), lp2, fontname="song", fontsize=9.5, lineheight=1.55)
    p.insert_text((309, 182), r1, fontname="hei", fontsize=11)
    p.insert_textbox(fitz.Rect(309, 194, 547, 290), rp1, fontname="song", fontsize=9.5, lineheight=1.55)
    p.insert_text((335, 308), "表1：双栏重建对比实验", fontname="hei", fontsize=9.5)
    draw_three_line_table(p, 309, 316, [92, 72, 74], tbl04, row_h=23)
    p.insert_text((309, 446), r2, fontname="hei", fontsize=10.5)
    p.insert_textbox(fitz.Rect(309, 460, 547, 560), ref04, fontname="song", fontsize=8.8, lineheight=1.48)
    img04 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel04 = save_pdf_case("multi_column", "04_academic_2col_cn_math", [img04])
    cases.append(make_case(
        "04_academic_2col_cn_math", "multi_column",
        "Two-column Chinese academic paper with full-width abstract, 3-line table, and references",
        rel04,
        [("title", t04), ("text", abs04), ("title", l1), ("text", lp1), ("title", l2), ("text", lp2),
         ("title", r1), ("text", rp1), ("title", r2), ("text", ref04)],
        ["多尺度版面分析", "摘要", "1. 引言", "2. 双栏沟槽检测", "3. 实验结果", "99.1%", "参考文献", "计算机学报"],
        tables=[to_gt_table(tbl04)],
        structure={"min_tables": 1, "min_headings": 2, "expect_two_col_order": True, "min_pages": 1, "max_pages": 1},
    ))

    # 05: Two-column EN IEEE paper with display equation + embedded figure
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t05 = "High-Fidelity Layout Reconstruction for Scanned Scientific Papers"
    p.insert_text((62, 56), t05, fontname="tmb", fontsize=15)
    p.insert_text((170, 78), "Alice Lin, Robert Chen, and David Zhang", fontname="tm", fontsize=10)
    p.draw_line((48, 90), (547, 90), color=(0.2, 0.2, 0.2), width=0.8)
    el1 = "I. INTRODUCTION"
    ep1 = "Converting scanned archival papers into editable Word documents requires accurate column segmentation, equation parsing, and figure preservation. Naive horizontal merging interleaves columns and ruins scientific prose."
    el2 = "II. MATHEMATICAL FORMULATION"
    ep2 = "Given a set of detected page regions, the global reading order objective minimizes pairwise spatial inversion penalties across columns:"
    eq05 = r"E(\pi) = \sum_{i < j} w_{ij} \cdot \mathbb{I}[\pi(i) > \pi(j)]"
    er1 = "III. VISUALIZATION AND RESULTS"
    ep3 = "Figure 1 illustrates a sample outdoor benchmark figure embedded directly in the right column. Our system isolates non-text imagery cleanly without hallucinating spurious OCR characters."
    cap05 = "Fig. 1. Embedded photographic region preserved cleanly."
    p.insert_text((48, 118), el1, fontname="tmb", fontsize=10.5)
    p.insert_textbox(fitz.Rect(48, 128, 286, 290), ep1, fontname="tm", fontsize=9.8, lineheight=1.45)
    p.insert_text((48, 312), el2, fontname="tmb", fontsize=10.5)
    p.insert_textbox(fitz.Rect(48, 322, 286, 425), ep2, fontname="tm", fontsize=9.8, lineheight=1.45)
    p.insert_image(fitz.Rect(52, 434, 282, 494), stream=render_latex_png(r"E(\pi) = \sum_{i<j} w_{ij} \cdot I(\pi_i > \pi_j)", fontsize=15))
    p.insert_text((309, 118), er1, fontname="tmb", fontsize=10.5)
    p.insert_textbox(fitz.Rect(309, 128, 547, 265), ep3, fontname="tm", fontsize=9.8, lineheight=1.45)
    p.insert_image(fitz.Rect(312, 282, 544, 420), stream=make_photo_placeholder(640, 380))
    p.insert_text((314, 436), cap05, fontname="tm", fontsize=8.8)
    img05 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel05 = save_pdf_case("multi_column", "05_academic_2col_en_ieee", [img05])
    cases.append(make_case(
        "05_academic_2col_en_ieee", "multi_column",
        "Two-column English IEEE paper with display equation and right-column figure",
        rel05,
        [("title", t05), ("title", el1), ("text", ep1), ("title", el2), ("text", ep2),
         ("title", er1), ("text", ep3), ("figure_caption", cap05)],
        ["High-Fidelity Layout Reconstruction", "INTRODUCTION", "MATHEMATICAL FORMULATION", "VISUALIZATION AND RESULTS", "Fig. 1"],
        equations=[eq05],
        structure={"min_headings": 2, "expect_two_col_order": True, "min_pages": 1, "max_pages": 1},
    ))

    # 06: Three-column Chinese magazine/newsletter + pull-quote box
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    p.draw_rect(fitz.Rect(40, 36, 555, 108), color=None, fill=(0.12, 0.24, 0.42))
    t06 = "数字出版前沿观察 · 2026年冬季刊"
    p.insert_text((76, 82), t06, fontname="yhb", fontsize=20, color=(1, 1, 1))
    cols_x = [(40, 198), (216, 376), (394, 555)]
    c1_h, c1_b = "第一栏：行业趋势", "三栏排版常见于报刊、行业周刊与企业内刊。相比双栏文档，三栏版面的每栏宽度更窄、折行频率更高，对阅读顺序聚类算法提出了严峻挑战。若分栏算法仅假设最多两栏，则中栏与右栏极易混排。"
    c2_h, c2_b = "第二栏：核心难点", "在扫描报刊中，栏间空白宽度往往只有五到八毫米，同时夹杂引语高亮框与插图。优秀的商业级文档转换引擎应当先识别通栏横幅，再自左向右依次重建三栏正文内容。"
    c2_q = "核心观点：精准的栏目阅读顺序决定了长文转换后的可读性。"
    c3_h, c3_b = "第三栏：落地价值", "随着本地轻量化模型与视觉版面分析的协同演进，离线桌面工具已经能够在保护企业机密的前提下，将历史报刊与行业月报高效还原为规范的Word文档。"
    p.insert_text((cols_x[0][0], 136), c1_h, fontname="yhb", fontsize=11, color=(0.12, 0.24, 0.42))
    p.insert_textbox(fitz.Rect(cols_x[0][0], 148, cols_x[0][1], 490), c1_b, fontname="yh", fontsize=9.5, lineheight=1.55)
    p.insert_text((cols_x[1][0], 136), c2_h, fontname="yhb", fontsize=11, color=(0.12, 0.24, 0.42))
    p.insert_textbox(fitz.Rect(cols_x[1][0], 148, cols_x[1][1], 360), c2_b, fontname="yh", fontsize=9.5, lineheight=1.55)
    p.draw_rect(fitz.Rect(cols_x[1][0], 372, cols_x[1][1], 456), color=(0.18, 0.42, 0.72), fill=(0.93, 0.96, 1.0), width=1.2)
    p.insert_textbox(fitz.Rect(cols_x[1][0] + 8, 382, cols_x[1][1] - 8, 450), c2_q, fontname="yhb", fontsize=9.5, lineheight=1.45, color=(0.10, 0.25, 0.50))
    p.insert_text((cols_x[2][0], 136), c3_h, fontname="yhb", fontsize=11, color=(0.12, 0.24, 0.42))
    p.insert_textbox(fitz.Rect(cols_x[2][0], 148, cols_x[2][1], 420), c3_b, fontname="yh", fontsize=9.5, lineheight=1.55)
    p.insert_image(fitz.Rect(cols_x[2][0], 435, cols_x[2][1], 535), stream=make_photo_placeholder(480, 300))
    img06 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel06 = save_pdf_case("multi_column", "06_magazine_3col_mixed", [img06])
    cases.append(make_case(
        "06_magazine_3col_mixed", "multi_column",
        "Three-column Chinese magazine layout with dark masthead, pull-quote callout, and embedded photo",
        rel06,
        [("title", t06), ("title", c1_h), ("text", c1_b), ("title", c2_h), ("text", c2_b),
         ("text", c2_q), ("title", c3_h), ("text", c3_b)],
        ["数字出版前沿观察", "第一栏", "第二栏", "核心观点", "第三栏", "离线桌面工具"],
        structure={"min_headings": 1, "min_pages": 1, "max_pages": 1},
    ))

    # -------------------------------------------------------------------------
    # Category 3: Landscape 2-Page Book Spreads & Duplex Bleed-Through (07 - 09)
    # -------------------------------------------------------------------------
    # 07: Landscape 2-page book spread with dark center binding spine shadow
    doc = fitz.open()
    p = doc.new_page(width=842, height=595)
    register_pdf_fonts(p)
    b07_lt = "第三章 文档图像几何校正"
    b07_lp = "    图书扫描件在平板或高拍仪采集时，经常将左右两页同时拍入同一张横向幅面中，中间形成明显的装订中缝阴影。如果直接当作单页横向文档识别，左右两页正文会被横向错误拼接。"
    b07_lp2 = "    理想的商业化转换引擎应当自动检测页面宽高比与中缝垂直空白带，在识别前将对开页精准拆分为左页与右页两张独立竖向页面。"
    b07_rt = "3.2 中缝阴影抑制与分页重建"
    b07_rp = "    拆分完成后，系统分别对左页和右页执行倾斜校正、光照均衡与版面解析，并在最终生成的Word文档中插入标准分页符，使第12页与第13页内容各自独立成页。"
    b07_rp2 = "    同时需注意区分真正的书籍对开页与单页横向宽表格，避免把跨中缝的宽表格错误腰斩。"
    # Left half: x in [48..376], Right half: x in [466..794] (clean 90pt center gutter!)
    p.insert_text((48, 66), b07_lt, fontname="hei", fontsize=14.5)
    p.insert_textbox(fitz.Rect(48, 92, 374, 290), b07_lp, fontname="song", fontsize=11, lineheight=1.6)
    p.insert_textbox(fitz.Rect(48, 298, 374, 460), b07_lp2, fontname="song", fontsize=11, lineheight=1.6)
    p.insert_text((195, 558), "12", fontname="song", fontsize=10, color=(0.35, 0.35, 0.35))

    p.insert_text((468, 66), b07_rt, fontname="hei", fontsize=13.5)
    p.insert_textbox(fitz.Rect(468, 92, 794, 290), b07_rp, fontname="song", fontsize=11, lineheight=1.6)
    p.insert_textbox(fitz.Rect(468, 298, 794, 460), b07_rp2, fontname="song", fontsize=11, lineheight=1.6)
    p.insert_text((620, 558), "13", fontname="song", fontsize=10, color=(0.35, 0.35, 0.35))
    img07 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    img07 = add_book_spine_shadow(img07, spine_width=105, darkness=0.40)
    doc.close()
    rel07 = save_pdf_case("book_spread", "07_book_spread_2page_gutter", [img07])
    cases.append(make_case(
        "07_book_spread_2page_gutter", "book_spread",
        "Landscape 2-page book spread with dark center spine shadow — MUST split into 2 upright pages",
        rel07,
        [("title", b07_lt), ("text", b07_lp.strip()), ("text", b07_lp2.strip()),
         ("title", b07_rt), ("text", b07_rp.strip()), ("text", b07_rp2.strip())],
        ["第三章 文档图像几何校正", "装订中缝阴影", "3.2 中缝阴影抑制与分页重建", "标准分页符", "第12页与第13页"],
        structure={"expect_split_spread": True, "min_pages": 2, "max_pages": 2, "min_headings": 2},
    ))

    # 08: Skewed landscape 2-page book spread with table on right page
    doc = fitz.open()
    p = doc.new_page(width=842, height=595)
    register_pdf_fonts(p)
    b08_lt = "第四章 典型扫描退化参数"
    b08_lp = "    在实际古籍与档案数字化项目中，纸张平放常伴随轻度偏斜。右页表4-1汇总了常见扫描仪分辨率与压缩质量配置建议，便于质检人员快速查验。"
    b08_rt = "表4-1 扫描参数配置参考"
    tbl08 = [
        ["文档类型", "推荐DPI", "色彩模式"],
        ["普通公文", "200", "灰度/彩色"],
        ["密集报表", "300", "真彩色"],
        ["古籍善本", "400", "无损TIFF"],
    ]
    p.insert_text((52, 72), b08_lt, fontname="hei", fontsize=14)
    p.insert_textbox(fitz.Rect(52, 102, 372, 360), b08_lp, fontname="song", fontsize=11, lineheight=1.6)
    p.insert_text((472, 72), b08_rt, fontname="hei", fontsize=13)
    draw_pdf_table(p, 472, 100, [110, 95, 110], [28, 28, 28, 28], tbl08, header_rows=1, font_reg="song", font_hdr="hei")
    img08 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    img08 = add_book_spine_shadow(img08, spine_width=95, darkness=0.34)
    img08 = apply_skew(img08, 1.4)
    doc.close()
    rel08 = save_pdf_case("book_spread", "08_book_spread_skew_table", [img08])
    cases.append(make_case(
        "08_book_spread_skew_table", "book_spread",
        "Skewed (+1.4deg) landscape 2-page book spread with prose on left page and table on right page",
        rel08,
        [("title", b08_lt), ("text", b08_lp.strip()), ("title", b08_rt)],
        ["第四章", "扫描仪分辨率", "表4-1", "普通公文", "密集报表", "无损TIFF"],
        tables=[to_gt_table(tbl08)],
        structure={"expect_split_spread": True, "min_pages": 2, "max_pages": 2, "min_tables": 1},
    ))

    # 09: Heavy thin-paper duplex bleed-through
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t09 = "薄纸双面印刷档案透字抑制测试"
    b09_1 = "    历史档案、传真纸与低克重双面印刷说明书在高速馈纸扫描时，背面的深色标题和文字常会透过纸背显现为浅灰色镜像重影。"
    b09_2 = "    有效的透字抑制算法必须基于页面亮度直方图分离前景主墨迹与浅灰背面重影，既完整保留正面清晰正文，又不让背面镜像废字进入识别结果。"
    b09_3 = "    本测试页正面内容聚焦于2026年档案库房温湿度巡检规范，设定标准温度为18至22摄氏度，相对湿度保持在45%至55%区间。"
    p.insert_text((72, 92), t09, fontname="hei", fontsize=16)
    p.insert_textbox(fitz.Rect(72, 134, 522, 260), b09_1, fontname="song", fontsize=12, lineheight=1.6)
    p.insert_textbox(fitz.Rect(72, 280, 522, 410), b09_2, fontname="song", fontsize=12, lineheight=1.6)
    p.insert_textbox(fitz.Rect(72, 430, 522, 560), b09_3, fontname="song", fontsize=12, lineheight=1.6)
    img09 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    verso_ghost = [
        "绝密背面底稿样本",
        "透字干扰文本九八七六五四三二一",
        "背面冗余段落严禁出现在正面结果中",
        "幻影测试标记代码XYZ9988",
        "薄纸双面扫描背面重影干扰行",
        "绝密背面底稿样本重复测试行",
    ]
    img09 = overlay_duplex_bleedthrough(img09, verso_ghost, opacity=0.28)
    rel09 = save_pdf_case("bleed_through", "09_duplex_bleedthrough_heavy", [img09])
    cases.append(make_case(
        "09_duplex_bleedthrough_heavy", "bleed_through",
        "Thin-paper duplex scan with 28% mirrored verso bleed-through ghost text",
        rel09,
        [("title", t09), ("text", b09_1.strip()), ("text", b09_2.strip()), ("text", b09_3.strip())],
        ["薄纸双面印刷档案透字抑制测试", "镜像重影", "前景主墨迹", "温湿度巡检规范", "45%至55%"],
        forbidden=["绝密背面", "XYZ9988", "幻影测试标记", "透字干扰文本"],
        structure={"min_headings": 1, "min_pages": 1, "max_pages": 1},
    ))

    # -------------------------------------------------------------------------
    # Category 4: Negative Controls (10 - 12)
    # -------------------------------------------------------------------------
    # 10: Wide landscape single-page 8-column table — MUST NOT be falsely split by spread splitter!
    doc = fitz.open()
    p = doc.new_page(width=842, height=595)
    register_pdf_fonts(p)
    t10 = "2026年度全国八大区域销售与回款明细宽表（单页横向，严禁误拆为对开页）"
    p.insert_text((44, 52), t10, fontname="yhb", fontsize=14)
    tbl10 = [
        ["区域名称", "Q1签约", "Q2签约", "Q3签约", "Q4签约", "全年合计", "已回款额", "回款率"],
        ["华东一区", "1,420", "1,580", "1,690", "1,910", "6,600", "6,320", "95.8%"],
        ["华东二区", "1,120", "1,240", "1,310", "1,480", "5,150", "4,890", "95.0%"],
        ["华南大区", "1,350", "1,410", "1,520", "1,760", "6,040", "5,810", "96.2%"],
        ["华北大区", "980", "1,060", "1,180", "1,340", "4,560", "4,310", "94.5%"],
        ["西南大区", "820", "890", "960", "1,090", "3,760", "3,590", "95.5%"],
        ["西北大区", "610", "650", "720", "810", "2,790", "2,640", "94.6%"],
        ["东北大区", "590", "630", "680", "770", "2,670", "2,510", "94.0%"],
    ]
    draw_pdf_table(
        p, 44, 78, [105, 86, 86, 86, 86, 102, 102, 95], [30] * 8, tbl10,
        header_rows=1, right_align_cols={1, 2, 3, 4, 5, 6, 7},
    )
    n10 = "说明：本表跨越整张横向A4纸张宽度，属于典型单页宽表，书籍对开页切分模块必须跳过本页。"
    p.insert_text((44, 354), n10, fontname="yh", fontsize=10.5)
    img10 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel10 = save_pdf_case("negative_control", "10_neg_wide_landscape_table", [img10])
    cases.append(make_case(
        "10_neg_wide_landscape_table", "negative_control",
        "NEGATIVE CONTROL: Wide single-page 8-column landscape table — MUST NOT be falsely split into 2 pages",
        rel10,
        [("title", t10), ("text", n10)],
        ["八大区域销售", "华东一区", "6,600", "95.8%", "西北大区", "单页宽表"],
        tables=[to_gt_table(tbl10)],
        structure={"forbid_split_spread": True, "min_pages": 1, "max_pages": 1, "min_tables": 1},
    ))

    # 11: Clean document with subtle light-gray captions & shaded alternating table rows (MUST NOT erase gray text!)
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t11 = "浅灰配色现代设计文档（防误擦阴性对照）"
    sub11 = "副标题：浅灰色辅助说明文字与斑马纹表格底色必须完整保留"
    p.insert_text((56, 68), t11, fontname="yhb", fontsize=15, color=(0.12, 0.16, 0.24))
    p.insert_text((56, 94), sub11, fontname="yh", fontsize=10.5, color=(0.48, 0.50, 0.54))
    tbl11 = [
        ["配置项", "默认值", "说明备注"],
        ["渲染分辨率", "200 DPI", "平衡精度与速度"],
        ["表格边框", "浅灰细线", "视觉柔和无压迫感"],
        ["表尾注释", "中灰字色", "严禁被透字滤波误擦"],
        ["导出格式", "OOXML", "兼容Word与WPS"],
    ]
    draw_pdf_table(
        p, 56, 124, [130, 110, 240], [28] * 5, tbl11,
        header_rows=1, header_fill=(0.93, 0.94, 0.96), zebra_fill=(0.97, 0.97, 0.98),
        border_color=(0.72, 0.74, 0.78), text_color=(0.28, 0.30, 0.34),
    )
    cap11 = "注释：以上所有浅灰字体与淡灰边框均属于正常排版内容，而非透字或水印干扰。"
    p.insert_text((56, 294), cap11, fontname="yh", fontsize=9.8, color=(0.50, 0.52, 0.56))
    img11 = rasterize_fitz_doc(doc, dpi=200)[0]
    doc.close()
    rel11 = save_pdf_case("negative_control", "11_neg_clean_light_gray_table", [img11])
    cases.append(make_case(
        "11_neg_clean_light_gray_table", "negative_control",
        "NEGATIVE CONTROL: Clean modern gray-toned captions and light-gray table — cleaner MUST NOT erase real gray text",
        rel11,
        [("title", t11), ("text", sub11), ("text", cap11)],
        ["浅灰配色", "浅灰色辅助说明文字", "渲染分辨率", "严禁被透字滤波误擦", "OOXML", "正常排版内容"],
        tables=[to_gt_table(tbl11)],
        structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 12: 2-page sparse cover page + full-page photo & caption
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p1)
    p1.draw_rect(fitz.Rect(42, 42, 553, 800), color=(0.15, 0.35, 0.62), width=2.0)
    c12_t = "2026年度智慧园区建设蓝皮书"
    c12_s = "数字基础设施与绿色低碳运营白皮书"
    c12_a = "编制单位：未来城市数字化研究院"
    c12_d = "2026年12月 · 北京"
    p1.insert_text((112, 260), c12_t, fontname="yhb", fontsize=24, color=(0.10, 0.25, 0.48))
    p1.insert_text((135, 316), c12_s, fontname="yh", fontsize=14, color=(0.30, 0.35, 0.42))
    p1.insert_text((195, 620), c12_a, fontname="yh", fontsize=12, color=(0.20, 0.20, 0.20))
    p1.insert_text((238, 654), c12_d, fontname="yh", fontsize=11, color=(0.35, 0.35, 0.35))

    p2 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p2)
    p2.insert_image(fitz.Rect(65, 130, 530, 440), stream=make_photo_placeholder(930, 620))
    c12_cap = "图1：绿色低碳生态示范园区实景示意图"
    p2.insert_text((168, 468), c12_cap, fontname="yh", fontsize=11, color=(0.25, 0.25, 0.25))
    imgs12 = [add_paper_grain(im, rng) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel12 = save_pdf_case("negative_control", "12_neg_cover_and_photo_page", imgs12)
    cases.append(make_case(
        "12_neg_cover_and_photo_page", "negative_control",
        "NEGATIVE CONTROL: Sparse title cover page + full-photo page with caption only",
        rel12,
        [("title", c12_t), ("text", c12_s), ("text", c12_a), ("text", c12_d), ("figure_caption", c12_cap)],
        ["智慧园区建设蓝皮书", "绿色低碳运营白皮书", "未来城市数字化研究院", "图1：绿色低碳生态示范园区"],
        structure={"min_pages": 2, "max_pages": 2},
    ))

    # -------------------------------------------------------------------------
    # Category 5: Math, Science & Exam Papers (13 - 15)
    # -------------------------------------------------------------------------
    # 13: Display math equations (calculus / algebra)
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t13 = "高等数学核心定理与公式汇总"
    p.insert_text((145, 58), t13, fontname="hei", fontsize=16)
    m13_1 = "1. 一元二次方程求根公式（当判别式非负时）："
    eq13_1 = r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}"
    m13_2 = "2. 高斯积分与正态分布归一化恒等式："
    eq13_2 = r"\int_{-\infty}^{+\infty} e^{-x^2} \, dx = \sqrt{\pi}"
    m13_3 = "3. 离散样本均值与方差定义："
    eq13_3 = r"\sigma^2 = \frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2"
    m13_4 = "4. 欧拉恒等式与复指数关系："
    eq13_4 = r"e^{i\theta} = \cos\theta + i\sin\theta"
    y = 104
    for lbl, lx, num in [(m13_1, eq13_1, "(1)"), (m13_2, eq13_2, "(2)"), (m13_3, eq13_3, "(3)"), (m13_4, eq13_4, "(4)")]:
        p.insert_text((56, y), lbl, fontname="song", fontsize=11)
        p.insert_image(fitz.Rect(115, y + 12, 465, y + 88), stream=render_latex_png(lx, fontsize=18))
        p.insert_text((505, y + 54), num, fontname="tm", fontsize=11)
        y += 136
    img13 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel13 = save_pdf_case("math_science", "13_math_display_equations", [img13])
    cases.append(make_case(
        "13_math_display_equations", "math_science",
        "Calculus & algebra page with 4 display equations (fraction, integral, summation, trig) + equation numbers",
        rel13,
        [("title", t13), ("text", m13_1), ("text", m13_2), ("text", m13_3), ("text", m13_4)],
        ["高等数学核心定理", "求根公式", "高斯积分", "样本均值与方差", "欧拉恒等式"],
        equations=[eq13_1, eq13_2, eq13_3, eq13_4],
        structure={"min_equations": 2, "min_headings": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 14: Chemistry & physics superscripts/subscripts + lab data table
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t14 = "物理化学实验室检测分析报告"
    p.insert_text((155, 62), t14, fontname="yhb", fontsize=16)
    p.insert_text((56, 108), "实验说明：在标准大气压下，测定碳酸钙与稀盐酸反应生成的二氧化碳气体体积。", fontname="yh", fontsize=10.5)
    # Visual superscript & subscript line: "反应产物含 H2O 与 CO2，离子浓度为 1.25×10^-5 mol/L，试样面积 24.5 m^2。"
    x = 56
    y_ss = 144
    segs = [
        ("主要组分含 H", 0, 10.5), ("2", 3.5, 7.2), ("O 与 CO", 0, 10.5), ("2", 3.5, 7.2),
        ("，溶液浓度为 1.25×10", 0, 10.5), ("-5", -4.5, 7.2), (" mol/L，试样面积 24.5 m", 0, 10.5), ("2", -4.5, 7.2), ("。", 0, 10.5),
    ]
    for s, dy, fs in segs:
        p.insert_text((x, y_ss + dy), s, fontname="yh", fontsize=fs)
        x += sum(fs * (0.55 if ord(ch) < 128 else 1.0) for ch in s)
    tbl14 = [
        ["样品编号", "反应温度(℃)", "气体体积(mL)", "电导率(μS/cm)", "判定"],
        ["LAB-01", "25.0", "112.4", "48.2", "合格"],
        ["LAB-02", "30.0", "126.8", "53.6", "合格"],
        ["LAB-03", "35.0", "141.5", "59.1", "合格"],
        ["LAB-04", "40.0", "158.0", "64.8", "复测"],
    ]
    draw_pdf_table(p, 56, 182, [95, 100, 105, 110, 72], [28] * 5, tbl14, header_rows=1)
    b14 = "结论：随着温度由25℃升至40℃，反应速率显著提高，各组数据重复性偏差小于1.5%。"
    p.insert_text((56, 356), b14, fontname="yh", fontsize=10.5)
    img14 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel14 = save_pdf_case("math_science", "14_chem_physics_supsub_units", [img14])
    cases.append(make_case(
        "14_chem_physics_supsub_units", "math_science",
        "Chemistry & physics lab report with visual superscripts/subscripts (H2O, CO2, 10^-5, m^2) and data table",
        rel14,
        [("title", t14),
         ("text", "实验说明：在标准大气压下，测定碳酸钙与稀盐酸反应生成的二氧化碳气体体积。"),
         ("text", "主要组分含 H2O 与 CO2，溶液浓度为 1.25×10-5 mol/L，试样面积 24.5 m2。"),
         ("text", b14)],
        ["物理化学实验室", "二氧化碳", "LAB-01", "112.4", "LAB-04", "复测", "1.5%"],
        tables=[to_gt_table(tbl14)],
        structure={"min_tables": 1, "min_headings": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 15: Dense Chinese+Math exam paper
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t15 = "2026年高三数学模拟测试卷（理科）"
    p.insert_text((135, 56), t15, fontname="hei", fontsize=16)
    p.insert_text((168, 80), "考试时间：120分钟    满分：150分", fontname="song", fontsize=10)
    p.draw_line((48, 92), (547, 92), color=(0.15, 0.15, 0.15), width=1.0)
    ex_blocks = [
        ("title", t15),
        ("text", "考试时间：120分钟 满分：150分"),
        ("title", "一、选择题（本大题共4小题，每小题5分，共20分）"),
        ("text", "1. 已知集合 A = {1, 2, 3, 4}，集合 B = {2, 4, 6}，则 A 与 B 的交集为（ ）"),
        ("text", "A. {1, 3}    B. {2, 4}    C. {2, 6}    D. {1, 2, 3, 4, 6}"),
        ("text", "2. 若复数 z = 3 + 4i，则复数 z 的模长 |z| 等于（ ）"),
        ("text", "A. 3    B. 4    C. 5    D. 7"),
        ("text", "3. 等差数列首项为 2，公差为 3，则该数列前 10 项之和为（ ）"),
        ("text", "A. 145    B. 155    C. 165    D. 175"),
        ("title", "二、填空与解答题"),
        ("text", "4. 已知函数 f(x) = x^2 - 4x + 7，则其最小值为 ______ 。"),
        ("text", "5. 计算下列定积分的精确数值："),
    ]
    y = 118
    for tp, txt in ex_blocks[2:]:
        fn = "hei" if tp == "title" else "song"
        fs = 11.5 if tp == "title" else 10.5
        p.insert_text((52, y), txt, fontname=fn, fontsize=fs)
        y += 30 if tp == "title" else 26
    eq15 = r"\int_{0}^{1} (3x^2 + 2x) \, dx = 2"
    p.insert_image(fitz.Rect(130, y + 6, 440, y + 78), stream=render_latex_png(eq15, fontsize=17))
    img15 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel15 = save_pdf_case("math_science", "15_exam_paper_dense_mixed", [img15])
    cases.append(make_case(
        "15_exam_paper_dense_mixed", "math_science",
        "Dense high-school math exam paper with multiple choice options, blanks, and display integral",
        rel15, ex_blocks,
        ["高三数学模拟测试卷", "120分钟", "一、选择题", "交集", "等差数列", "二、填空与解答题", "定积分"],
        equations=[eq15],
        structure={"min_headings": 2, "min_pages": 1, "max_pages": 1},
    ))

    # -------------------------------------------------------------------------
    # Category 6: Business Brochures, Dark Banners & 5 Editable Chart Types (16 - 18)
    # -------------------------------------------------------------------------
    # 16: Dark hero banner + side logo + tinted callout cards + chromatic accent & bold lead-ins
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    # Dark navy banner card with yellow circular emblem on right
    p.draw_rect(fitz.Rect(44, 42, 551, 148), color=None, fill=(0.08, 0.20, 0.38))
    p.draw_circle(fitz.Point(502, 95), 32, color=(1.0, 0.85, 0.4), fill=(0.94, 0.68, 0.18), width=2)
    t16 = "星海智算平台 2026 产品白皮书"
    s16 = "面向企业级文档智能解析与知识库构建的一体化底座"
    p.insert_text((66, 86), t16, fontname="yhb", fontsize=19, color=(1, 1, 1))
    p.insert_text((66, 118), s16, fontname="yh", fontsize=11, color=(0.86, 0.92, 0.99))

    # Tinted callout card
    p.draw_rect(fitz.Rect(44, 170, 551, 250), color=(0.20, 0.48, 0.82), fill=(0.93, 0.96, 1.0), width=1.4)
    c16_1 = "核心价值主张：全链路离线部署，零数据外泄风险，单页扫描转Word平均耗时低于2秒。"
    p.insert_textbox(fitz.Rect(58, 184, 536, 240), c16_1, fontname="yhb", fontsize=11, lineheight=1.5, color=(0.10, 0.24, 0.46))

    # Inline bold lead-in + red chromatic accent highlight
    p.insert_text((44, 286), "架构亮点：", fontname="yhb", fontsize=11, color=(0.1, 0.1, 0.1))
    p.insert_text((104, 286), "全面支持多核CPU、DirectML核显与CUDA独立显卡异构协同加速。", fontname="yh", fontsize=11, color=(0.15, 0.15, 0.15))
    p.insert_text((44, 320), "安全合规：", fontname="yhb", fontsize=11, color=(0.76, 0.10, 0.10))
    p.insert_text((104, 320), "通过金融与政务行业内网隔离验收，支持离线增量模型包一键分发。", fontname="yh", fontsize=11, color=(0.15, 0.15, 0.15))
    p.insert_text((44, 354), "开放生态：", fontname="yhb", fontsize=11, color=(0.10, 0.35, 0.72))
    p.insert_text((104, 354), "提供标准命令行接口，无缝对接OA审批、电子档案与RAG检索系统。", fontname="yh", fontsize=11, color=(0.15, 0.15, 0.15))
    img16 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel16 = save_pdf_case("banners_charts", "16_brochure_dark_banners_cards", [img16])
    cases.append(make_case(
        "16_brochure_dark_banners_cards", "banners_charts",
        "Business brochure with dark navy hero banner + logo, shaded callout card, bold lead-ins & colored accents",
        rel16,
        [("title", t16), ("text", s16), ("text", c16_1),
         ("text", "架构亮点：全面支持多核CPU、DirectML核显与CUDA独立显卡异构协同加速。"),
         ("text", "安全合规：通过金融与政务行业内网隔离验收，支持离线增量模型包一键分发。"),
         ("text", "开放生态：提供标准命令行接口，无缝对接OA审批、电子档案与RAG检索系统。")],
        ["星海智算平台", "核心价值主张", "架构亮点", "DirectML", "安全合规", "开放生态", "RAG"],
        structure={"has_banner_card": True, "has_colored_runs": True, "min_pages": 1, "max_pages": 1},
    ))

    # 17: Scanned report with Grouped Vertical Bar + Stacked Bar + Horizontal Bar Charts
    doc = fitz.open()
    # Page 1: Grouped Bar + Horizontal Bar
    p1 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p1)
    t17_1 = "经营业绩可视化看板（柱状图与条形图）"
    p1.insert_text((50, 48), t17_1, fontname="yhb", fontsize=15)
    p1.insert_text((50, 76), "图1：2025与2026季度营收对比", fontname="yhb", fontsize=10.5)
    ax0, ay0, ax1, ay1 = 88, 102, 520, 320
    for v in range(0, 121, 30):
        yy = ay1 - (v / 120.0) * (ay1 - ay0)
        p1.draw_line((ax0, yy), (ax1, yy), color=(0.86, 0.86, 0.86), width=0.5)
        p1.insert_text((ax0 - 28, yy + 3), str(v), fontname="yh", fontsize=8.5)
    p1.draw_line((ax0, ay0), (ax0, ay1), color=(0.2, 0.2, 0.2), width=1.0)
    p1.draw_line((ax0, ay1), (ax1, ay1), color=(0.2, 0.2, 0.2), width=1.0)
    cats1 = ["Q1", "Q2", "Q3", "Q4"]
    s1a, s1b = [58, 74, 88, 102], [72, 90, 106, 118]
    c_b, c_o = (0.18, 0.48, 0.82), (0.92, 0.48, 0.18)
    step = (ax1 - ax0) / 4.0
    for i, cat in enumerate(cats1):
        cx = ax0 + step * (i + 0.5)
        h1 = (s1a[i] / 120.0) * (ay1 - ay0)
        h2 = (s1b[i] / 120.0) * (ay1 - ay0)
        p1.draw_rect(fitz.Rect(cx - 28, ay1 - h1, cx - 3, ay1), color=None, fill=c_b)
        p1.draw_rect(fitz.Rect(cx + 3, ay1 - h2, cx + 28, ay1), color=None, fill=c_o)
        p1.insert_text((cx - 8, ay1 + 15), cat, fontname="yh", fontsize=9.5)
    p1.draw_rect(fitz.Rect(380, 88, 394, 97), color=None, fill=c_b)
    p1.insert_text((398, 96), "2025", fontname="yh", fontsize=9)
    p1.draw_rect(fitz.Rect(442, 88, 456, 97), color=None, fill=c_o)
    p1.insert_text((460, 96), "2026", fontname="yh", fontsize=9)

    # Horizontal Bar Chart
    p1.insert_text((50, 390), "图2：五大产品线客户满意度评分", fontname="yhb", fontsize=10.5)
    hx0, hy0, hx1, hy1 = 138, 418, 520, 645
    for v in range(0, 101, 25):
        xx = hx0 + (v / 100.0) * (hx1 - hx0)
        p1.draw_line((xx, hy0), (xx, hy1), color=(0.86, 0.86, 0.86), width=0.5)
        p1.insert_text((xx - 8, hy1 + 15), str(v), fontname="yh", fontsize=8.5)
    p1.draw_line((hx0, hy0), (hx0, hy1), color=(0.2, 0.2, 0.2), width=1.0)
    p1.draw_line((hx0, hy1), (hx1, hy1), color=(0.2, 0.2, 0.2), width=1.0)
    hitems = [("表格识别", 95), ("整页转Word", 89), ("水印清理", 84), ("公式解析", 82), ("批量导出", 92)]
    hstep = (hy1 - hy0) / len(hitems)
    for i, (lbl, val) in enumerate(hitems):
        cy = hy0 + hstep * (i + 0.5)
        wb = (val / 100.0) * (hx1 - hx0)
        p1.draw_rect(fitz.Rect(hx0, cy - 11, hx0 + wb, cy + 11), color=None, fill=(0.15, 0.62, 0.55))
        p1.insert_text((54, cy + 4), lbl, fontname="yh", fontsize=9.5)

    # Page 2: Stacked Vertical Bar Chart
    p2 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p2)
    t17_2 = "图3：各季度业务收入构成（堆叠柱状图）"
    p2.insert_text((50, 56), t17_2, fontname="yhb", fontsize=12)
    sx0, sy0, sx1, sy1 = 88, 92, 520, 340
    for v in range(0, 151, 30):
        yy = sy1 - (v / 150.0) * (sy1 - sy0)
        p2.draw_line((sx0, yy), (sx1, yy), color=(0.86, 0.86, 0.86), width=0.5)
        p2.insert_text((sx0 - 28, yy + 3), str(v), fontname="yh", fontsize=8.5)
    p2.draw_line((sx0, sy0), (sx0, sy1), color=(0.2, 0.2, 0.2), width=1.0)
    p2.draw_line((sx0, sy1), (sx1, sy1), color=(0.2, 0.2, 0.2), width=1.0)
    st_b = [42, 48, 55, 62]
    st_m = [30, 36, 40, 44]
    st_t = [18, 22, 26, 30]
    c_s1, c_s2, c_s3 = (0.20, 0.45, 0.78), (0.90, 0.52, 0.18), (0.22, 0.66, 0.42)
    sstep = (sx1 - sx0) / 4.0
    for i, cat in enumerate(cats1):
        cx = sx0 + sstep * (i + 0.5)
        y_cur = sy1
        for val, col in ((st_b[i], c_s1), (st_m[i], c_s2), (st_t[i], c_s3)):
            hb = (val / 150.0) * (sy1 - sy0)
            p2.draw_rect(fitz.Rect(cx - 22, y_cur - hb, cx + 22, y_cur), color=None, fill=col)
            y_cur -= hb
        p2.insert_text((cx - 8, sy1 + 16), cat, fontname="yh", fontsize=9.5)
    for idx, (col, nm) in enumerate(((c_s1, "软件许可"), (c_s2, "技术服务"), (c_s3, "定制开发"))):
        lx = 270 + idx * 84
        p2.draw_rect(fitz.Rect(lx, 74, lx + 12, 83), color=None, fill=col)
        p2.insert_text((lx + 16, 82), nm, fontname="yh", fontsize=8.8)
    p2.insert_text((50, 396), "结论：三个业务板块在第四季度均实现稳步增长，总收入达到136百万元。", fontname="yh", fontsize=10.5)

    imgs17 = [add_paper_grain(im, rng, sigma=2.0) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel17 = save_pdf_case("banners_charts", "17_charts_bar_stacked_hbar", imgs17)
    cases.append(make_case(
        "17_charts_bar_stacked_hbar", "banners_charts",
        "Scanned executive dashboard with Grouped Bar, Horizontal Bar, and Stacked Bar Charts (editable OOXML)",
        rel17,
        [("title", t17_1), ("text", "图1：2025与2026季度营收对比"), ("text", "图2：五大产品线客户满意度评分"),
         ("title", t17_2), ("text", "结论：三个业务板块在第四季度均实现稳步增长，总收入达到136百万元。")],
        ["经营业绩可视化看板", "季度营收对比", "客户满意度评分", "堆叠柱状图", "136百万元"],
        charts=[{"type": "bar"}, {"type": "hbar"}, {"type": "bar_stacked"}],
        structure={"min_charts": 2, "min_pages": 2, "max_pages": 2},
    ))

    # 18: Multi-series Line Chart + Pie Chart + commentary
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t18 = "2026年半年度趋势与渠道占比分析"
    p.insert_text((50, 48), t18, fontname="yhb", fontsize=15)
    p.insert_text((50, 76), "图1：月度活跃用户趋势（双系列折线图）", fontname="yhb", fontsize=10.5)
    lx0, ly0, lx1, ly1 = 88, 102, 520, 315
    for v in range(0, 101, 20):
        yy = ly1 - (v / 100.0) * (ly1 - ly0)
        p.draw_line((lx0, yy), (lx1, yy), color=(0.86, 0.86, 0.86), width=0.5)
        p.insert_text((lx0 - 26, yy + 3), str(v), fontname="yh", fontsize=8.5)
    p.draw_line((lx0, ly0), (lx0, ly1), color=(0.2, 0.2, 0.2), width=1.0)
    p.draw_line((lx0, ly1), (lx1, ly1), color=(0.2, 0.2, 0.2), width=1.0)
    months = ["1月", "2月", "3月", "4月", "5月", "6月"]
    y1, y2 = [32, 41, 48, 57, 65, 73], [46, 54, 66, 75, 86, 95]
    c1, c2 = (0.18, 0.45, 0.78), (0.86, 0.24, 0.20)
    mstep = (lx1 - lx0) / 5.0
    pts1, pts2 = [], []
    for i, m in enumerate(months):
        px = lx0 + i * mstep
        pts1.append(fitz.Point(px, ly1 - (y1[i] / 100.0) * (ly1 - ly0)))
        pts2.append(fitz.Point(px, ly1 - (y2[i] / 100.0) * (ly1 - ly0)))
        p.insert_text((px - 8, ly1 + 15), m, fontname="yh", fontsize=9)
    p.draw_polyline(pts1, color=c1, width=2.4)
    p.draw_polyline(pts2, color=c2, width=2.4)
    for pt in pts1:
        p.draw_circle(pt, 3.2, color=c1, fill=c1)
    for pt in pts2:
        p.draw_circle(pt, 3.2, color=c2, fill=c2)
    p.draw_line((372, 88), (390, 88), color=c1, width=2.5)
    p.insert_text((395, 92), "2025", fontname="yh", fontsize=9)
    p.draw_line((442, 88), (460, 88), color=c2, width=2.5)
    p.insert_text((465, 92), "2026", fontname="yh", fontsize=9)

    p.insert_text((50, 380), "图2：企业文档来源分布（饼图）", fontname="yhb", fontsize=10.5)
    cx, cy, rad = 205, 525, 102
    slices = [("原生PDF", 44, (0.20, 0.48, 0.82)), ("扫描件", 28, (0.92, 0.49, 0.19)), ("屏幕截图", 18, (0.18, 0.65, 0.45)), ("拍照上传", 10, (0.62, 0.36, 0.78))]
    sd = 0.0
    for idx, (nm, pct, col) in enumerate(slices):
        sw = pct * 3.6
        steps = max(12, int(sw / 4))
        pts = [fitz.Point(cx, cy)]
        for s in range(steps + 1):
            ang = math.radians(sd + sw * s / steps - 90.0)
            pts.append(fitz.Point(cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        pts.append(fitz.Point(cx, cy))
        p.draw_polyline(pts, color=(1, 1, 1), fill=col, width=1.0, closePath=True)
        ly = 468 + idx * 30
        p.draw_rect(fitz.Rect(365, ly, 381, ly + 12), color=None, fill=col)
        p.insert_text((389, ly + 10), f"{nm} ({pct}%)", fontname="yh", fontsize=10)
        sd += sw
    c18 = "核心结论：2026年上半年用户活跃度同比提升超过25%，扫描件已成为第二大文档输入来源。"
    p.insert_text((50, 682), c18, fontname="yh", fontsize=10.5)
    img18 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng, sigma=2.0)
    doc.close()
    rel18 = save_pdf_case("banners_charts", "18_charts_line_pie_commentary", [img18])
    cases.append(make_case(
        "18_charts_line_pie_commentary", "banners_charts",
        "Scanned report with multi-series Line Chart + Pie Chart + commentary",
        rel18,
        [("title", t18), ("text", "图1：月度活跃用户趋势（双系列折线图）"),
         ("text", "图2：企业文档来源分布（饼图）"), ("text", c18)],
        ["半年度趋势", "月度活跃用户", "企业文档来源分布", "核心结论", "25%"],
        charts=[{"type": "line"}, {"type": "pie"}],
        structure={"min_charts": 2, "min_pages": 1, "max_pages": 1},
    ))

    # -------------------------------------------------------------------------
    # Category 7: TOC, Native Lists, Code/Checkboxes, Footnotes (19 - 21)
    # -------------------------------------------------------------------------
    # 19: Multi-level Table of Contents with dot leaders
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t19 = "目  录"
    p.insert_text((262, 72), t19, fontname="hei", fontsize=18)
    toc_entries = [
        ("第一章 系统总体架构设计", "1", 0),
        ("1.1 离线推理引擎与硬件加速策略", "3", 1),
        ("1.2 延迟加载安全预检机制", "7", 1),
        ("第二章 表格识别与合并还原算法", "12", 0),
        ("2.1 有线网格精确重建", "14", 1),
        ("2.2 无线表格与三线表启发式聚类", "19", 1),
        ("第三章 整页扫描转Word核心管线", "26", 0),
        ("3.1 多栏阅读顺序与书籍对开页拆分", "29", 1),
        ("3.2 数学公式与原生图表重建", "35", 1),
        ("附录A 性能评测指标说明", "42", 0),
    ]
    y = 124
    toc_blocks = [("title", "目录")]
    for title_t, pg_t, lvl in toc_entries:
        x0 = 62 + lvl * 22
        fn = "hei" if lvl == 0 else "song"
        fs = 11.5 if lvl == 0 else 10.5
        dots = "." * (38 - lvl * 4 - len(title_t))
        line_str = f"{title_t} {dots} {pg_t}"
        p.insert_text((x0, y), title_t, fontname=fn, fontsize=fs)
        # Draw dotted leader neatly across to right margin
        est_w = sum(fs * (0.55 if ord(ch) < 128 else 1.0) for ch in title_t)
        dx = x0 + est_w + 10
        while dx < 502:
            p.insert_text((dx, y), ".", fontname="tm", fontsize=10)
            dx += 5.5
        p.insert_text((512, y), pg_t, fontname="tm", fontsize=10.5)
        toc_blocks.append(("text", f"{title_t} {pg_t}"))
        y += 32 if lvl == 0 else 28
    img19 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel19 = save_pdf_case("toc_lists_notes", "19_toc_dot_leaders_multilevel", [img19])
    cases.append(make_case(
        "19_toc_dot_leaders_multilevel", "toc_lists_notes",
        "Formal multi-level Table of Contents with dot leaders and right-aligned page numbers",
        rel19, toc_blocks,
        ["第一章", "系统总体架构设计", "1.1", "第二章", "有线网格", "第三章", "附录A", "42"],
        structure={"has_toc_tabs": True, "min_pages": 1, "max_pages": 1},
    ))

    # 20: Technical SOP manual with native lists, checkboxes, inline code/filenames
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t20 = "自动化部署与命令行验收操作手册"
    p.insert_text((56, 64), t20, fontname="yhb", fontsize=16)
    p.insert_text((56, 102), "一、部署前检查清单", fontname="yhb", fontsize=12.5)
    chk_lines = [
        "☑ 确认操作系统为 Windows 10/11 x64 且磁盘剩余空间不少于 2GB。",
        "☑ 确认目录中包含 Snap2Excel-PP-cli.exe 与 models 权重文件夹。",
        "☐ 如需本地视觉大模型增强，请下载 VLM 扩展包并启用 --doc-vlm auto 参数。",
    ]
    y = 130
    for ln in chk_lines:
        p.insert_text((66, y), ln, fontname="yh", fontsize=10.5)
        y += 28
    p.insert_text((56, y + 14), "二、标准执行步骤", fontname="yhb", fontsize=12.5)
    y += 42
    num_lines = [
        "1. 准备待转换的扫描版 PDF 或高清 PNG 截图文件。",
        "2. 在终端执行 Snap2Excel-PP-cli.exe --doc input.pdf --out result.docx 命令。",
        "3. 检查输出的 .docx 与 .xlsx 文件是否可在 Word 和 Excel 中正常打开。",
        "4. 若存在倾斜或水印干扰，可追加 --enhance-watermark 参数进行增强。",
    ]
    for ln in num_lines:
        p.insert_text((66, y), ln, fontname="yh", fontsize=10.5)
        y += 28
    p.insert_text((56, y + 14), "三、常用参数说明", fontname="yhb", fontsize=12.5)
    y += 42
    bul_lines = [
        "• --doc-split-spread auto：自动检测并拆分横向书籍对开页。",
        "• --pdf-force-ocr：强制跳过电子文本层，走高清栅格 OCR 验证流程。",
        "• --no-auto-download：纯离线模式下禁止尝试联网拉取缺失模型。",
    ]
    for ln in bul_lines:
        p.insert_text((66, y), ln, fontname="yh", fontsize=10.5)
        y += 28
    img20 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel20 = save_pdf_case("toc_lists_notes", "20_manual_lists_code_checkboxes", [img20])
    cases.append(make_case(
        "20_manual_lists_code_checkboxes", "toc_lists_notes",
        "Technical SOP manual with checkboxes, numbered lists, bullet lists, and inline CLI flags/filenames",
        rel20,
        [("title", t20), ("title", "一、部署前检查清单")] + [("text", s) for s in chk_lines] +
        [("title", "二、标准执行步骤")] + [("text", s) for s in num_lines] +
        [("title", "三、常用参数说明")] + [("text", s) for s in bul_lines],
        ["自动化部署", "Snap2Excel-PP-cli.exe", "--doc", "result.docx", ".xlsx", "--doc-split-spread", "--pdf-force-ocr"],
        structure={"min_lists": 3, "min_headings": 3, "min_pages": 1, "max_pages": 1},
    ))

    # 21: Academic paper with bottom-of-page footnotes + separator rule
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p1)
    t21 = "历史文献数字化中的注释体系保留研究"
    p1.insert_text((118, 66), t21, fontname="hei", fontsize=16)
    b21_1 = "    在法学专著、史学论文及政策白皮书中，页底脚注承担着引文溯源与术语解释的关键作用[1]。如果文档转换工具仅将页底脚注当作普通尾段处理，当用户在Word中增删正文时，脚注就会漂移至下一页中部，彻底破坏学术排版规范。"
    b21_2 = "    按照OOXML标准规范，真正的原生Word脚注应写入独立的footnotes部件，并在正文中通过引用标记动态关联[2]。本测试样本通过清晰的页底分隔短线与编号脚注检验原生脚注提取能力。"
    p1.insert_textbox(fitz.Rect(62, 112, 533, 250), b21_1, fontname="song", fontsize=11.5, lineheight=1.65)
    p1.insert_textbox(fitz.Rect(62, 266, 533, 405), b21_2, fontname="song", fontsize=11.5, lineheight=1.65)
    # Footnote rule + 2 footnotes at bottom
    p1.draw_line((62, 706), (220, 706), color=(0.15, 0.15, 0.15), width=0.8)
    fn1 = "[1] 参见《中文出版物版式设计国家标准》GB/T 9851-2024 第5.4节关于页底注释的规定。"
    fn2 = "[2] 国际标准 ISO/IEC 29500-1 第17.11章详细定义了 word/footnotes.xml 的数据结构。"
    p1.insert_text((62, 728), fn1, fontname="song", fontsize=9.2, color=(0.2, 0.2, 0.2))
    p1.insert_text((62, 750), fn2, fontname="song", fontsize=9.2, color=(0.2, 0.2, 0.2))
    img21 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    rel21 = save_pdf_case("toc_lists_notes", "21_academic_footnotes_long", [img21])
    cases.append(make_case(
        "21_academic_footnotes_long", "toc_lists_notes",
        "Scholarly essay with bottom-of-page footnote separator rule and numbered footnotes ([1], [2])",
        rel21,
        [("title", t21), ("text", b21_1.strip()), ("text", b21_2.strip()), ("page_footnote", fn1), ("page_footnote", fn2)],
        ["历史文献数字化", "页底脚注", "OOXML", "GB/T 9851", "ISO/IEC 29500"],
        structure={"min_footnotes": 1, "min_headings": 1, "has_serif_font": True, "min_pages": 1, "max_pages": 1},
    ))

    # -------------------------------------------------------------------------
    # Category 8: Financial Reports & Multi-Page / Mixed Orientation Tables (22 - 24)
    # -------------------------------------------------------------------------
    # 22: 3-page multi-page continuation table with repeated header + right-aligned numbers
    doc = fitz.open()
    hdr22 = ["科目编码", "会计科目名称", "期初余额", "本期借方", "本期贷方", "期末余额"]
    pages_rows22 = [
        [
            ["1001", "库存现金", "125,400.00", "42,000.00", "38,500.00", "128,900.00"],
            ["1002", "银行存款", "4,850,200.00", "2,140,000.00", "1,895,600.00", "5,094,600.00"],
            ["1122", "应收账款", "1,920,500.00", "980,000.00", "760,300.00", "2,140,200.00"],
            ["1405", "库存商品", "2,310,000.00", "1,150,000.00", "1,020,000.00", "2,440,000.00"],
        ],
        [
            ["1601", "固定资产", "8,640,000.00", "520,000.00", "0.00", "9,160,000.00"],
            ["1602", "累计折旧", "2,150,000.00", "0.00", "312,000.00", "2,462,000.00"],
            ["1701", "无形资产", "1,480,000.00", "200,000.00", "0.00", "1,680,000.00"],
            ["2202", "应付账款", "1,620,400.00", "680,000.00", "745,000.00", "1,685,400.00"],
        ],
        [
            ["2211", "应付职工薪酬", "540,000.00", "540,000.00", "580,000.00", "580,000.00"],
            ["2221", "应交税费", "312,800.00", "295,000.00", "328,400.00", "346,200.00"],
            ["4001", "实收资本", "10,000,000.00", "0.00", "0.00", "10,000,000.00"],
            ["6001", "主营业务收入", "0.00", "0.00", "6,420,000.00", "6,420,000.00"],
        ],
    ]
    for pi, chunk in enumerate(pages_rows22):
        p = doc.new_page(width=595, height=842)
        register_pdf_fonts(p)
        if pi == 0:
            p.insert_text((135, 58), "2026年度资产负债科目余额明细表", fontname="yhb", fontsize=15)
            y0_t = 92
        else:
            p.insert_text((50, 56), f"（续表 - 第{pi + 1}页）", fontname="yh", fontsize=9.5, color=(0.4, 0.4, 0.4))
            y0_t = 76
        draw_pdf_table(
            p, 46, y0_t, [62, 118, 82, 82, 82, 82], [28] * (len(chunk) + 1),
            [hdr22] + chunk, header_rows=1, right_align_cols={2, 3, 4, 5},
        )
    imgs22 = [add_paper_grain(im, rng) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel22 = save_pdf_case("financial_tables", "22_finance_multipage_cont_table", imgs22)
    full_tbl22 = [hdr22] + pages_rows22[0] + pages_rows22[1] + pages_rows22[2]
    cases.append(make_case(
        "22_finance_multipage_cont_table", "financial_tables",
        "3-page scanned financial balance table with repeated headers and right-aligned currency columns",
        rel22,
        [("title", "2026年度资产负债科目余额明细表")],
        ["库存现金", "5,094,600.00", "固定资产", "9,160,000.00", "应付职工薪酬", "10,000,000.00", "主营业务收入"],
        tables=[to_gt_table([hdr22] + c) for c in pages_rows22],
        structure={"min_tables": 1, "min_pages": 1, "max_pages": 3},
    ))

    # 23: 3-page mixed orientation (Portrait -> Landscape wide table -> Portrait)
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p1)
    p1.insert_text((56, 70), "一、年度审计总体意见（竖版首页）", fontname="yhb", fontsize=15)
    b23_1 = "我们审计了星辰制造股份有限公司2026年度财务报表，认为合并报表在所有重大方面按照企业会计准则公允反映了公司财务状况。第2页附横向季度明细表。"
    p1.insert_textbox(fitz.Rect(56, 108, 538, 220), b23_1, fontname="yh", fontsize=11, lineheight=1.55)

    p2 = doc.new_page(width=842, height=595)
    register_pdf_fonts(p2)
    p2.insert_text((48, 54), "二、分产品季度毛利横向明细表（横版插页）", fontname="yhb", fontsize=14)
    tbl23 = [
        ["产品系列", "Q1收入", "Q2收入", "Q3收入", "Q4收入", "年度毛利", "毛利率"],
        ["工业视觉套件", "820.0", "910.0", "1,040.0", "1,180.0", "1,659.0", "42.0%"],
        ["边缘计算网关", "640.0", "705.0", "790.0", "885.0", "1,147.6", "38.0%"],
        ["文档解析引擎", "410.0", "485.0", "560.0", "695.0", "1,333.0", "62.0%"],
    ]
    draw_pdf_table(p2, 48, 82, [130, 96, 96, 96, 96, 110, 98], [30] * 4, tbl23, header_rows=1, right_align_cols={1, 2, 3, 4, 5, 6})

    p3 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p3)
    p3.insert_text((56, 70), "三、审计师声明与签章（竖版末页）", fontname="yhb", fontsize=15)
    b23_3 = "本审计报告仅供董事会及监管机构备案使用，未经书面授权不得摘录或用于其他商业用途。签字注册会计师：周立明、许佳怡。"
    p3.insert_textbox(fitz.Rect(56, 108, 538, 220), b23_3, fontname="yh", fontsize=11, lineheight=1.55)
    imgs23 = [add_paper_grain(im, rng) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel23 = save_pdf_case("financial_tables", "23_finance_mixed_orient_pages", imgs23)
    cases.append(make_case(
        "23_finance_mixed_orient_pages", "financial_tables",
        "3-page mixed Portrait -> Landscape wide table -> Portrait financial audit report",
        rel23,
        [("title", "一、年度审计总体意见（竖版首页）"), ("text", b23_1),
         ("title", "二、分产品季度毛利横向明细表（横版插页）"),
         ("title", "三、审计师声明与签章（竖版末页）"), ("text", b23_3)],
        ["年度审计总体意见", "星辰制造", "工业视觉套件", "62.0%", "审计师声明", "周立明"],
        tables=[to_gt_table(tbl23)],
        structure={"min_tables": 1, "min_pages": 3, "max_pages": 3, "forbid_split_spread": True},
    ))

    # 24: Scanned 3-line booktabs table + pure borderless space-aligned table
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p1)
    p1.insert_text((52, 60), "关键财务比率分析（三线表）", fontname="yhb", fontsize=15)
    tbl24_1 = [
        ["财务指标", "2024年", "2025年", "2026年", "变动趋势"],
        ["营业净利率", "14.2%", "15.8%", "17.4%", "持续上升"],
        ["资产负债率", "46.5%", "43.1%", "39.8%", "结构优化"],
        ["净资产收益率", "18.6%", "20.1%", "22.3%", "稳健增长"],
        ["研发费用占比", "8.4%", "9.6%", "11.2%", "加大投入"],
    ]
    draw_three_line_table(p1, 52, 92, [130, 82, 82, 82, 110], tbl24_1, row_h=26)
    p1.insert_text((52, 260), "点评：近三年盈利质量与研发投入强度同步提升，现金流保持健康充裕。", fontname="yh", fontsize=10.5)

    p2 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p2)
    p2.insert_text((52, 60), "重点城市营收分布（纯无线空格对齐表）", fontname="yhb", fontsize=15)
    tbl24_2 = [
        ["城市", "2025营收", "2026营收", "同比增速"],
        ["上海", "24,600", "28,900", "+17.5%"],
        ["北京", "21,300", "24,800", "+16.4%"],
        ["深圳", "19,800", "23,400", "+18.2%"],
        ["杭州", "14,200", "16,900", "+19.0%"],
        ["成都", "11,500", "13,200", "+14.8%"],
    ]
    wxs = [60, 185, 315, 445]
    for ri, row in enumerate(tbl24_2):
        ry = 108 + ri * 28
        for cx, val in zip(wxs, row):
            p2.insert_text((cx, ry), val, fontname="yhb" if ri == 0 else "yh", fontsize=10.5)
    p2.insert_text((52, 310), "说明：上表未绘制任何横竖边框线，完全依靠列坐标对齐排版。", fontname="yh", fontsize=10.5)
    imgs24 = [add_paper_grain(im, rng) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel24 = save_pdf_case("financial_tables", "24_finance_3line_and_wireless", imgs24)
    cases.append(make_case(
        "24_finance_3line_and_wireless", "financial_tables",
        "2-page scanned report combining academic 3-line booktabs table and pure borderless aligned table",
        rel24,
        [("title", "关键财务比率分析（三线表）"), ("text", "点评：近三年盈利质量与研发投入强度同步提升，现金流保持健康充裕。"),
         ("title", "重点城市营收分布（纯无线空格对齐表）"), ("text", "说明：上表未绘制任何横竖边框线，完全依靠列坐标对齐排版。")],
        ["关键财务比率", "营业净利率", "22.3%", "研发费用占比", "纯无线空格对齐表", "28,900", "+19.0%"],
        tables=[to_gt_table(tbl24_1), to_gt_table(tbl24_2)],
        structure={"min_tables": 1, "min_pages": 2, "max_pages": 2},
    ))

    # -------------------------------------------------------------------------
    # Category 9: Legal Contracts & Tender RFPs (25 - 26)
    # -------------------------------------------------------------------------
    # 25: 2-page legal contract with cross-page split paragraph + nested clauses + signature block
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p1)
    t25 = "软件技术开发与授权许可合同"
    p1.insert_text((155, 68), t25, fontname="hei", fontsize=17)
    p1.insert_text((56, 108), "甲方（委托方）：星辰工业数据有限公司", fontname="song", fontsize=11.5)
    p1.insert_text((56, 134), "乙方（开发方）：云帆智能软件科技有限公司", fontname="song", fontsize=11.5)
    p1.insert_text((56, 174), "第一条 合作内容与交付标准", fontname="hei", fontsize=12.5)
    c25_1 = "1.1 乙方应按照附件技术规格书完成离线文档识别引擎的定制开发、单元测试与现场部署。"
    c25_2 = "1.2 交付成果应包含可执行程序、模型校验清单及完整运维手册，并通过甲方组织的连续七日稳定性压测。"
    p1.insert_textbox(fitz.Rect(56, 194, 538, 255), c25_1, fontname="song", fontsize=11, lineheight=1.6)
    p1.insert_textbox(fitz.Rect(56, 260, 538, 325), c25_2, fontname="song", fontsize=11, lineheight=1.6)
    p1.insert_text((56, 670), "第二条 保密义务与知识产权归属", fontname="hei", fontsize=12.5)
    split_a = "2.1 双方对在履行本合同过程中知悉的对方商业秘密、技术源代码、客户业务样本及报价方案均负有严格保密义务，未经权利方事先书面同意，任何一方不得向第三方披露、"
    p1.insert_textbox(fitz.Rect(56, 694, 538, 790), split_a, fontname="song", fontsize=11, lineheight=1.65)

    p2 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p2)
    split_b = "复制或用于本合同约定之外的任何用途。保密期限自本合同生效之日起五年内持续有效，不因本合同提前解除或终止而失效。"
    p2.insert_textbox(fitz.Rect(56, 68, 538, 155), split_b, fontname="song", fontsize=11, lineheight=1.65)
    p2.insert_text((56, 210), "第三条 签字与盖章", fontname="hei", fontsize=12.5)
    p2.insert_text((56, 258), "甲方授权代表：________________", fontname="song", fontsize=11)
    p2.insert_text((320, 258), "乙方授权代表：________________", fontname="song", fontsize=11)
    p2.insert_text((56, 294), "签署日期：2026年12月15日", fontname="song", fontsize=11)
    p2.insert_text((320, 294), "签署日期：2026年12月15日", fontname="song", fontsize=11)
    imgs25 = [add_paper_grain(im, rng) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel25 = save_pdf_case("legal_rfp", "25_legal_contract_crosspage_para", imgs25)
    cases.append(make_case(
        "25_legal_contract_crosspage_para", "legal_rfp",
        "2-page commercial contract with cross-page split paragraph, nested clauses, and signature block",
        rel25,
        [("title", t25),
         ("text", "甲方（委托方）：星辰工业数据有限公司"), ("text", "乙方（开发方）：云帆智能软件科技有限公司"),
         ("title", "第一条 合作内容与交付标准"), ("text", c25_1), ("text", c25_2),
         ("title", "第二条 保密义务与知识产权归属"), ("text", split_a + split_b),
         ("title", "第三条 签字与盖章"), ("text", "甲方授权代表 乙方授权代表 签署日期：2026年12月15日")],
        ["软件技术开发与授权许可合同", "星辰工业数据", "第一条", "1.1", "第二条", "严格保密义务", "五年内持续有效", "2026年12月15日"],
        structure={"min_headings": 3, "min_pages": 1, "max_pages": 2},
    ))

    # 26: Dense tender RFP specification with running header/footer + requirement matrix + bold lead-ins
    doc = fitz.open()
    tbl26 = [
        ["编号", "功能需求项", "优先级", "验收标准"],
        ["REQ-01", "离线扫描PDF整页转Word", "必须", "支持多栏、表格、图片与公式"],
        ["REQ-02", "加密电子PDF自动解密直取", "必须", "毫秒级提取零误差"],
        ["REQ-03", "水印印章智能干扰抑制", "重要", "保留正文且不误擦浅色字"],
        ["REQ-04", "原生可编辑Word图表还原", "重要", "柱折饼图内嵌xlsx数据表"],
    ]
    for pi in range(2):
        p = doc.new_page(width=595, height=842)
        register_pdf_fonts(p)
        p.insert_text((52, 40), "招标文件编号：ZB-2026-0912  文档智能解析系统采购项目", fontname="yh", fontsize=8.8, color=(0.45, 0.45, 0.45))
        p.draw_line((52, 46), (543, 46), color=(0.75, 0.75, 0.75), width=0.6)
        p.insert_text((270, 814), f"第 {pi + 1} 页", fontname="yh", fontsize=8.8, color=(0.45, 0.45, 0.45))
        if pi == 0:
            p.insert_text((52, 82), "第五章 技术规格与商务响应要求", fontname="yhb", fontsize=15)
            p.insert_text((52, 118), "技术要求：", fontname="yhb", fontsize=10.5)
            p.insert_text((108, 118), "投标产品须完全支持纯离线内网环境部署，不得存在任何隐藏云端回传接口。", fontname="yh", fontsize=10.5)
            p.insert_text((52, 146), "验收标准：", fontname="yhb", fontsize=10.5)
            p.insert_text((108, 146), "采购人将使用包含公文、财报、论文与退化扫描件的综合验证集进行盲测。", fontname="yh", fontsize=10.5)
            draw_pdf_table(p, 52, 178, [68, 172, 62, 188], [28] * 5, tbl26, header_rows=1)
        else:
            p.insert_text((52, 82), "第六章 售后服务与质保承诺", fontname="yhb", fontsize=15)
            p.insert_textbox(
                fitz.Rect(52, 114, 543, 240),
                "质保期限：自项目终验合格之日起提供不少于三年的免费版本升级、缺陷修复与7×24小时技术响应服务。对于重大安全漏洞，中标方须在24小时内发布离线补丁包。",
                fontname="yh", fontsize=10.5, lineheight=1.6,
            )
    imgs26 = [add_paper_grain(im, rng) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel26 = save_pdf_case("legal_rfp", "26_rfp_tender_dense_clauses", imgs26)
    cases.append(make_case(
        "26_rfp_tender_dense_clauses", "legal_rfp",
        "2-page tender RFP spec with running header/footer, bold lead-ins, and requirement matrix table",
        rel26,
        [("title", "第五章 技术规格与商务响应要求"),
         ("text", "技术要求：投标产品须完全支持纯离线内网环境部署，不得存在任何隐藏云端回传接口。"),
         ("text", "验收标准：采购人将使用包含公文、财报、论文与退化扫描件的综合验证集进行盲测。"),
         ("title", "第六章 售后服务与质保承诺"),
         ("text", "质保期限：自项目终验合格之日起提供不少于三年的免费版本升级、缺陷修复与7×24小时技术响应服务。对于重大安全漏洞，中标方须在24小时内发布离线补丁包。")],
        ["技术规格", "技术要求", "REQ-01", "REQ-04", "售后服务", "三年", "离线补丁包"],
        tables=[to_gt_table(tbl26)],
        structure={"min_tables": 1, "min_headings": 2, "has_header_or_footer": True, "min_pages": 2, "max_pages": 2},
    ))

    # -------------------------------------------------------------------------
    # Category 10: Extreme Physical Scan Degradations (27 - 31)
    # -------------------------------------------------------------------------
    def build_degrad_base(title_str: str):
        doc = fitz.open()
        p = doc.new_page(width=595, height=842)
        register_pdf_fonts(p)
        p.insert_text((56, 68), title_str, fontname="yhb", fontsize=15.5)
        b1 = "本页面用于验证在极端物理退化条件下的整页扫描转Word鲁棒性。系统应当自动识别页面方向与几何畸变，并在校正后准确提取正文段落及下方结构化数据表。"
        p.insert_textbox(fitz.Rect(56, 102, 538, 188), b1, fontname="yh", fontsize=11, lineheight=1.55)
        tbl = [
            ["设备编号", "运行区域", "温度(℃)", "状态"],
            ["DEV-101", "一号车间", "36.5", "正常"],
            ["DEV-102", "二号车间", "38.2", "正常"],
            ["DEV-103", "三号车间", "41.8", "预警"],
        ]
        draw_pdf_table(p, 56, 206, [115, 130, 115, 115], [30] * 4, tbl, header_rows=1)
        b2 = "核验结论：所有关键设备编号与运行参数均应完整还原，不出现乱码或错行。"
        p.insert_text((56, 362), b2, fontname="yh", fontsize=10.8)
        arr = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
        doc.close()
        return arr, [("title", title_str), ("text", b1), ("text", b2)], tbl

    # 27: 90 deg CW rotation
    im27, blk27, tbl27 = build_degrad_base("旋转扫描鲁棒性测试（顺时针90度）")
    im27_r = cv2.rotate(im27, cv2.ROTATE_90_CLOCKWISE)
    rel27 = save_pdf_case("phys_degrad", "27_degrad_rot90_cw", [im27_r])
    cases.append(make_case(
        "27_degrad_rot90_cw", "phys_degrad",
        "90-degree clockwise rotated scanned page with prose + bordered table",
        rel27, blk27, ["顺时针90度", "DEV-101", "一号车间", "DEV-103", "预警", "核验结论"],
        tables=[to_gt_table(tbl27)], structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 28: 180 deg upside down
    im28, blk28, tbl28 = build_degrad_base("倒置扫描鲁棒性测试（旋转180度）")
    im28_r = cv2.rotate(im28, cv2.ROTATE_180)
    rel28 = save_pdf_case("phys_degrad", "28_degrad_rot180_upsidedown", [im28_r])
    cases.append(make_case(
        "28_degrad_rot180_upsidedown", "phys_degrad",
        "180-degree upside-down scanned page with prose + bordered table",
        rel28, blk28, ["旋转180度", "DEV-101", "二号车间", "41.8", "预警"],
        tables=[to_gt_table(tbl28)], structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 29: 270 deg CCW rotation
    im29, blk29, tbl29 = build_degrad_base("逆向旋转扫描鲁棒性测试（逆时针90度）")
    im29_r = cv2.rotate(im29, cv2.ROTATE_90_COUNTERCLOCKWISE)
    rel29 = save_pdf_case("phys_degrad", "29_degrad_rot270_ccw", [im29_r])
    cases.append(make_case(
        "29_degrad_rot270_ccw", "phys_degrad",
        "270-degree counter-clockwise rotated scanned page with prose + bordered table",
        rel29, blk29, ["逆时针90度", "DEV-101", "三号车间", "38.2", "核验结论"],
        tables=[to_gt_table(tbl29)], structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 30: Heavy -3.6deg skew + black flatbed scanner lid border + heavy copier speckles
    im30, blk30, tbl30 = build_degrad_base("重度偏斜与黑边噪点扫描测试")
    im30_d = apply_salt_pepper(apply_lid_border(apply_skew(im30, -3.6)), rng, density=0.0028)
    rel30 = save_pdf_case("phys_degrad", "30_degrad_heavy_skew_lid_border", [im30_d])
    cases.append(make_case(
        "30_degrad_heavy_skew_lid_border", "phys_degrad",
        "Heavy -3.6deg skew + dark flatbed scanner lid borders + salt-and-pepper copier speckles",
        rel30, blk30, ["重度偏斜与黑边噪点", "DEV-101", "DEV-102", "DEV-103", "预警"],
        tables=[to_gt_table(tbl30)], structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 31: Smartphone photo perspective keystone + uneven directional shadow + slight blur + JPEG Q=65
    im31, blk31, tbl31 = build_degrad_base("手机拍照梯形透视与阴影光照测试")
    im31_p = apply_perspective_phone(im31)
    rel31 = save_pdf_case("phys_degrad", "31_degrad_phone_photo_shadow_blur", [im31_p], q=65)
    cases.append(make_case(
        "31_degrad_phone_photo_shadow_blur", "phys_degrad",
        "Smartphone photo with trapezoidal perspective keystone, uneven shadow, slight blur & JPEG Q=65",
        rel31, blk31, ["手机拍照梯形透视", "DEV-101", "一号车间", "DEV-103", "核验结论"],
        tables=[to_gt_table(tbl31)], structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # -------------------------------------------------------------------------
    # Category 11: Low-DPI Blurry & Faded Low-Contrast Scans (32 - 33)
    # -------------------------------------------------------------------------
    # 32: Low-DPI 130 DPI soft/blurry fax scan
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t32 = "低分辨率传真件清晰度恢复测试（130 DPI）"
    b32 = "老旧传真机与便携式扫描仪生成的低分文件通常伴随笔画粘连与轻微失焦模糊。本样本以130 DPI栅格化并叠加轻度高斯模糊，检验超分预处理与小字号文本召回率。"
    tbl32 = [
        ["批次号", "产品型号", "抽检数", "不良数", "结论"],
        ["B202601", "XK-300", "200", "1", "放行"],
        ["B202602", "XK-500", "150", "0", "放行"],
        ["B202603", "XK-800", "180", "4", "返工"],
    ]
    p.insert_text((52, 64), t32, fontname="yhb", fontsize=14.5)
    p.insert_textbox(fitz.Rect(52, 98, 540, 180), b32, fontname="yh", fontsize=9.8, lineheight=1.5)
    draw_pdf_table(p, 52, 198, [96, 100, 88, 88, 96], [26] * 4, tbl32, header_rows=1, fs_body=9.0, fs_hdr=9.2)
    img32 = rasterize_fitz_doc(doc, dpi=130)[0]
    doc.close()
    img32 = cv2.GaussianBlur(add_paper_grain(img32, rng, sigma=3.0), (3, 3), 0.65)
    rel32 = save_pdf_case("low_quality", "32_degrad_lowdpi_130_blur", [img32], q=75)
    cases.append(make_case(
        "32_degrad_lowdpi_130_blur", "low_quality",
        "Low-resolution 130 DPI blurry fax-like scan with 9pt prose and bordered table",
        rel32, [("title", t32), ("text", b32)],
        ["低分辨率传真件", "130 DPI", "B202601", "XK-500", "B202603", "返工"],
        tables=[to_gt_table(tbl32)], structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 33: Faded low-contrast aging photocopy (washed-out gray ink on warm yellowish paper)
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t33 = "褪色低对比度陈旧复印件还原测试"
    b33 = "长期存放的热敏票据与碳粉不足的旧复印件常呈现泛黄底色与浅灰字迹，对比度不足正常文档的一半。预处理环节应当通过自适应对比度拉伸恢复清晰字形。"
    tbl33 = [
        ["档案盒号", "保管期限", "卷内页数", "密级"],
        ["ARC-019", "永久", "142", "公开"],
        ["ARC-020", "30年", "98", "内部"],
        ["ARC-021", "10年", "64", "公开"],
    ]
    p.insert_text((56, 68), t33, fontname="hei", fontsize=15.5, color=(0.54, 0.53, 0.50))
    p.insert_textbox(fitz.Rect(56, 108, 538, 198), b33, fontname="song", fontsize=11, lineheight=1.6, color=(0.56, 0.55, 0.52))
    draw_pdf_table(
        p, 56, 214, [115, 115, 115, 115], [28] * 4, tbl33, header_rows=1,
        header_fill=(0.94, 0.92, 0.87), border_color=(0.64, 0.62, 0.58), text_color=(0.55, 0.54, 0.50),
    )
    img33 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng, tint=(242, 236, 222), sigma=4.2)
    doc.close()
    rel33 = save_pdf_case("low_quality", "33_degrad_faded_low_contrast", [img33])
    cases.append(make_case(
        "33_degrad_faded_low_contrast", "low_quality",
        "Faded low-contrast aging photocopy (grayish ink ~140 on yellowish paper 236)",
        rel33, [("title", t33), ("text", b33)],
        ["褪色低对比度", "热敏票据", "ARC-019", "永久", "ARC-021", "64"],
        tables=[to_gt_table(tbl33)], structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # -------------------------------------------------------------------------
    # Category 12: Forms, Asymmetric Merges, Stamps & Heavy Watermarks (34 - 35)
    # -------------------------------------------------------------------------
    # 34: Asymmetric merged inspection form + overlapping red seal + blue approval stamp
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t34 = "特种设备年度安全检验登记表"
    p.insert_text((162, 62), t34, fontname="yhb", fontsize=16)
    tbl34 = [
        ["使用单位", "华瑞精密装备制造有限公司", "", "设备代码", "TS-2026-8841"],
        ["设备类别", "桥式起重机", "额定载荷", "20吨", "制造年份：2023"],
        ["检验项目", "主梁挠度检测", "实测数值", "4.2 mm", "合格"],
        ["", "制动器可靠性测试", "制动滑移", "0.08 m", "合格"],
        ["", "电气绝缘电阻测定", "绝缘阻值", "12.5 MΩ", "合格"],
        ["综合结论", "经现场检验，该设备各项安全技术指标符合国家规范，准予继续投入使用。", "", "", ""],
    ]
    m34 = [(0, 1, 0, 2), (2, 0, 4, 0), (5, 1, 5, 4)]
    draw_pdf_table(
        p, 48, 96, [85, 145, 80, 90, 100], [32, 32, 30, 30, 30, 46], tbl34,
        merges=m34, header_rows=0, header_fill=None,
    )
    p.insert_text((48, 336), "检验机构：省特种设备安全检测研究院        检验日期：2026年11月28日", fontname="yh", fontsize=10.5)
    img34 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    img34 = overlay_red_seal(img34, cx=1220, cy=730, radius=118, org="特种设备检测研究院", tag="检验专用章")
    img34 = overlay_blue_stamp(img34, x0=940, y0=880, w=230, h=82, text="已复核 2026.11")
    rel34 = save_pdf_case("forms_interference", "34_form_asymmetric_merges_seal", [img34])
    cases.append(make_case(
        "34_form_asymmetric_merges_seal", "forms_interference",
        "Asymmetric merged inspection form with overlapping red circular seal and blue rectangular stamp",
        rel34,
        [("title", t34), ("text", "检验机构：省特种设备安全检测研究院 检验日期：2026年11月28日")],
        ["特种设备年度安全检验", "华瑞精密装备", "TS-2026-8841", "桥式起重机", "4.2", "准予继续投入使用"],
        tables=[to_gt_table(tbl34, m34)],
        structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
    ))

    # 35: Heavy multi-row tiled diagonal watermark over prose + 5-column table
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    t35 = "核心供应链成本核算与采购基准表"
    b35 = "本表汇总2026年第四季度主要元器件招标基准单价与安全库存天数，用于财务部成本核算复核与年度预算编制。"
    tbl35 = [
        ["物料编码", "元器件名称", "基准单价(元)", "安全库存(天)", "主力供应商"],
        ["MAT-201", "工业级主控芯片", "128.50", "45", "芯华电子"],
        ["MAT-202", "高速工业相机模组", "860.00", "30", "明视光学"],
        ["MAT-203", "高精度伺服驱动器", "1,420.00", "35", "汇川机电"],
        ["MAT-204", "全金属防尘机箱", "215.00", "20", "宏达钣金"],
        ["MAT-205", "宽温固态存储模块", "345.00", "40", "长存科技"],
    ]
    p.insert_text((52, 66), t35, fontname="yhb", fontsize=15.5)
    p.insert_textbox(fitz.Rect(52, 102, 540, 168), b35, fontname="yh", fontsize=11, lineheight=1.55)
    draw_pdf_table(p, 52, 186, [85, 138, 92, 92, 85], [30] * 6, tbl35, header_rows=1, right_align_cols={2, 3})
    b35_2 = "复核说明：以上价格均含13%增值税，有效周期至2027年3月31日。"
    p.insert_text((52, 400), b35_2, fontname="yh", fontsize=10.5)
    img35 = add_paper_grain(rasterize_fitz_doc(doc, dpi=200)[0], rng)
    doc.close()
    img35 = overlay_tiled_watermark(img35, "绝密文件 禁止外泄", color=(180, 168, 174, 122), font_size=56, step_x=520, step_y=330, angle=30)
    rel35 = save_pdf_case("forms_interference", "35_heavy_tiled_watermark_grid", [img35])
    cases.append(make_case(
        "35_heavy_tiled_watermark_grid", "forms_interference",
        "Dense tiled diagonal watermark over prose + 5-column bordered table (high recall + 0 leaked watermark tokens)",
        rel35, [("title", t35), ("text", b35), ("text", b35_2)],
        ["核心供应链成本核算", "MAT-201", "128.50", "明视光学", "1,420.00", "MAT-205", "13%增值税"],
        forbidden=["绝密文件", "禁止外泄"],
        tables=[to_gt_table(tbl35)],
        structure={"min_tables": 1, "min_pages": 1, "max_pages": 1},
        extra_args=["--enhance-watermark"],
    ))

    # -------------------------------------------------------------------------
    # Category 13: Long 6-Page Enterprise Annual Report (36)
    # -------------------------------------------------------------------------
    doc = fitz.open()
    blocks36: list[tuple[str, str]] = []
    # Page 1: Cover
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    p.draw_rect(fitz.Rect(0, 0, 595, 220), color=None, fill=(0.09, 0.22, 0.42))
    p.insert_text((56, 118), "星辰智造 2026 年度综合运营报告", fontname="yhb", fontsize=23, color=(1, 1, 1))
    p.insert_text((56, 162), "ANNUAL OPERATIONS & DIGITAL TRANSFORMATION REPORT", fontname="tm", fontsize=11, color=(0.82, 0.90, 0.98))
    p.insert_text((56, 680), "发布部门：集团战略发展部与财务中心", fontname="yh", fontsize=12)
    p.insert_text((56, 712), "报告日期：2026年12月", fontname="yh", fontsize=11, color=(0.35, 0.35, 0.35))
    blocks36 += [("title", "星辰智造 2026 年度综合运营报告"), ("text", "发布部门：集团战略发展部与财务中心")]

    def add_running_hf(pg: fitz.Page, pno: int) -> None:
        pg.insert_text((52, 36), "星辰智造 2026 年度综合运营报告", fontname="yh", fontsize=8.5, color=(0.48, 0.48, 0.48))
        pg.draw_line((52, 42), (543, 42), color=(0.78, 0.78, 0.78), width=0.5)
        pg.insert_text((272, 814), f"第 {pno} 页", fontname="yh", fontsize=8.5, color=(0.48, 0.48, 0.48))

    # Page 2: TOC
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    add_running_hf(p, 2)
    p.insert_text((52, 82), "目录概览", fontname="yhb", fontsize=16)
    t36_items = [("一、年度经营综述", "3"), ("二、核心财务数据表", "4"), ("三、续表与区域业绩", "5"), ("四、增长趋势与展望", "6")]
    yy = 128
    for lbl, pgno in t36_items:
        p.insert_text((62, yy), lbl, fontname="yh", fontsize=11.5)
        dx = 210
        while dx < 500:
            p.insert_text((dx, yy), ".", fontname="tm", fontsize=10)
            dx += 6
        p.insert_text((512, yy), pgno, fontname="tm", fontsize=11)
        blocks36.append(("text", f"{lbl} {pgno}"))
        yy += 34

    # Page 3: 2-Column Executive Summary + Footnote
    p = doc.new_page(width=595, height=842)
    register_pdf_fonts(p)
    add_running_hf(p, 3)
    p.insert_text((52, 78), "一、年度经营综述", fontname="yhb", fontsize=15)
    e36_l = "2026年公司克服宏观波动，全年营业收入同比增长18.6%，智能制造软件板块成为第一增长引擎。各项研发投入持续向离线文档解析与工业视觉聚焦。"
    e36_r = "在交付效率方面，通过引入自动化测试门禁与本地硬件异构调度，单客户平均部署周期缩短40%，客户复购率创近五年新高[1]。"
    p.insert_textbox(fitz.Rect(52, 108, 286, 360), e36_l, fontname="yh", fontsize=10, lineheight=1.55)
    p.insert_textbox(fitz.Rect(309, 108, 543, 360), e36_r, fontname="yh", fontsize=10, lineheight=1.55)
    p.draw_line((52, 720), (200, 720), color=(0.2, 0.2, 0.2), width=0.7)
    p.insert_text((52, 742), "[1] 客户复购率统计口径涵盖所有签署年度维保协议的企业级客户。", fontname="yh", fontsize=9)
    blocks36 += [("title", "一、年度经营综述"), ("text", e36_l), ("text", e36_r)]

    # Page 4 & 5: Two-page financial table
    tbl36_a = [
        ["业务板块", "2025营收(万)", "2026营收(万)", "同比增幅"],
        ["智能文档解析", "12,400", "16,800", "+35.5%"],
        ["工业视觉质检", "18,200", "21,100", "+15.9%"],
        ["数据中台底座", "9,800", "11,200", "+14.3%"],
    ]
    tbl36_b = [
        ["业务板块", "2025营收(万)", "2026营收(万)", "同比增幅"],
        ["云边协同网关", "7,600", "8,900", "+17.1%"],
        ["运维技术服务", "6,500", "7,400", "+13.8%"],
        ["集团合计", "54,500", "65,400", "+20.0%"],
    ]
    p4 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p4)
    add_running_hf(p4, 4)
    p4.insert_text((52, 78), "二、核心财务数据表", fontname="yhb", fontsize=15)
    draw_pdf_table(p4, 52, 110, [145, 115, 115, 105], [30] * 4, tbl36_a, header_rows=1, right_align_cols={1, 2, 3})
    blocks36.append(("title", "二、核心财务数据表"))

    p5 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p5)
    add_running_hf(p5, 5)
    p5.insert_text((52, 78), "三、续表与区域业绩", fontname="yhb", fontsize=15)
    draw_pdf_table(p5, 52, 110, [145, 115, 115, 105], [30] * 4, tbl36_b, header_rows=1, right_align_cols={1, 2, 3})
    blocks36.append(("title", "三、续表与区域业绩"))

    # Page 6: Editable Vertical Bar Chart + Closing Outlook
    p6 = doc.new_page(width=595, height=842)
    register_pdf_fonts(p6)
    add_running_hf(p6, 6)
    p6.insert_text((52, 78), "四、增长趋势与2027年展望", fontname="yhb", fontsize=15)
    bx0, by0, bx1, by1 = 88, 116, 515, 330
    for v in range(0, 81, 20):
        yy = by1 - (v / 80.0) * (by1 - by0)
        p6.draw_line((bx0, yy), (bx1, yy), color=(0.86, 0.86, 0.86), width=0.5)
        p6.insert_text((bx0 - 26, yy + 3), str(v), fontname="yh", fontsize=8.5)
    p6.draw_line((bx0, by0), (bx0, by1), color=(0.2, 0.2, 0.2), width=1.0)
    p6.draw_line((bx0, by1), (bx1, by1), color=(0.2, 0.2, 0.2), width=1.0)
    yrs = ["2023", "2024", "2025", "2026"]
    vals = [36, 45, 54.5, 65.4]
    bstep = (bx1 - bx0) / 4.0
    for i, (yr, val) in enumerate(zip(yrs, vals)):
        cx = bx0 + bstep * (i + 0.5)
        hb = (val / 80.0) * (by1 - by0)
        p6.draw_rect(fitz.Rect(cx - 24, by1 - hb, cx + 24, by1), color=None, fill=(0.18, 0.48, 0.80))
        p6.insert_text((cx - 14, by1 + 16), yr, fontname="yh", fontsize=9.5)
    out36 = "展望2027年，公司将持续深化多模态离线文档重建能力，力争整体营收突破800百万元大关。"
    p6.insert_text((52, 396), out36, fontname="yh", fontsize=11)
    blocks36 += [("title", "四、增长趋势与2027年展望"), ("text", out36)]

    imgs36 = [add_paper_grain(im, rng, sigma=2.5) for im in rasterize_fitz_doc(doc, dpi=200)]
    doc.close()
    rel36 = save_pdf_case("long_multipage", "36_long_6page_enterprise_report", imgs36)
    cases.append(make_case(
        "36_long_6page_enterprise_report", "long_multipage",
        "Full 6-page enterprise annual report: Cover + TOC + 2-col Brief + Footnote + 2-page Table + Bar Chart + Running HF",
        rel36, blocks36,
        ["星辰智造", "目录概览", "年度经营综述", "智能文档解析", "65,400", "+20.0%", "突破800百万元"],
        tables=[to_gt_table(tbl36_a), to_gt_table(tbl36_b)],
        charts=[{"type": "bar"}],
        structure={"min_tables": 1, "min_charts": 1, "min_headings": 4, "has_header_or_footer": True, "has_toc_tabs": True, "min_pages": 5, "max_pages": 6},
    ))

    return cases


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Generate 36-case commercial scanned PDF-to-Word stress suite.")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    args = ap.parse_args()

    out_root = pathlib.Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cases = build_all_cases(out_root, args.seed)
    manifest = {
        "suite": "docx_scan",
        "source": "Snap2Excel-PP Commercial Scanned Word Stress Suite (36 docs / 13 categories)",
        "seed": args.seed,
        "total_cases": len(cases),
        "cases": cases,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cats = {}
    for c in cases:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    print(f"[done] generated {len(cases)} commercial scanned PDFs across {len(cats)} categories -> {manifest_path}", flush=True)
    for k, v in cats.items():
        print(f"  - {k:20s}: {v} case(s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
