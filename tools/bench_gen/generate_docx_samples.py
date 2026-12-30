import math
import os
import io
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = str(ROOT / "verify" / "benchmarks" / "private" / "docx_suite")
os.makedirs(OUT, exist_ok=True)

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_SIMHEI = r"C:\Windows\Fonts\simhei.ttf"
FONT_SIMSUN = r"C:\Windows\Fonts\simsun.ttc"


def register_fonts(page):
    page.insert_font(fontname="yh", fontfile=FONT_REG)
    page.insert_font(fontname="yhb", fontfile=FONT_BOLD)
    page.insert_font(fontname="hei", fontfile=FONT_SIMHEI)


def make_banner_png(w=900, h=260, title="Snap2Excel-PP 智能文档重建", sub="2026 年度技术架构示意"):
    img = Image.new("RGB", (w, h), (22, 54, 92))
    draw = ImageDraw.Draw(img)
    # Gradient bars
    for y in range(h):
        r = int(22 + (46 - 22) * y / h)
        g = int(54 + (117 - 54) * y / h)
        b = int(92 + (182 - 92) * y / h)
        draw.line([(0, y), (w, y)], fill=(r, g, b))
    # Decorative cards
    draw.rounded_rectangle([30, 30, w - 30, h - 30], radius=16, outline=(180, 215, 250), width=3)
    draw.ellipse([w - 210, 45, w - 65, 190], fill=(242, 169, 59), outline=(255, 235, 190), width=4)
    draw.rectangle([w - 170, 95, w - 105, 140], fill=(255, 255, 255))
    try:
        f1 = ImageFont.truetype(FONT_BOLD, 42)
        f2 = ImageFont.truetype(FONT_REG, 24)
    except Exception:
        f1 = ImageFont.load_default()
        f2 = f1
    draw.text((65, 70), title, fill=(255, 255, 255), font=f1)
    draw.text((65, 145), sub, fill=(215, 235, 255), font=f2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_diagram_png(w=640, h=280):
    img = Image.new("RGB", (w, h), (248, 250, 253))
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, w - 3, h - 3], outline=(190, 205, 225), width=2)
    try:
        fb = ImageFont.truetype(FONT_BOLD, 22)
        fr = ImageFont.truetype(FONT_REG, 18)
    except Exception:
        fb = ImageFont.load_default()
        fr = fb
    boxes = [
        (35, 95, 195, 185, (41, 108, 178), "PDF / 图像输入"),
        (240, 95, 405, 185, (46, 139, 87), "版面与表格解析"),
        (450, 95, 605, 185, (196, 98, 45), "Word / Excel 输出"),
    ]
    for x0, y0, x1, y1, col, label in boxes:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=col)
        draw.text((x0 + 16, y0 + 34), label, fill=(255, 255, 255), font=fr)
    # Arrows
    for ax in (195, 405):
        draw.line([(ax + 4, 140), (ax + 40, 140)], fill=(80, 90, 105), width=4)
        draw.polygon([(ax + 42, 140), (ax + 30, 132), (ax + 30, 148)], fill=(80, 90, 105))
    draw.text((35, 28), "处理管线示意图（嵌入式位图）", fill=(30, 45, 70), font=fb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def draw_vector_table(page, x0, y0, col_widths, row_heights, data, merges=None, header_rows=1):
    """Draw a clean bordered vector table with optional merges: [(r0, c0, r1, c1)]."""
    merges = merges or []
    nrows = len(row_heights)
    ncols = len(col_widths)
    xs = [x0]
    for w in col_widths:
        xs.append(xs[-1] + w)
    ys = [y0]
    for h in row_heights:
        ys.append(ys[-1] + h)

    # Header fill
    if header_rows > 0:
        page.draw_rect(fitz.Rect(xs[0], ys[0], xs[-1], ys[header_rows]), color=None, fill=(0.90, 0.94, 0.98))

    # Build covered map
    covered = set()
    merge_map = {}
    for r0, c0, r1, c1 in merges:
        merge_map[(r0, c0)] = (r1, c1)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if (r, c) != (r0, c0):
                    covered.add((r, c))

    # Draw outer & inner lines respecting merges
    for r in range(nrows):
        for c in range(ncols):
            if (r, c) in covered:
                continue
            r1, c1 = merge_map.get((r, c), (r, c))
            rect = fitz.Rect(xs[c], ys[r], xs[c1 + 1], ys[r1 + 1])
            page.draw_rect(rect, color=(0.25, 0.25, 0.25), width=0.8)
            txt = data[r][c] if r < len(data) and c < len(data[r]) else ""
            if txt:
                fn = "yhb" if r < header_rows else "yh"
                fs = 9.5 if r < header_rows else 9.0
                # Simple vertical centering
                lines = txt.split("\n")
                total_h = len(lines) * (fs + 2.5)
                ty = rect.y0 + (rect.height - total_h) / 2 + fs
                for li, line in enumerate(lines):
                    page.insert_text((rect.x0 + 5, ty + li * (fs + 2.5)), line, fontname=fn, fontsize=fs, color=(0.1, 0.1, 0.1))
    return ys[-1]


# ============================================================
# 1. 01_图文混排_综合报告.pdf
# ============================================================
def gen_01_mixed():
    doc = fitz.open()
    # Page 1
    p1 = doc.new_page(width=595, height=842)
    register_fonts(p1)
    p1.insert_text((50, 62), "2026 年第四季度系统性能与文档重建评估报告", fontname="yhb", fontsize=17, color=(0.08, 0.24, 0.48))
    p1.insert_text((50, 84), "文档编号：RPT-2026-Q4-018    发布日期：2026-12-17    密级：内部公开", fontname="yh", fontsize=9.5, color=(0.45, 0.45, 0.45))
    p1.draw_line((50, 94), (545, 94), color=(0.18, 0.42, 0.72), width=1.4)

    # Banner image
    p1.insert_image(fitz.Rect(50, 108, 545, 245), stream=make_banner_png())

    p1.insert_text((50, 274), "一、核心进展概述（正文采用常规黑体/微软雅黑，不应被误判为加粗）", fontname="yhb", fontsize=12.5, color=(0.1, 0.1, 0.1))
    body1 = (
        "本季度完成了表格识别（.xlsx）与整页文档重建（.docx）管线的彻底解耦。针对复杂 PDF 文档中的多级合并表头、"
        "旋转页面、矢量图表以及常规黑体字重误判等问题，团队进行了系统性重构。实测表明，在保持原有银行流水与"
        "公开表格基准零回归的前提下，整页 Word 重建的结构保真度与版面还原度显著提升。"
    )
    p1.insert_textbox(fitz.Rect(50, 286, 545, 365), body1, fontname="hei", fontsize=10.5, lineheight=1.45, color=(0.15, 0.15, 0.15))

    p1.insert_text((50, 382), "二、关键模块指标对比（含合并单元格表格）", fontname="yhb", fontsize=12.5, color=(0.1, 0.1, 0.1))
    tbl_data = [
        ["模块分类", "子项指标", "优化前表现", "优化后表现", "状态"],
        ["版面引擎", "旋转页/CropBox", "仅支持 0 度", "支持 0/90/180/270", "已验证"],
        ["", "SimHei 字重识别", "全段误判加粗", "按 FontWeight 区分", "已验证"],
        ["表格管线", "三线表与无线表", "单表截断/漏检", "多表支持+正文过滤", "已验证"],
        ["", "内存表格识别", "落盘临时 PNG", "纯内存 runMat", "已验证"],
        ["图表重建", "柱状/折线/饼图", "年份图例丢失", "数值图例与色块绑定", "已验证"],
    ]
    y_end = draw_vector_table(
        p1, 50, 396,
        col_widths=[80, 115, 115, 130, 55],
        row_heights=[26, 26, 26, 26, 26, 26],
        data=tbl_data,
        merges=[(1, 0, 2, 0), (3, 0, 4, 0)],
        header_rows=1,
    )

    p1.insert_text((50, y_end + 30), "三、后续实施要点", fontname="yhb", fontsize=12.5, color=(0.1, 0.1, 0.1))
    bullets = [
        "1. 保持 Excel 导出默认细边框样式与单元格对齐，兼顾多 Sheet 与合并区域。",
        "2. 整页转 Word 模式下自动屏蔽已提取的表格区域，防止正文与表格文本重复出现。",
        "3. 针对无文本层的纯扫描件，自动回退至高清栅格 OCR 与图像表格识别流程。",
    ]
    for idx, b in enumerate(bullets):
        p1.insert_text((58, y_end + 52 + idx * 20), b, fontname="yh", fontsize=10, color=(0.15, 0.15, 0.15))

    p1.insert_text((280, 815), "第 1 页 / 共 2 页", fontname="yh", fontsize=8.5, color=(0.5, 0.5, 0.5))

    # Page 2
    p2 = doc.new_page(width=595, height=842)
    register_fonts(p2)
    p2.insert_text((50, 62), "四、架构流程与图文混排说明", fontname="yhb", fontsize=13.5, color=(0.08, 0.24, 0.48))
    p2.insert_image(fitz.Rect(50, 82, 545, 295), stream=make_diagram_png())
    p2.insert_text((195, 312), "图 1：Snap2Excel-PP 双轨输出管线示意图", fontname="yh", fontsize=9.5, color=(0.4, 0.4, 0.4))
    body2 = (
        "如上图所示，用户输入既可以是包含矢量文字与路径的原生 PDF，也可以是高分辨率截图或扫描件。"
        "当用户选择导出表格（.xlsx）时，系统专注于精确网格切分、合并单元格推断与单元格内容对齐；"
        "当用户选择整页转 Word（.docx）时，系统保留标题层级、正文段落、嵌入图片、矢量图表与页面表格的完整阅读顺序。"
    )
    p2.insert_textbox(fitz.Rect(50, 332, 545, 430), body2, fontname="yh", fontsize=10.5, lineheight=1.5, color=(0.15, 0.15, 0.15))
    p2.insert_text((280, 815), "第 2 页 / 共 2 页", fontname="yh", fontsize=8.5, color=(0.5, 0.5, 0.5))

    doc.subset_fonts(); doc.save(os.path.join(OUT, "01_图文混排_综合报告.pdf"), garbage=4, deflate=True)
    doc.close()


# ============================================================
# 2. 02_双栏排版_期刊文章.pdf
# ============================================================
def gen_02_two_column():
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    register_fonts(p)

    p.insert_text((95, 62), "面向复杂中文版面的双栏文档结构分析与重建方法", fontname="yhb", fontsize=16, color=(0.08, 0.12, 0.25))
    p.insert_text((175, 86), "张三，李四，王五（文档智能与版面分析实验室）", fontname="yh", fontsize=10, color=(0.35, 0.35, 0.35))
    p.draw_line((48, 98), (547, 98), color=(0.2, 0.2, 0.2), width=1.0)

    # Abstract
    abs_txt = (
        "摘要：双栏学术论文与技术期刊在版面还原中最常见的问题是阅读顺序错乱，以及将左右两栏对齐的正文行"
        "误识别为两列无线表格。本文结合空间投影、段落宽度分布与列间沟槽宽度检测，验证双栏正文的正确切分与"
        "栏内嵌入式表格的精准保留。"
    )
    p.insert_textbox(fitz.Rect(52, 108, 543, 170), abs_txt, fontname="yh", fontsize=9.5, lineheight=1.45, color=(0.2, 0.2, 0.2))
    p.draw_line((48, 174), (547, 174), color=(0.6, 0.6, 0.6), width=0.6)

    left_x0, left_x1 = 48, 286
    right_x0, right_x1 = 309, 547

    p.insert_text((left_x0, 198), "1. 引言与研究背景", fontname="yhb", fontsize=11.5)
    left_p1 = (
        "在金融研报、学术期刊和政府公报中，双栏排版能够有效缩短单行视觉扫视距离，提升长文阅读效率。"
        "然而，当解析器仅按纵坐标对文本行进行排序时，左右两栏的文字会被错误拼接在同一行中，导致语义完全断裂。"
        "另一方面，部分启发式无线表检测算法看到两栏文本在水平方向上形成稳定的双列对齐，就会将整页正文错误地"
        "塞进一个两列表格里，严重破坏 Word 文档的可编辑性。"
    )
    p.insert_textbox(fitz.Rect(left_x0, 208, left_x1, 395), left_p1, fontname="yh", fontsize=9.5, lineheight=1.5)

    p.insert_text((left_x0, 412), "2. 多栏切分与无线表区分", fontname="yhb", fontsize=11.5)
    left_p2 = (
        "为了准确区分双栏正文与真正的无线表格，系统首先统计文本行的字符长度分布、标点符号密度以及行首缩进特征。"
        "典型正文段落往往包含较长的连续中文句子与句号、逗号等标点，而真正的无线表格单元格通常短小紧凑、数值比例高"
        "且列间空白分布具有多列规律性。通过联合判别，双栏正文可以按先左栏后右栏的自然顺序输出为普通段落。"
    )
    p.insert_textbox(fitz.Rect(left_x0, 422, left_x1, 610), left_p2, fontname="yh", fontsize=9.5, lineheight=1.5)

    left_p3 = (
        "此外，当某一栏内部嵌套了局部边框表格或统计小表时，表格区域会被单独掩码提取，确保正文文字与表格内容"
        "互不干扰，既不漏字也不重复输出。"
    )
    p.insert_textbox(fitz.Rect(left_x0, 622, left_x1, 740), left_p3, fontname="yh", fontsize=9.5, lineheight=1.5)

    p.insert_text((right_x0, 198), "3. 实验结果与栏内表格", fontname="yhb", fontsize=11.5)
    right_p1 = (
        "我们在自建多栏文档样本上对比了改进前后的段落连贯性与表格误报率。如表 1 所示，引入正文密度与多栏沟槽"
        "保护机制后，双栏正文的误检率降至零，同时栏内小表的结构提取保持完整。"
    )
    p.insert_textbox(fitz.Rect(right_x0, 208, right_x1, 305), right_p1, fontname="yh", fontsize=9.5, lineheight=1.5)

    p.insert_text((right_x0 + 30, 322), "表 1：双栏场景对比指标", fontname="yhb", fontsize=9.5)
    t1 = [
        ["指标项", "旧版本", "新版本"],
        ["正文误判为表", "38.5%", "0.0%"],
        ["阅读顺序准确", "72.0%", "99.2%"],
        ["栏内表格还原", "84.0%", "98.5%"],
    ]
    y_t1 = draw_vector_table(p, right_x0, 330, [98, 70, 70], [23, 23, 23, 23], t1, header_rows=1)

    p.insert_text((right_x0, y_t1 + 26), "4. 结论与展望", fontname="yhb", fontsize=11.5)
    right_p2 = (
        "实验结果表明，将版面阅读顺序分析、无线表正文过滤以及局部表格几何掩码结合，能够稳定处理大多数中文与"
        "中英混排双栏文档。未来工作将进一步扩展至三栏杂志版面与跨栏通栏图表混排场景，提升复杂出版物的自动化"
        "转换体验。"
    )
    p.insert_textbox(fitz.Rect(right_x0, y_t1 + 36, right_x1, 640), right_p2, fontname="yh", fontsize=9.5, lineheight=1.5)

    p.insert_text((right_x0, 658), "参考文献", fontname="yhb", fontsize=10.5)
    refs = (
        "[1] DocLayout Analysis Benchmark 2025.\n"
        "[2] Vector & Raster Hybrid Table Reconstruction.\n"
        "[3] OOXML Fidelity Guidelines for Word Conversion."
    )
    p.insert_textbox(fitz.Rect(right_x0, 670, right_x1, 760), refs, fontname="yh", fontsize=8.5, lineheight=1.45, color=(0.3, 0.3, 0.3))

    doc.subset_fonts(); doc.save(os.path.join(OUT, "02_双栏排版_期刊文章.pdf"), garbage=4, deflate=True)
    doc.close()


# ============================================================
# 3. 03_旋转与裁剪页_Rotate_CropBox.pdf
# ============================================================
def gen_03_rotate_crop():
    doc = fitz.open()

    # Page 1: Genuine landscape PDF stored as Portrait MediaBox (595x842) + /Rotate 90
    # (content stream rotated -90° so Acrobat/Chrome/PDFium display it upright 842x595)
    tmp1 = fitz.open()
    t1p = tmp1.new_page(width=842, height=595)
    register_fonts(t1p)
    t1p.insert_text((50, 58), "页面 1：横向旋转页测试（PDF /Rotate = 90）", fontname="yhb", fontsize=15, color=(0.1, 0.28, 0.55))
    t1p.insert_text((50, 86), "本页底层 MediaBox 为竖向 A4，但设置了 /Rotate 90，视觉上为横向宽屏报表。", fontname="yh", fontsize=10.5)
    t1 = [
        ["区域", "第一季度", "第二季度", "第三季度", "第四季度", "全年合计"],
        ["华东大区", "1,240", "1,380", "1,510", "1,690", "5,820"],
        ["华南大区", "980", "1,050", "1,190", "1,320", "4,540"],
        ["华北大区", "860", "920", "1,010", "1,150", "3,940"],
    ]
    draw_vector_table(t1p, 50, 110, [110, 110, 110, 110, 110, 120], [28, 28, 28, 28], t1, header_rows=1)
    t1p.insert_text((50, 260), "验证要点：表格与正文坐标均应正确映射到显示坐标系，不出现错位、倒置或表格与正文重复。", fontname="yh", fontsize=10)
    p1 = doc.new_page(width=595, height=842)
    p1.show_pdf_page(p1.rect, tmp1, 0, rotate=90)
    p1.set_rotation(90)
    tmp1.close()

    # Page 2: Genuine landscape PDF stored as Portrait MediaBox (595x842) + /Rotate 270
    tmp2 = fitz.open()
    t2p = tmp2.new_page(width=842, height=595)
    register_fonts(t2p)
    t2p.insert_text((50, 58), "页面 2：逆向旋转页测试（PDF /Rotate = 270）", fontname="yhb", fontsize=15, color=(0.55, 0.18, 0.12))
    t2p.insert_text((50, 86), "本页设置了 /Rotate 270，下方为嵌入式三线表结构。", fontname="yh", fontsize=10.5)
    t2p.draw_line((50, 115), (720, 115), color=(0, 0, 0), width=1.4)
    t2p.draw_line((50, 143), (720, 143), color=(0, 0, 0), width=0.8)
    t2p.draw_line((50, 227), (720, 227), color=(0, 0, 0), width=1.4)
    cols = [60, 220, 390, 560]
    headers = ["测试编号", "旋转参数", "坐标矩阵状态", "预期结果"]
    rows = [
        ["ROT-01", "/Rotate 90", "Affine2D 顺时针映射", "正文与表格正常"],
        ["ROT-02", "/Rotate 270", "Affine2D 逆时针映射", "三线表完整识别"],
        ["ROT-03", "/CropBox 偏移", "原点平移校正", "无裁切偏移"],
    ]
    for cx, h in zip(cols, headers):
        t2p.insert_text((cx, 134), h, fontname="yhb", fontsize=10)
    for ri, row in enumerate(rows):
        ry = 165 + ri * 26
        for cx, val in zip(cols, row):
            t2p.insert_text((cx, ry), val, fontname="yh", fontsize=9.8)
    p2 = doc.new_page(width=595, height=842)
    p2.show_pdf_page(p2.rect, tmp2, 0, rotate=270)
    p2.set_rotation(270)
    tmp2.close()

    # Page 3: CropBox offset (A4 MediaBox, cropped inner box)
    p3 = doc.new_page(width=595, height=842)
    register_fonts(p3)
    p3.set_cropbox(fitz.Rect(60, 70, 535, 770))
    p3.insert_text((90, 115), "页面 3：非零 CropBox 偏移页测试", fontname="yhb", fontsize=15, color=(0.12, 0.45, 0.25))
    p3.insert_text((90, 145), "本页 CropBox 为 [60, 70, 535, 770]，用于检验坐标原点平移。", fontname="yh", fontsize=10.5)
    t3 = [
        ["字段", "数值", "说明"],
        ["MediaBox", "0, 0, 595, 842", "标准 A4 物理纸张"],
        ["CropBox", "60, 70, 535, 770", "裁剪后可见视口"],
        ["验证目标", "居中无偏移", "文字与表格不漂移"],
    ]
    draw_vector_table(p3, 90, 168, [110, 140, 165], [26, 26, 26, 26], t3, header_rows=1)

    doc.subset_fonts(); doc.save(os.path.join(OUT, "03_旋转与裁剪页_Rotate_CropBox.pdf"), garbage=4, deflate=True)
    doc.close()


# ============================================================
# 4. 04_三线表与无线表_学术财务.pdf
# ============================================================
def gen_04_threeline_wireless():
    doc = fitz.open()

    # Page 1: Two separate 3-line tables with wrap continuation
    p1 = doc.new_page(width=595, height=842)
    register_fonts(p1)
    p1.insert_text((50, 58), "学术三线表与多表分段提取测试", fontname="yhb", fontsize=15.5, color=(0.1, 0.1, 0.1))
    p1.insert_text((50, 82), "表 1：模型精度与推理延迟对比（三线表，含单元格多行折行）", fontname="yhb", fontsize=10.5)

    # Table 1 (3-line)
    y_top, y_mid, y_bot = 94, 122, 268
    p1.draw_line((50, y_top), (545, y_top), color=(0, 0, 0), width=1.5)
    p1.draw_line((50, y_mid), (545, y_mid), color=(0, 0, 0), width=0.8)
    p1.draw_line((50, y_bot), (545, y_bot), color=(0, 0, 0), width=1.5)
    cxs = [56, 175, 265, 350, 430]
    for cx, h in zip(cxs, ["模型名称", "参数量", "TEDS(%)", "单页耗时", "备注说明"]):
        p1.insert_text((cx, 112), h, fontname="yhb", fontsize=9.8)
    rows1 = [
        ("SLANet-Plus", "9.2M", "96.4", "145 ms", "适合常规有线表格"),
        ("PP-OCRv5-Rec", "11.8M", "97.8", "180 ms", "中英数字混排识别稳定\n支持细小字号折行"),
        ("Vector-Direct", "0M", "99.6", "12 ms", "原生矢量 PDF 零损直取"),
        ("Hybrid-Docx", "21.0M", "98.5", "220 ms", "图文表混合整页重建"),
    ]
    cur_y = 142
    for r in rows1:
        p1.insert_text((cxs[0], cur_y), r[0], fontname="yh", fontsize=9.5)
        p1.insert_text((cxs[1], cur_y), r[1], fontname="yh", fontsize=9.5)
        p1.insert_text((cxs[2], cur_y), r[2], fontname="yh", fontsize=9.5)
        p1.insert_text((cxs[3], cur_y), r[3], fontname="yh", fontsize=9.5)
        lines = r[4].split("\n")
        for li, ln in enumerate(lines):
            p1.insert_text((cxs[4], cur_y + li * 14), ln, fontname="yh", fontsize=9.5)
        cur_y += 30 if len(lines) == 1 else 42

    p1.insert_textbox(
        fitz.Rect(50, 286, 545, 345),
        "如表 1 所示，原生矢量提取在速度与准确率上均占明显优势。下面给出同一页面内的第二个独立三线表，"
        "用于验证同一页存在多张独立三线表时不会互相吞并或漏检。",
        fontname="yh", fontsize=10, lineheight=1.45
    )

    p1.insert_text((50, 366), "表 2：各行业文档样本分布统计（同页第二张独立三线表）", fontname="yhb", fontsize=10.5)
    y2_top, y2_mid, y2_bot = 378, 406, 548
    p1.draw_line((50, y2_top), (545, y2_top), color=(0, 0, 0), width=1.5)
    p1.draw_line((50, y2_mid), (545, y2_mid), color=(0, 0, 0), width=0.8)
    p1.draw_line((50, y2_bot), (545, y2_bot), color=(0, 0, 0), width=1.5)
    cxs2 = [56, 200, 320, 430]
    for cx, h in zip(cxs2, ["行业类别", "文档页数", "表格数量", "平均准确率"]):
        p1.insert_text((cx, 396), h, fontname="yhb", fontsize=9.8)
    rows2 = [
        ("银行与金融流水", "128", "142", "99.4%"),
        ("科研论文三线表", "96", "110", "98.1%"),
        ("企业财报与审计", "84", "136", "97.6%"),
        ("政务公开统计表", "62", "75", "98.9%"),
    ]
    for ri, r in enumerate(rows2):
        ry = 428 + ri * 28
        for cx, val in zip(cxs2, r):
            p1.insert_text((cx, ry), val, fontname="yh", fontsize=9.5)

    # Page 2: Pure wireless space-aligned table + prose
    p2 = doc.new_page(width=595, height=842)
    register_fonts(p2)
    p2.insert_text((50, 58), "纯无线空格对齐表测试（无任何横竖边框线）", fontname="yhb", fontsize=15.5)
    p2.insert_textbox(
        fitz.Rect(50, 78, 545, 130),
        "下方数据区完全没有任何矢量线条，仅依靠列坐标对齐呈现。程序应自动识别其为 5 列表格，"
        "同时保留上下的普通说明段落为正文。",
        fontname="yh", fontsize=10, lineheight=1.45
    )

    wcols = [55, 165, 275, 385, 475]
    wheaders = ["城市名称", "2024 营收", "2025 营收", "2026 预算", "同比增长"]
    for cx, h in zip(wcols, wheaders):
        p2.insert_text((cx, 160), h, fontname="yhb", fontsize=10)
    wrows = [
        ["上海市", "18,420", "21,350", "24,800", "+16.2%"],
        ["北京市", "16,890", "19,120", "22,050", "+15.3%"],
        ["深圳市", "15,210", "17,980", "21,100", "+17.4%"],
        ["杭州市", "11,340", "13,460", "15,900", "+18.1%"],
        ["成都市", "9,580", "11,020", "12,850", "+16.6%"],
        ["武汉市", "8,740", "9,960", "11,500", "+15.5%"],
    ]
    for ri, row in enumerate(wrows):
        ry = 188 + ri * 24
        for cx, val in zip(wcols, row):
            p2.insert_text((cx, ry), val, fontname="yh", fontsize=9.8)

    p2.insert_textbox(
        fitz.Rect(50, 360, 545, 430),
        "说明：以上为无线表格后方的普通正文段落。由于文字长度较长且包含完整中文标点，不应被误吸进上方的无线表格中。",
        fontname="yh", fontsize=10, lineheight=1.5
    )

    doc.subset_fonts(); doc.save(os.path.join(OUT, "04_三线表与无线表_学术财务.pdf"), garbage=4, deflate=True)
    doc.close()


# ============================================================
# 5. 05_矢量图表_柱折饼综合.pdf (Native vector charts)
# ============================================================
def gen_05_vector_charts():
    doc = fitz.open()

    # Page 1: Vertical Grouped Bar Chart + Horizontal Bar Chart
    p1 = doc.new_page(width=595, height=842)
    register_fonts(p1)
    p1.insert_text((50, 50), "矢量图表重建专项测试（柱状图 / 条形图 / 折线图 / 饼图）", fontname="yhb", fontsize=15, color=(0.08, 0.22, 0.45))

    # --- Chart 1: Vertical Grouped Bar Chart (2025 vs 2026) ---
    p1.insert_text((50, 82), "图 1：2025 与 2026 季度营收对比（分组柱状图，纯数字年份图例）", fontname="yhb", fontsize=11)
    ax_x0, ax_y0, ax_x1, ax_y1 = 90, 110, 520, 330
    # Axes & grid
    for v in range(0, 121, 30):
        yy = ax_y1 - (v / 120.0) * (ax_y1 - ax_y0)
        p1.draw_line((ax_x0, yy), (ax_x1, yy), color=(0.85, 0.85, 0.85), width=0.5)
        p1.insert_text((ax_x0 - 30, yy + 3), str(v), fontname="yh", fontsize=8.5, color=(0.3, 0.3, 0.3))
    p1.draw_line((ax_x0, ax_y0), (ax_x0, ax_y1), color=(0.2, 0.2, 0.2), width=1.0)
    p1.draw_line((ax_x0, ax_y1), (ax_x1, ax_y1), color=(0.2, 0.2, 0.2), width=1.0)

    cats = ["Q1", "Q2", "Q3", "Q4"]
    s2025 = [62, 78, 85, 96]
    s2026 = [75, 92, 104, 118]
    c_blue = (0.20, 0.48, 0.82)
    c_orange = (0.92, 0.49, 0.19)
    step = (ax_x1 - ax_x0) / len(cats)
    bw = 26
    for i, cat in enumerate(cats):
        cx = ax_x0 + step * (i + 0.5)
        h1 = (s2025[i] / 120.0) * (ax_y1 - ax_y0)
        h2 = (s2026[i] / 120.0) * (ax_y1 - ax_y0)
        p1.draw_rect(fitz.Rect(cx - bw - 3, ax_y1 - h1, cx - 3, ax_y1), color=None, fill=c_blue)
        p1.draw_rect(fitz.Rect(cx + 3, ax_y1 - h2, cx + bw + 3, ax_y1), color=None, fill=c_orange)
        p1.insert_text((cx - 8, ax_y1 + 16), cat, fontname="yh", fontsize=9.5)
    # Legend swatches with pure numeric year labels
    p1.draw_rect(fitz.Rect(380, 96, 394, 105), color=None, fill=c_blue)
    p1.insert_text((399, 104), "2025", fontname="yh", fontsize=9)
    p1.draw_rect(fitz.Rect(445, 96, 459, 105), color=None, fill=c_orange)
    p1.insert_text((464, 104), "2026", fontname="yh", fontsize=9)

    # --- Chart 2: Horizontal Bar Chart ---
    p1.insert_text((50, 395), "图 2：核心产品线满意度评分（水平条形图）", fontname="yhb", fontsize=11)
    hx0, hy0, hx1, hy1 = 135, 420, 520, 640
    for v in range(0, 101, 25):
        xx = hx0 + (v / 100.0) * (hx1 - hx0)
        p1.draw_line((xx, hy0), (xx, hy1), color=(0.86, 0.86, 0.86), width=0.5)
        p1.insert_text((xx - 8, hy1 + 15), str(v), fontname="yh", fontsize=8.5, color=(0.3, 0.3, 0.3))
    p1.draw_line((hx0, hy0), (hx0, hy1), color=(0.2, 0.2, 0.2), width=1.0)
    p1.draw_line((hx0, hy1), (hx1, hy1), color=(0.2, 0.2, 0.2), width=1.0)
    h_items = [("表格引擎", 94), ("文档重建", 88), ("水印去除", 82), ("批量导出", 91), ("客户端体验", 86)]
    c_teal = (0.16, 0.62, 0.56)
    hstep = (hy1 - hy0) / len(h_items)
    for i, (lbl, val) in enumerate(h_items):
        cy = hy0 + hstep * (i + 0.5)
        wbar = (val / 100.0) * (hx1 - hx0)
        p1.draw_rect(fitz.Rect(hx0, cy - 11, hx0 + wbar, cy + 11), color=None, fill=c_teal)
        p1.insert_text((55, cy + 4), lbl, fontname="yh", fontsize=9.5)

    p1.insert_text((50, 700), "文字说明：第 1 页包含垂直分组柱状图与水平条形图，用于验证柱向判定与年份图例匹配。", fontname="yh", fontsize=10)

    # Page 2: Multi-series Line Chart + Pie Chart
    p2 = doc.new_page(width=595, height=842)
    register_fonts(p2)

    # --- Chart 3: Multi-series Line Chart ---
    p2.insert_text((50, 55), "图 3：月度识别吞吐量趋势（多系列折线图）", fontname="yhb", fontsize=11)
    lx0, ly0, lx1, ly1 = 90, 85, 520, 315
    for v in range(0, 101, 20):
        yy = ly1 - (v / 100.0) * (ly1 - ly0)
        p2.draw_line((lx0, yy), (lx1, yy), color=(0.86, 0.86, 0.86), width=0.5)
        p2.insert_text((lx0 - 28, yy + 3), str(v), fontname="yh", fontsize=8.5, color=(0.3, 0.3, 0.3))
    p2.draw_line((lx0, ly0), (lx0, ly1), color=(0.2, 0.2, 0.2), width=1.0)
    p2.draw_line((lx0, ly1), (lx1, ly1), color=(0.2, 0.2, 0.2), width=1.0)

    months = ["1月", "2月", "3月", "4月", "5月", "6月"]
    y_s1 = [35, 42, 50, 58, 66, 74]
    y_s2 = [48, 55, 68, 76, 85, 94]
    c_l1 = (0.18, 0.45, 0.78)
    c_l2 = (0.85, 0.26, 0.22)
    mstep = (lx1 - lx0) / (len(months) - 1)
    pts1, pts2 = [], []
    for i, m in enumerate(months):
        px = lx0 + i * mstep
        py1 = ly1 - (y_s1[i] / 100.0) * (ly1 - ly0)
        py2 = ly1 - (y_s2[i] / 100.0) * (ly1 - ly0)
        pts1.append(fitz.Point(px, py1))
        pts2.append(fitz.Point(px, py2))
        p2.insert_text((px - 8, ly1 + 16), m, fontname="yh", fontsize=9)
    p2.draw_polyline(pts1, color=c_l1, width=2.2)
    p2.draw_polyline(pts2, color=c_l2, width=2.2)
    for pt in pts1:
        p2.draw_circle(pt, 3.2, color=c_l1, fill=c_l1)
    for pt in pts2:
        p2.draw_circle(pt, 3.2, color=c_l2, fill=c_l2)
    # Legend
    p2.draw_line((375, 72), (393, 72), color=c_l1, width=2.5)
    p2.insert_text((398, 76), "2025", fontname="yh", fontsize=9)
    p2.draw_line((445, 72), (463, 72), color=c_l2, width=2.5)
    p2.insert_text((468, 76), "2026", fontname="yh", fontsize=9)

    # --- Chart 4: Pie Chart ---
    p2.insert_text((50, 385), "图 4：文档来源格式占比（矢量饼图）", fontname="yhb", fontsize=11)
    cx, cy, rad = 210, 535, 105
    slices = [
        ("原生 PDF", 45, (0.20, 0.48, 0.82)),
        ("扫描 PDF", 25, (0.92, 0.49, 0.19)),
        ("截图 PNG", 20, (0.18, 0.65, 0.45)),
        ("手机拍照", 10, (0.62, 0.36, 0.78)),
    ]
    start_deg = 0.0
    for idx, (name, pct, col) in enumerate(slices):
        sweep = pct * 3.6
        end_deg = start_deg + sweep
        # Build polygon approximation for wedge (clean closed filled vector path)
        steps = max(12, int(sweep / 4))
        pts = [fitz.Point(cx, cy)]
        for s in range(steps + 1):
            ang = math.radians(start_deg + sweep * s / steps - 90.0)
            pts.append(fitz.Point(cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        pts.append(fitz.Point(cx, cy))
        p2.draw_polyline(pts, color=(1, 1, 1), fill=col, width=1.0, closePath=True)
        # Legend on right
        ly = 475 + idx * 30
        p2.draw_rect(fitz.Rect(370, ly, 386, ly + 12), color=None, fill=col)
        p2.insert_text((394, ly + 10), f"{name} ({pct}%)", fontname="yh", fontsize=10)
        start_deg = end_deg

    doc.subset_fonts(); doc.save(os.path.join(OUT, "05_矢量图表_柱折饼综合.pdf"), garbage=4, deflate=True)
    doc.close()


# ============================================================
# 6. 06_纯扫描页_高分栅格PDF.pdf & 7. 07_纯图片_整页文档截图.png
# ============================================================
def render_doc_image(page_title, para1, tbl_rows, para2, add_scan_noise=False):
    w, h = 1654, 2339  # A4 @ 200 DPI
    bg = (250, 249, 244) if add_scan_noise else (255, 255, 255)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(FONT_BOLD, 48)
    f_h2 = ImageFont.truetype(FONT_BOLD, 34)
    f_body = ImageFont.truetype(FONT_REG, 28)
    f_th = ImageFont.truetype(FONT_BOLD, 26)
    f_td = ImageFont.truetype(FONT_REG, 25)

    draw.text((130, 120), page_title, fill=(20, 48, 96), font=f_title)
    draw.line([(130, 192), (w - 130, 192)], fill=(45, 95, 165), width=4)

    # Paragraph 1 (manual line wrap)
    y = 230
    for line in para1:
        draw.text((130, y), line, fill=(25, 25, 25), font=f_body)
        y += 46

    y += 28
    draw.text((130, y), "核心明细数据表", fill=(20, 20, 20), font=f_h2)
    y += 56

    # Table
    col_ws = [240, 340, 260, 260, 290]
    row_h = 68
    x0 = 130
    for ri, row in enumerate(tbl_rows):
        cx = x0
        for ci, val in enumerate(row):
            cw = col_ws[ci]
            fill_c = (232, 240, 250) if ri == 0 else ((250, 252, 255) if ri % 2 == 0 else bg)
            draw.rectangle([cx, y, cx + cw, y + row_h], fill=fill_c, outline=(60, 60, 60), width=2)
            font_use = f_th if ri == 0 else f_td
            draw.text((cx + 18, y + 18), val, fill=(20, 20, 20), font=font_use)
            cx += cw
        y += row_h

    y += 55
    for line in para2:
        draw.text((130, y), line, fill=(30, 30, 30), font=f_body)
        y += 46

    if add_scan_noise:
        arr = np.array(img, dtype=np.int16)
        rng = np.random.default_rng(42)
        noise = rng.integers(-6, 7, size=arr.shape, dtype=np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    return img


def gen_06_and_07():
    img_p1 = render_doc_image(
        "纯扫描件测试（第 1 页：无 PDF 文本层）",
        [
            "本页面以 200 DPI 高清栅格图像封装为 PDF，底层不包含任何可复制文字。",
            "整页转 Word 模式应自动触发 OCR 文字识别与内存级表格重建（runMat），",
            "并将标题、正文段落与下方带边框表格完整输出至 .docx 文档中。",
        ],
        [
            ["部门名称", "项目负责人", "预算(万元)", "实际支出", "执行进度"],
            ["研发一部", "陈明远", "420.0", "398.5", "94.9%"],
            ["研发二部", "林思琪", "380.0", "365.2", "96.1%"],
            ["测试中心", "周志强", "195.0", "188.0", "96.4%"],
            ["运维保障", "赵晓峰", "260.0", "249.8", "96.1%"],
        ],
        [
            "备注：以上数据仅用于纯扫描 PDF 整页转 Word 功能实测，纸张底纹含轻度",
            "扫描噪点，用于检验预处理与表格识别稳定性。",
        ],
        add_scan_noise=True,
    )
    img_p2 = render_doc_image(
        "纯扫描件测试（第 2 页：延续页与汇总表）",
        [
            "第二页用于验证多页扫描 PDF 连续处理时不会产生临时 PNG 残留，",
            "且分页结构在生成的 Word 文档中保持清晰独立。",
        ],
        [
            ["季度", "扫描页数", "表格数", "平均耗时", "质检结论"],
            ["2026 Q1", "320", "145", "1.8 s/页", "合格"],
            ["2026 Q2", "410", "192", "1.7 s/页", "合格"],
            ["2026 Q3", "485", "226", "1.6 s/页", "合格"],
            ["2026 Q4", "530", "260", "1.5 s/页", "优秀"],
        ],
        [
            "结论：多页无文本层扫描件应能稳定完成 OCR、表格识别与 Word 排版导出。",
        ],
        add_scan_noise=True,
    )

    doc = fitz.open()
    for im in (img_p1, img_p2):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        page = doc.new_page(width=595, height=842)
        page.insert_image(fitz.Rect(0, 0, 595, 842), stream=buf.getvalue())
    doc.subset_fonts(); doc.save(os.path.join(OUT, "06_纯扫描页_高分栅格PDF.pdf"), garbage=4, deflate=True)
    doc.close()

    # 07 standalone PNG
    img_png = render_doc_image(
        "单张图片整页转 Word 实测样本（PNG）",
        [
            "这是一张直接输入给 Snap2Excel-PP 的高清整页文档截图，包含大标题、",
            "两段中文正文与一张标准边框表格，用于测试 GUI「整页转 Word」按钮以及",
            "CLI --doc 模式对纯图片输入的重建效果。",
        ],
        [
            ["商品编码", "商品名称", "单价(元)", "库存数量", "仓库位置"],
            ["SKU-1001", "机械键盘 87 键", "399.00", "128", "上海一仓"],
            ["SKU-1002", "静音无线鼠标", "149.00", "342", "上海一仓"],
            ["SKU-1003", "27 寸 4K 显示器", "1,899.00", "56", "华南二仓"],
            ["SKU-1004", "雷电 4 扩展坞", "529.00", "94", "华北三仓"],
            ["SKU-1005", "人体工学支架", "269.00", "175", "上海一仓"],
        ],
        [
            "实测提示：同时也可以把这张图拖进默认的表格识别（导出 .xlsx）里对比，",
            "感受「表格识别 → Excel」与「整页转 Word → .docx」两种模式的清晰边界。",
        ],
        add_scan_noise=False,
    )
    img_png.save(os.path.join(OUT, "07_纯图片_整页文档截图.png"))


if __name__ == "__main__":
    gen_01_mixed()
    gen_02_two_column()
    gen_03_rotate_crop()
    gen_04_threeline_wireless()
    gen_05_vector_charts()
    gen_06_and_07()
    print("ALL 7 SAMPLES GENERATED SUCCESSFULLY")

