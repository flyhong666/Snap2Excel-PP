"""Multi-angle synthetic table benchmark generator and evaluator for the `self` algorithm.

Generates 12 diverse table PNGs covering:
  - Target borderless & narrow-gap scenarios (JD invoice, bank statement, seq+11-digit phone,
    wired narrow-gap seq+phone, zebra borderless, financial KPI borderless, sparse borderless)
  - Non-target regression guards (standard wired, three-line academic, merged header wired,
    dark-mode wired, dense 9-column small-font wired)

Usage:
    python tools/gen_borderless_synth.py --eval [--cli build_cmake/Snap2Excel-PP-cli.exe]
"""
import argparse
import json
import pathlib
import subprocess
import sys

import openpyxl
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_font(size: int, bold: bool = False):
    candidates = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"]
        if bold
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc"]
    )
    for path in candidates:
        if pathlib.Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    if not text:
        return (0, 0)
    b = draw.textbbox((0, 0), text, font=font)
    return (b[2] - b[0], b[3] - b[1])


def render_table(
    out_path: pathlib.Path,
    rows: list[list[str]],
    col_widths: list[int],
    aligns: list[str],
    *,
    font_size: int = 18,
    row_h: int = 36,
    pad_x: int = 10,
    margin: int = 24,
    style: str = "borderless",
    merges: list[tuple[int, int, int, int]] | None = None,
    rotate_deg: float = 0.0,
):
    """Render a synthetic table image with exact known ground-truth grid."""
    nrows = len(rows)
    ncols = len(col_widths)
    total_w = sum(col_widths) + margin * 2
    total_h = nrows * row_h + margin * 2

    dark = style == "dark_wired"
    bg = (30, 34, 41) if dark else (255, 255, 255)
    fg = (232, 236, 240) if dark else (24, 24, 24)
    header_bg = (44, 50, 62) if dark else (238, 243, 249)
    zebra_bg = (246, 249, 253)
    border_col = (95, 105, 120) if dark else (150, 150, 150)
    faint_border = (210, 214, 220)

    img = Image.new("RGB", (total_w, total_h), bg)
    draw = ImageDraw.Draw(img)
    font = load_font(font_size, bold=False)
    font_b = load_font(font_size, bold=True)

    xs = [margin]
    for w in col_widths:
        xs.append(xs[-1] + w)
    ys = [margin + r * row_h for r in range(nrows + 1)]

    # Background fills
    if style in ("header_fill", "zebra", "wired", "dark_wired", "faint_wired", "merged_wired"):
        draw.rectangle([xs[0], ys[0], xs[-1], ys[1]], fill=header_bg)
    if style == "zebra":
        for r in range(1, nrows):
            if r % 2 == 0:
                draw.rectangle([xs[0], ys[r], xs[-1], ys[r + 1]], fill=zebra_bg)

    # Track merged cells so we skip interior borders and covered cells
    covered = set()
    anchor_map = {}
    for r0, c0, rs, cs in (merges or []):
        anchor_map[(r0, c0)] = (rs, cs)
        for r in range(r0, r0 + rs):
            for c in range(c0, c0 + cs):
                if (r, c) != (r0, c0):
                    covered.add((r, c))

    # Gridlines
    if style in ("wired", "dark_wired", "faint_wired", "merged_wired"):
        lc = faint_border if style == "faint_wired" else border_col
        # Outer frame
        draw.rectangle([xs[0], ys[0], xs[-1], ys[-1]], outline=lc, width=1)
        # Horizontal segments
        for r in range(1, nrows):
            for c in range(ncols):
                # Skip if (r, c) is vertically merged with (r-1, c)
                skip = False
                for r0, c0, rs, cs in (merges or []):
                    if r0 < r < r0 + rs and c0 <= c < c0 + cs:
                        skip = True
                        break
                if not skip:
                    draw.line([xs[c], ys[r], xs[c + 1], ys[r]], fill=lc, width=1)
        # Vertical segments
        for c in range(1, ncols):
            for r in range(nrows):
                skip = False
                for r0, c0, rs, cs in (merges or []):
                    if c0 < c < c0 + cs and r0 <= r < r0 + rs:
                        skip = True
                        break
                if not skip:
                    draw.line([xs[c], ys[r], xs[c], ys[r + 1]], fill=lc, width=1)
    elif style == "three_line":
        draw.line([xs[0], ys[0], xs[-1], ys[0]], fill=(30, 30, 30), width=2)
        draw.line([xs[0], ys[1], xs[-1], ys[1]], fill=(60, 60, 60), width=1)
        draw.line([xs[0], ys[-1], xs[-1], ys[-1]], fill=(30, 30, 30), width=2)
    elif style == "header_fill":
        draw.line([xs[0], ys[1], xs[-1], ys[1]], fill=(195, 205, 218), width=1)

    # Cell text
    for r in range(nrows):
        for c in range(ncols):
            if (r, c) in covered:
                continue
            txt = rows[r][c]
            if not txt:
                continue
            rs, cs = anchor_map.get((r, c), (1, 1))
            x0, x1 = xs[c], xs[c + cs]
            y0, y1 = ys[r], ys[r + rs]
            f = font_b if r == 0 else font
            tw, th = text_size(draw, txt, f)
            al = "center" if (r == 0 and cs > 1) else aligns[c]
            if al == "right":
                tx = x1 - pad_x - tw
            elif al == "center":
                tx = x0 + (x1 - x0 - tw) // 2
            else:
                tx = x0 + pad_x
            ty = y0 + (y1 - y0 - th) // 2 - 1
            draw.text((tx, ty), txt, fill=fg, font=f)

    if abs(rotate_deg) > 1e-3:
        img = img.rotate(rotate_deg, resample=Image.BICUBIC, expand=True, fillcolor=bg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def build_cases() -> list[dict]:
    return [
        {
            "name": "01_borderless_jd_invoice",
            "category": "target",
            "style": "header_fill",
            "font_size": 17,
            "row_h": 36,
            "pad_x": 10,
            "col_widths": [220, 120, 65, 75, 100, 110, 75],
            "aligns": ["left", "left", "center", "right", "right", "right", "right"],
            "rows": [
                ["货物或应税劳务名称", "规格型号", "单位", "数量", "单价", "金额", "税率"],
                ["无线机械键盘 K8", "青轴标准版", "把", "2", "299.00", "598.00", "13%"],
                ["人体工学鼠标 M3", "蓝牙双模", "个", "5", "129.00", "645.00", "13%"],
                ["4K高清显示器 27寸", "IPS广色域", "台", "1", "1899.00", "1899.00", "13%"],
                ["氮化镓充电器 65W", "三口快充", "个", "4", "89.50", "358.00", "13%"],
                ["便携固态硬盘 1TB", "USB3.2", "块", "2", "459.00", "918.00", "13%"],
                ["笔记本铝合金支架", "可折叠款", "个", "3", "79.00", "237.00", "13%"],
            ],
        },
        {
            "name": "02_space_bank_statement",
            "category": "target",
            "style": "borderless",
            "font_size": 17,
            "row_h": 34,
            "pad_x": 10,
            "col_widths": [125, 115, 175, 110, 110, 125],
            "aligns": ["left", "left", "left", "right", "right", "right"],
            "rows": [
                ["交易日期", "交易摘要", "对方户名", "支出金额", "收入金额", "账户余额"],
                ["2026-03-01", "工资代发", "星辰科技有限公司", "0.00", "18500.00", "62450.80"],
                ["2026-03-03", "房租转账", "王建国", "4200.00", "0.00", "58250.80"],
                ["2026-03-05", "消费支出", "盒马鲜生门店", "328.60", "0.00", "57922.20"],
                ["2026-03-08", "报销入账", "星辰科技有限公司", "0.00", "1240.50", "59162.70"],
                ["2026-03-11", "水电缴费", "国家电网电力", "215.40", "0.00", "58947.30"],
                ["2026-03-15", "基金定投", "华夏基金管理", "2000.00", "0.00", "56947.30"],
                ["2026-03-20", "话费充值", "中国移动通信", "100.00", "0.00", "56847.30"],
            ],
        },
        {
            "name": "03_narrow_gap_seq_phone",
            "category": "target",
            "style": "borderless",
            "font_size": 17,
            "row_h": 34,
            "pad_x": 4,
            "col_widths": [42, 138, 95, 125, 105],
            "aligns": ["center", "left", "left", "left", "right"],
            "rows": [
                ["序号", "手机号码", "姓名", "所属部门", "补贴金额"],
                ["1", "13800138001", "张明华", "研发一部", "1200.00"],
                ["2", "13912345678", "李晓婷", "产品设计", "1150.00"],
                ["3", "15098765432", "王志强", "测试中心", "980.00"],
                ["4", "18611223344", "赵雪梅", "财务管理", "1300.00"],
                ["5", "13755667788", "陈国栋", "运维保障", "1050.00"],
                ["6", "15866778899", "周丽娜", "人力资源", "1100.00"],
                ["7", "18900998877", "吴海涛", "市场推广", "1250.00"],
                ["8", "13644332211", "郑文静", "客户服务", "960.00"],
            ],
        },
        {
            "name": "04_narrow_gap_wired_seq_phone",
            "category": "target",
            "style": "faint_wired",
            "font_size": 17,
            "row_h": 34,
            "pad_x": 4,
            "col_widths": [42, 138, 95, 110, 105],
            "aligns": ["center", "left", "left", "center", "right"],
            "rows": [
                ["序号", "联系电话", "联系人", "工号", "报销总额"],
                ["1", "13510293847", "刘洋", "E10231", "680.50"],
                ["2", "13899887766", "孙悦", "E10232", "1420.00"],
                ["3", "15922334455", "郭峰", "E10233", "530.20"],
                ["4", "18766554433", "何敏", "E10234", "890.00"],
                ["5", "13388776655", "高峰", "E10235", "1120.80"],
                ["6", "17711229988", "林芳", "E10236", "760.00"],
            ],
        },
        {
            "name": "05_borderless_zebra_rows",
            "category": "target",
            "style": "zebra",
            "font_size": 17,
            "row_h": 35,
            "pad_x": 10,
            "col_widths": [130, 120, 105, 105, 110],
            "aligns": ["left", "left", "right", "right", "right"],
            "rows": [
                ["区域", "负责人", "本月目标", "实际完成", "完成率"],
                ["华东大区", "林晨", "500.00", "542.30", "108.5%"],
                ["华南大区", "许诺", "420.00", "401.80", "95.7%"],
                ["华北大区", "曹阳", "380.00", "395.60", "104.1%"],
                ["西南大区", "唐糖", "260.00", "278.40", "107.1%"],
                ["华中大区", "邓超", "310.00", "298.00", "96.1%"],
                ["西北大区", "冯宇", "180.00", "192.50", "106.9%"],
            ],
        },
        {
            "name": "06_borderless_right_align_nums",
            "category": "target",
            "style": "borderless",
            "font_size": 17,
            "row_h": 35,
            "pad_x": 10,
            "col_widths": [170, 125, 125, 105],
            "aligns": ["left", "right", "right", "right"],
            "rows": [
                ["财务指标", "2025年", "2026年", "同比变动"],
                ["营业总收入", "128450.00", "146230.50", "+13.8%"],
                ["营业成本", "76210.40", "82940.10", "+8.8%"],
                ["研发费用", "15420.00", "18650.00", "+20.9%"],
                ["管理费用", "9830.20", "9410.80", "-4.3%"],
                ["净利润", "26989.40", "35229.60", "+30.5%"],
            ],
        },
        {
            "name": "07_borderless_sparse_cells",
            "category": "target",
            "style": "header_fill",
            "font_size": 17,
            "row_h": 35,
            "pad_x": 10,
            "col_widths": [110, 145, 110, 105, 120],
            "aligns": ["left", "left", "center", "right", "left"],
            "rows": [
                ["物料编码", "物料名称", "库位", "库存数量", "备注"],
                ["M-1001", "不锈钢螺丝 M4", "A-01-02", "2400", "常备件"],
                ["M-1002", "硅胶密封圈", "", "850", ""],
                ["M-1003", "铝合金散热片", "B-03-01", "120", "需补货"],
                ["M-1004", "耐高温导线", "B-03-05", "560", ""],
                ["M-1005", "陶瓷电容 10uF", "", "9800", "免检"],
                ["M-1006", "光耦隔离芯片", "C-02-04", "340", "重点物料"],
            ],
        },
        {
            "name": "08_wired_standard",
            "category": "guard",
            "style": "wired",
            "font_size": 17,
            "row_h": 36,
            "pad_x": 10,
            "col_widths": [85, 120, 115, 95, 105, 115],
            "aligns": ["center", "left", "left", "right", "right", "left"],
            "rows": [
                ["编号", "项目名称", "负责团队", "人数", "预算(万)", "状态"],
                ["P01", "智能客服升级", "AI平台组", "12", "180.0", "进行中"],
                ["P02", "数据中台治理", "数据工程组", "9", "145.5", "已完成"],
                ["P03", "移动端重构", "终端研发组", "15", "220.0", "进行中"],
                ["P04", "安全合规审计", "信息安全组", "6", "85.0", "待启动"],
                ["P05", "云原生迁移", "基础架构组", "11", "260.0", "进行中"],
            ],
        },
        {
            "name": "09_three_line_academic",
            "category": "guard",
            "style": "three_line",
            "font_size": 17,
            "row_h": 35,
            "pad_x": 10,
            "col_widths": [150, 105, 105, 105, 105],
            "aligns": ["left", "right", "right", "right", "right"],
            "rows": [
                ["Method", "Precision", "Recall", "F1-Score", "FPS"],
                ["Baseline-A", "86.4%", "84.1%", "85.2%", "42.5"],
                ["Baseline-B", "89.1%", "87.6%", "88.3%", "38.2"],
                ["Method-C", "91.8%", "90.4%", "91.1%", "35.0"],
                ["Ours", "94.7%", "93.9%", "94.3%", "41.8"],
            ],
        },
        {
            "name": "10_wired_merged_header",
            "category": "guard",
            "style": "merged_wired",
            "font_size": 17,
            "row_h": 36,
            "pad_x": 10,
            "col_widths": [120, 105, 105, 105, 105],
            "aligns": ["left", "right", "right", "right", "right"],
            "merges": [(0, 0, 2, 1), (0, 1, 1, 2), (0, 3, 1, 2)],
            "rows": [
                ["门店名称", "第一季度", "", "第二季度", ""],
                ["", "销售额", "毛利率", "销售额", "毛利率"],
                ["北京朝阳店", "425.6", "28.4%", "468.2", "29.1%"],
                ["上海静安店", "512.0", "31.2%", "538.9", "31.8%"],
                ["深圳南山店", "389.4", "27.6%", "415.7", "28.3%"],
                ["杭州西湖店", "298.5", "26.9%", "332.1", "27.5%"],
            ],
        },
        {
            "name": "11_dark_mode_wired",
            "category": "guard",
            "style": "dark_wired",
            "font_size": 17,
            "row_h": 36,
            "pad_x": 10,
            "col_widths": [130, 110, 110, 110, 110],
            "aligns": ["left", "right", "right", "right", "center"],
            "rows": [
                ["节点名称", "CPU负载", "内存占用", "磁盘IO", "健康状态"],
                ["node-east-01", "42.3%", "61.8%", "128 MB/s", "正常"],
                ["node-east-02", "38.7%", "58.2%", "96 MB/s", "正常"],
                ["node-west-01", "79.4%", "82.1%", "310 MB/s", "告警"],
                ["node-west-02", "51.0%", "64.5%", "145 MB/s", "正常"],
            ],
        },
        {
            "name": "12_small_font_dense",
            "category": "guard",
            "style": "wired",
            "font_size": 14,
            "row_h": 28,
            "pad_x": 6,
            "col_widths": [55, 85, 75, 75, 75, 75, 75, 75, 80],
            "aligns": ["center", "left", "right", "right", "right", "right", "right", "right", "right"],
            "rows": [
                ["序号", "科目", "1月", "2月", "3月", "4月", "5月", "6月", "合计"],
                ["1", "办公费", "120", "135", "110", "142", "128", "150", "785"],
                ["2", "差旅费", "850", "620", "940", "710", "880", "920", "4920"],
                ["3", "通信费", "210", "210", "215", "210", "220", "215", "1280"],
                ["4", "印刷费", "95", "110", "88", "102", "90", "115", "600"],
                ["5", "水电费", "340", "325", "310", "355", "380", "410", "2120"],
                ["6", "物业费", "500", "500", "500", "500", "500", "500", "3000"],
                ["7", "维修费", "180", "90", "240", "150", "120", "210", "990"],
                ["8", "培训费", "400", "0", "350", "200", "450", "300", "1700"],
            ],
        },
        {
            "name": "13_tight_seq_phone_data_glued",
            "category": "target",
            "style": "borderless",
            "font_size": 17,
            "row_h": 34,
            "pad_x": 3,
            "col_widths": [36, 128, 86, 110, 96],
            "aligns": ["right", "left", "left", "left", "right"],
            "rows": [
                ["序号", "手机号码", "姓名", "部门", "奖金"],
                ["1", "13800138001", "张明华", "研发一部", "1200.00"],
                ["2", "13912345678", "李晓婷", "产品设计", "1150.00"],
                ["3", "15098765432", "王志强", "测试中心", "980.00"],
                ["4", "18611223344", "赵雪梅", "财务管理", "1300.00"],
                ["10", "13755667788", "陈国栋", "运维保障", "1050.00"],
                ["11", "15866778899", "周丽娜", "人力资源", "1100.00"],
                ["12", "18900998877", "吴海涛", "市场推广", "1250.00"],
            ],
        },
        {
            "name": "14_borderless_tight_bank",
            "category": "target",
            "style": "borderless",
            "font_size": 16,
            "row_h": 32,
            "pad_x": 4,
            "col_widths": [100, 82, 130, 88, 88, 98],
            "aligns": ["left", "left", "left", "right", "right", "right"],
            "rows": [
                ["交易日期", "摘要", "对方户名", "支出", "收入", "余额"],
                ["2026-04-01", "代发工资", "华兴科技", "0.00", "16800.00", "48210.50"],
                ["2026-04-02", "房租转账", "张建民", "3800.00", "0.00", "44410.50"],
                ["2026-04-04", "快捷支付", "京东商城", "459.90", "0.00", "43950.60"],
                ["2026-04-07", "利息结息", "建设银行", "0.00", "12.45", "43963.05"],
                ["2026-04-10", "燃气代扣", "燃气集团", "86.20", "0.00", "43876.85"],
                ["2026-04-12", "基金申购", "易方达基金", "1500.00", "0.00", "42376.85"],
            ],
        },
        {
            "name": "15_borderless_slight_skew",
            "category": "target",
            "style": "header_fill",
            "font_size": 17,
            "row_h": 35,
            "pad_x": 10,
            "rotate_deg": 1.2,
            "col_widths": [130, 120, 95, 105, 105],
            "aligns": ["left", "left", "right", "right", "right"],
            "rows": [
                ["产品型号", "仓库", "期初库存", "本月入库", "期末库存"],
                ["SKU-201", "上海仓", "420", "180", "510"],
                ["SKU-202", "北京仓", "310", "90", "345"],
                ["SKU-203", "广州仓", "580", "240", "720"],
                ["SKU-204", "成都仓", "195", "110", "260"],
                ["SKU-205", "武汉仓", "270", "85", "305"],
            ],
        },
    ]


def norm_cell(v) -> str:
    if v is None:
        return ""
    return "".join(str(v).strip().split())


def load_xlsx_grid(path: pathlib.Path) -> list[list[str]]:
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    grid = []
    for row in ws.iter_rows(values_only=True):
        grid.append(["" if v is None else str(v).strip() for v in row])
    # Trim leading & trailing all-empty rows and trailing all-empty cols
    while grid and all(c == "" for c in grid[0]):
        grid.pop(0)
    while grid and all(c == "" for c in grid[-1]):
        grid.pop()
    while grid and grid[0] and all(r[-1] == "" for r in grid if r):
        for r in grid:
            if r:
                r.pop()
    return grid


def score_case(gt: list[list[str]], pred: list[list[str]]) -> dict:
    gt_r = len(gt)
    gt_c = max((len(r) for r in gt), default=0)
    pr_r = len(pred)
    pr_c = max((len(r) for r in pred), default=0)
    total = gt_r * gt_c
    exact = 0
    for r in range(min(gt_r, pr_r)):
        for c in range(min(gt_c, len(pred[r]))):
            if norm_cell(gt[r][c]) == norm_cell(pred[r][c]):
                exact += 1
    return {
        "gt_shape": f"{gt_r}x{gt_c}",
        "pred_shape": f"{pr_r}x{pr_c}",
        "shape_ok": (gt_r == pr_r and gt_c == pr_c),
        "exact": exact,
        "total": total,
        "acc": (100.0 * exact / total) if total else 100.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(ROOT / "out" / "synth_bench"))
    parser.add_argument("--cli", default=str(ROOT / "build_cmake" / "Snap2Excel-PP-cli.exe"))
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    img_dir = out_dir / "images"
    pred_dir = out_dir / "pred"
    img_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    cases = build_cases()
    img_paths = []
    for c in cases:
        p = img_dir / f"{c['name']}.png"
        render_table(
            p,
            c["rows"],
            c["col_widths"],
            c["aligns"],
            font_size=c["font_size"],
            row_h=c["row_h"],
            pad_x=c["pad_x"],
            style=c["style"],
            merges=c.get("merges"),
            rotate_deg=c.get("rotate_deg", 0.0),
        )
        img_paths.append(p)
    (out_dir / "ground_truth.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(cases)} synthetic tables in {img_dir}")

    if not args.eval:
        return 0

    cmd = [
        args.cli,
        *map(str, img_paths),
        "--models",
        args.models,
        "--algorithm",
        "self",
        "--out-dir",
        str(pred_dir),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode != 0:
        print(run.stdout)
        print(run.stderr, file=sys.stderr)
        return run.returncode

    sys.stdout.reconfigure(encoding="utf-8")
    print(f"\n{'Case':<32} {'Cat':<7} {'GT':<7} {'Pred':<7} {'Shape':<6} {'CellAcc':>8}")
    print("-" * 75)
    t_exact = t_total = g_exact = g_total = 0
    for c in cases:
        xlsx = pred_dir / f"{c['name']}.xlsx"
        if not xlsx.exists():
            print(f"{c['name']:<32} {c['category']:<7} MISSING")
            continue
        pred = load_xlsx_grid(xlsx)
        sc = score_case(c["rows"], pred)
        if c["category"] == "target":
            t_exact += sc["exact"]
            t_total += sc["total"]
        else:
            g_exact += sc["exact"]
            g_total += sc["total"]
        mark = "OK" if sc["shape_ok"] else "DIFF"
        print(
            f"{c['name']:<32} {c['category']:<7} {sc['gt_shape']:<7} {sc['pred_shape']:<7} {mark:<6} {sc['acc']:7.1f}%"
        )
        if sc["acc"] < 98.0 or not sc["shape_ok"]:
            print(f"   sample row0 pred: {pred[0] if pred else []}")
            if len(pred) > 1:
                print(f"   sample row1 pred: {pred[1]}")
    print("-" * 75)
    print(
        f"Target avg: {100.0 * t_exact / max(1, t_total):.2f}% ({t_exact}/{t_total}) | "
        f"Guard avg: {100.0 * g_exact / max(1, g_total):.2f}% ({g_exact}/{g_total})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
