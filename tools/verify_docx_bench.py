"""Comprehensive Quantitative Benchmark Evaluator for Scanned PDF/Image-to-Word (--doc).

Evaluates generated .docx files against rich ground-truth manifests (both the 36-case
commercial stress suite in verify/benchmarks/private/docx_scan_bench/ and the 48-page
real-world OmniDocBench v1.5 hold-out in verify/benchmarks/private/docx_public/) across:

  1. OOXML / ZIP / XML-1.0 strict container & schema validity
  2. Full-document Text Accuracy: NED (1 - CER), Char Recall, Char Precision, Anchor Recall
  3. Reading Order Accuracy: Pairwise block concordance (Kendall-tau style)
  4. Zero-Leakage Noise Suppression: Forbidden watermark / bleed-through / stamp token count
  5. Table Fidelity: Exact <w:tbl> (with gridSpan & vMerge) TEDS and S-TEDS vs GT tables
  6. Formula Fidelity: Native OMML (<m:oMath>) detection + normalized math token recall
  7. Editable Chart Fidelity: Native word/charts/chart*.xml count & type matching
  8. Rich Structural Fidelity: Headings, native lists, TOC dot-leader tabs, BannerCards,
     footnotes, running headers/footers, typography, and book-spread split / no-split guards

Usage:
    python tools/verify_docx_bench.py --suite scan [--only 07_book] [--incremental]
    python tools/verify_docx_bench.py --suite public [--limit 24]
    python tools/verify_docx_bench.py --suite all [--skip-infer]
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import pathlib
import re
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

from rapidfuzz.distance import Levenshtein

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import verify_accuracy  # noqa: E402

ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
}

W_NS = f"{{{NS['w']}}}"
M_NS = f"{{{NS['m']}}}"
C_NS = f"{{{NS['c']}}}"


def resolve_default_cli() -> pathlib.Path:
    existing = [
        cand
        for cand in (
            ROOT / "build" / "Snap2Excel-PP-cli.exe",
            ROOT / "build_cmake" / "Snap2Excel-PP-cli.exe",
        )
        if cand.is_file()
    ]
    if existing:
        return max(existing, key=lambda p: p.stat().st_mtime)
    return ROOT / "build" / "Snap2Excel-PP-cli.exe"


def norm_alnum(s: str) -> str:
    """Normalize text for fair OCR accuracy comparison (lowercase, strip whitespace & punctuation)."""
    if not s:
        return ""
    # Normalize fullwidth ASCII letters/digits to halfwidth
    out = []
    for ch in s:
        code = ord(ch)
        if 0xFF01 <= code <= 0xFF5E:
            ch = chr(code - 0xFEE0)
        if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff") or ("\u3400" <= ch <= "\u4dbf"):
            out.append(ch.lower())
    return "".join(out)


def norm_cell(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def latex_to_math_tokens(latex: str) -> list[str]:
    """Extract normalized mathematical tokens from LaTeX or OMML text."""
    s = latex or ""
    repls = {
        r"\frac": "frac", r"\sqrt": "sqrt", r"\sum": "sum", r"\int": "int",
        r"\pm": "±", r"\times": "×", r"\cdot": "·", r"\infty": "∞",
        r"\pi": "π", r"\sigma": "σ", r"\mu": "μ", r"\theta": "θ",
        r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\lambda": "λ",
        r"\delta": "δ", r"\Delta": "Δ", r"\Omega": "Ω", r"\le": "≤", r"\ge": "≥",
        r"\neq": "≠", r"\approx": "≈", r"\cos": "cos", r"\sin": "sin",
        r"\log": "log", r"\ln": "ln", r"\lim": "lim", r"\exp": "exp",
        "∑": "sum", "∫": "int", "√": "sqrt",
    }
    for k, v in repls.items():
        s = s.replace(k, f" {v} ")
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    toks = re.findall(r"[a-zA-Z0-9]+|[±×·∞πσμθαβγλδΔΩ≤≥≠≈=+\-*/<>]", s.lower())
    return [t for t in toks if t not in ("left", "right", "begin", "end", "array", "ccc", "mathrm", "text", "mathbf", "mathbb")]


# =============================================================================
# Deep OOXML Parser (.docx -> structured text, tables, OMML, charts, styles)
# =============================================================================
def _parse_w_tbl(tbl_el: ET.Element) -> dict[str, Any]:
    """Parse a <w:tbl> element into grid rows, merges, row-trees for TEDS, and BannerCard detection."""
    trs = tbl_el.findall("./w:tr", NS)
    raw_rows: list[list[tuple[int, str, str | None, str]]] = []
    # Each entry: (colspan, text, vmerge_state, fill_hex)
    for tr in trs:
        row_items = []
        for tc in tr.findall("./w:tc", NS):
            tcPr = tc.find("./w:tcPr", NS)
            cs = 1
            vm = None
            fill = ""
            if tcPr is not None:
                gs = tcPr.find("./w:gridSpan", NS)
                if gs is not None:
                    try:
                        cs = max(1, int(gs.attrib.get(f"{W_NS}val", "1")))
                    except ValueError:
                        cs = 1
                vme = tcPr.find("./w:vMerge", NS)
                if vme is not None:
                    vm = vme.attrib.get(f"{W_NS}val", "continue")
                shd = tcPr.find("./w:shd", NS)
                if shd is not None:
                    fill = (shd.attrib.get(f"{W_NS}fill", "") or "").upper()
            # Extract cell text
            parts = []
            for p in tc.findall(".//w:p", NS):
                p_txt = "".join(t.text or "" for t in p.findall(".//w:t", NS))
                m_txt = "".join(t.text or "" for t in p.findall(".//m:t", NS))
                comb = (p_txt + m_txt).strip()
                if comb:
                    parts.append(comb)
            row_items.append((cs, "\n".join(parts), vm, fill))
        if row_items:
            raw_rows.append(row_items)

    nrows = len(raw_rows)
    ncols = max((sum(it[0] for it in row) for row in raw_rows), default=0)
    if nrows == 0 or ncols == 0:
        return {"nrows": 0, "ncols": 0, "row_trees": [], "text": "", "is_card": False, "has_shading": False}

    # Build grid of cell anchors & track vertical merges
    grid_anchor: dict[tuple[int, int], tuple[int, int, str]] = {}  # (r, c) -> (rs, cs, text)
    covered: set[tuple[int, int]] = set()
    active_vmerge: dict[int, tuple[int, int]] = {}  # col -> (anchor_r, anchor_c)
    has_shading = False
    colored_shading = False

    for r, row_items in enumerate(raw_rows):
        c = 0
        for cs, txt, vm, fill in row_items:
            if fill and fill not in ("AUTO", "FFFFFF", "NONE"):
                has_shading = True
                if fill not in ("F2F2F2", "F5F5F5", "FAFAFA", "EEEEEE"):
                    colored_shading = True
            if vm == "continue" and c in active_vmerge:
                ar, ac = active_vmerge[c]
                rs0, cs0, txt0 = grid_anchor[(ar, ac)]
                grid_anchor[(ar, ac)] = (max(rs0, r - ar + 1), cs0, (txt0 + ("\n" + txt if txt else "")).strip())
                for dc in range(cs):
                    covered.add((r, c + dc))
            else:
                grid_anchor[(r, c)] = (1, cs, txt)
                for dc in range(1, cs):
                    covered.add((r, c + dc))
                if vm == "restart":
                    for dc in range(cs):
                        active_vmerge[c + dc] = (r, c)
                else:
                    for dc in range(cs):
                        active_vmerge.pop(c + dc, None)
            c += cs

    row_trees: list[list[tuple[int, int, str]]] = []
    all_texts: list[str] = []
    for r in range(nrows):
        rcells = []
        for c in range(ncols):
            if (r, c) in covered:
                continue
            if (r, c) in grid_anchor:
                rs, cs, txt = grid_anchor[(r, c)]
                rcells.append((rs, cs, norm_cell(txt)))
                if txt:
                    all_texts.append(txt)
        if rcells:
            row_trees.append(rcells)

    is_card = (nrows == 1 and ncols <= 2 and (has_shading or colored_shading))
    return {
        "nrows": nrows,
        "ncols": ncols,
        "row_trees": row_trees,
        "text": "\n".join(all_texts),
        "is_card": is_card,
        "has_shading": has_shading,
    }


def _gt_table_to_row_trees(gt_tbl: dict[str, Any]) -> list[list[tuple[int, int, str]]]:
    rows = gt_tbl.get("rows") or []
    if not rows:
        return []
    nrows = len(rows)
    ncols = max(len(r) for r in rows)
    span_map: dict[tuple[int, int], tuple[int, int]] = {}
    covered: set[tuple[int, int]] = set()
    for m in gt_tbl.get("merges") or []:
        r1, c1, r2, c2 = [int(x) for x in m]
        r0, c0 = r1 - 1, c1 - 1
        rs, cs = max(1, r2 - r1 + 1), max(1, c2 - c1 + 1)
        span_map[(r0, c0)] = (rs, cs)
        for r in range(r0, min(nrows, r0 + rs)):
            for c in range(c0, min(ncols, c0 + cs)):
                if (r, c) != (r0, c0):
                    covered.add((r, c))
    out = []
    for r in range(nrows):
        rcells = []
        for c in range(ncols):
            if (r, c) in covered:
                continue
            rs, cs = span_map.get((r, c), (1, 1))
            val = rows[r][c] if c < len(rows[r]) else ""
            rcells.append((rs, cs, norm_cell(val)))
        out.append(rcells)
    return out


def compute_row_tree_teds(rows_g: list[list[tuple[int, int, str]]], rows_a: list[list[tuple[int, int, str]]]) -> tuple[float, float]:
    """Compute (TEDS%, S-TEDS%) directly on two (rowspan, colspan, text) row-trees."""
    nodes_g = 1 + sum(1 + len(r) for r in rows_g)
    nodes_a = 1 + sum(1 + len(r) for r in rows_a)
    denom = max(nodes_g, nodes_a, 1)
    if not rows_g and not rows_a:
        return 100.0, 100.0
    if not rows_g or not rows_a:
        return 0.0, 0.0

    def tree_dist(structure_only: bool) -> float:
        ng, na = len(rows_g), len(rows_a)
        cost_g = [1.0 + len(r) for r in rows_g]
        cost_a = [1.0 + len(r) for r in rows_a]
        prev = [0.0] * (na + 1)
        for j in range(1, na + 1):
            prev[j] = prev[j - 1] + cost_a[j - 1]
        for i in range(1, ng + 1):
            cur = [0.0] * (na + 1)
            cur[0] = prev[0] + cost_g[i - 1]
            rg = rows_g[i - 1]
            cg = cost_g[i - 1]
            for j in range(1, na + 1):
                sub = verify_accuracy._row_edit_distance(rg, rows_a[j - 1], structure_only=structure_only)
                del_c = prev[j] + cg
                ins_c = cur[j - 1] + cost_a[j - 1]
                rep_c = prev[j - 1] + sub
                cur[j] = min(del_c, ins_c, rep_c)
            prev = cur
        return prev[na]

    teds = max(0.0, 1.0 - tree_dist(False) / denom) * 100.0
    steds = max(0.0, 1.0 - tree_dist(True) / denom) * 100.0
    return teds, steds


def extract_omml_semantic_text(om_el: ET.Element) -> str:
    """Extract both <m:t> leaf tokens and structural OMML operators (<m:f>, <m:rad>, <m:nary>)."""
    toks: list[str] = []
    def walk(el: ET.Element) -> None:
        local = el.tag.split("}")[-1]
        if local == "f":
            toks.append("frac")
        elif local == "rad":
            toks.append("sqrt")
        elif local == "nary":
            chr_el = el.find("./m:naryPr/m:chr", NS)
            ch = chr_el.attrib.get(f"{M_NS}val", "") if chr_el is not None else "∫"
            if ch in ("∑", "Σ"):
                toks.append("sum")
            elif ch in ("∏", "Π"):
                toks.append("prod")
            else:
                toks.append("int")
        elif local == "t" and el.text:
            toks.append(el.text)
        for ch in el:
            walk(ch)
    walk(om_el)
    return " ".join(toks).strip()


def extract_docx_features(docx_path: pathlib.Path) -> dict[str, Any]:
    errors: list[str] = []
    if not docx_path.is_file() or docx_path.stat().st_size < 512:
        return {"ok": False, "errors": ["output .docx missing or empty"]}

    try:
        zf = zipfile.ZipFile(docx_path, "r")
    except zipfile.BadZipFile as e:
        return {"ok": False, "errors": [f"invalid ZIP container: {e}"]}

    with zf:
        names = set(zf.namelist())
        for req in ("[Content_Types].xml", "_rels/.rels", "word/document.xml"):
            if req not in names:
                errors.append(f"missing required OOXML part: {req}")

        for member in sorted(names):
            if not (member.endswith(".xml") or member.endswith(".rels")):
                continue
            raw = zf.read(member)
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                errors.append(f"{member}: invalid UTF-8 ({e})")
                continue
            m = ILLEGAL_XML_RE.search(txt)
            if m:
                errors.append(f"{member}: illegal XML 1.0 byte 0x{ord(m.group(0)):02X}")
            try:
                ET.fromstring(raw)
            except ET.ParseError as e:
                errors.append(f"{member}: XML parse error ({e})")

        if errors:
            return {"ok": False, "errors": errors}

        doc_root = ET.fromstring(zf.read("word/document.xml"))
        if doc_root.find(".//w:pgSz", NS) is None:
            errors.append("word/document.xml: missing <w:pgSz>")

        body = doc_root.find("./w:body", NS)
        stream_chunks: list[str] = []
        body_prose_chunks: list[str] = []
        data_tables: list[dict[str, Any]] = []
        banner_cards = 0
        headings = 0
        lists = 0
        toc_tabs = 0
        omml_formulas: list[str] = []
        colored_runs = 0
        bold_runs = 0
        supsub_runs = 0
        serif_fonts = 0
        page_breaks = 0
        sect_types: list[str] = []
        two_col_sections = 0

        if body is not None:
            for child in list(body):
                tag = child.tag
                if tag == f"{W_NS}p":
                    pPr = child.find("./w:pPr", NS)
                    if pPr is not None:
                        if pPr.find("./w:outlineLvl", NS) is not None:
                            headings += 1
                        if pPr.find("./w:numPr", NS) is not None:
                            lists += 1
                        tabs = pPr.find("./w:tabs", NS)
                        if tabs is not None:
                            for tb in tabs.findall("./w:tab", NS):
                                if tb.attrib.get(f"{W_NS}leader", "") in ("dot", "hyphen", "underscore"):
                                    toc_tabs += 1
                        shd = pPr.find("./w:shd", NS)
                        if shd is not None:
                            fl = (shd.attrib.get(f"{W_NS}fill", "") or "").upper()
                            if fl and fl not in ("AUTO", "FFFFFF", "NONE"):
                                banner_cards += 1
                        sp = pPr.find("./w:sectPr", NS)
                        if sp is not None:
                            st = sp.find("./w:type", NS)
                            sect_types.append(st.attrib.get(f"{W_NS}val", "nextPage") if st is not None else "nextPage")
                            cols_el = sp.find("./w:cols", NS)
                            if cols_el is not None and int(cols_el.attrib.get(f"{W_NS}num", "1")) >= 2:
                                two_col_sections += 1
                    for br in child.findall(".//w:br", NS):
                        if br.attrib.get(f"{W_NS}type", "") == "page":
                            page_breaks += 1
                    # Inspect runs
                    for rPr in child.findall(".//w:rPr", NS):
                        if rPr.find("./w:b", NS) is not None:
                            bold_runs += 1
                        col_el = rPr.find("./w:color", NS)
                        if col_el is not None:
                            cv = (col_el.attrib.get(f"{W_NS}val", "") or "").upper()
                            if cv and cv not in ("AUTO", "000000", "111111", "1A1A1A", "222222", "333333", "FFFFFF"):
                                colored_runs += 1
                        if rPr.find("./w:vertAlign", NS) is not None:
                            supsub_runs += 1
                        rf = rPr.find("./w:rFonts", NS)
                        if rf is not None:
                            fnames = " ".join(rf.attrib.values()).lower()
                            if any(k in fnames for k in ("simsun", "fangsong", "kaiti", "song", "fang", "times", "cambria", "georgia", "宋体", "仿宋", "楷体")):
                                serif_fonts += 1
                    # OMML math blocks inside paragraph
                    for om in child.findall(".//m:oMath", NS):
                        mt = extract_omml_semantic_text(om)
                        if mt:
                            omml_formulas.append(mt)
                    # Paragraph visible text (keep OMML separate from prose body_text so
                    # prose NED isn't penalized when equations are evaluated via formula_score)
                    p_txt = "".join(t.text or "" for t in child.findall(".//w:t", NS)).strip()
                    m_txt = "".join(t.text or "" for t in child.findall(".//m:t", NS)).strip()
                    full_p = (p_txt + (" " + m_txt if m_txt else "")).strip()
                    if full_p:
                        stream_chunks.append(full_p)
                    if p_txt:
                        body_prose_chunks.append(p_txt)

                elif tag == f"{W_NS}tbl":
                    tinfo = _parse_w_tbl(child)
                    if tinfo["text"]:
                        stream_chunks.append(tinfo["text"])
                    if tinfo["is_card"]:
                        banner_cards += 1
                        if tinfo["text"]:
                            body_prose_chunks.append(tinfo["text"])
                    elif tinfo["nrows"] >= 2 or tinfo["ncols"] >= 2:
                        data_tables.append(tinfo)
                    elif tinfo["text"]:
                        body_prose_chunks.append(tinfo["text"])
                    # Also collect OMML/runs inside tables
                    for om in child.findall(".//m:oMath", NS):
                        mt = "".join(t.text or "" for t in om.findall(".//m:t", NS)).strip()
                        if mt:
                            omml_formulas.append(mt)
                    for rPr in child.findall(".//w:rPr", NS):
                        col_el = rPr.find("./w:color", NS)
                        if col_el is not None:
                            cv = (col_el.attrib.get(f"{W_NS}val", "") or "").upper()
                            if cv and cv not in ("AUTO", "000000", "111111", "1A1A1A", "222222", "333333", "FFFFFF"):
                                colored_runs += 1

                elif tag == f"{W_NS}sectPr":
                    st = child.find("./w:type", NS)
                    sect_types.append(st.attrib.get(f"{W_NS}val", "nextPage") if st is not None else "nextPage")
                    cols_el = child.find("./w:cols", NS)
                    if cols_el is not None and int(cols_el.attrib.get(f"{W_NS}num", "1")) >= 2:
                        two_col_sections += 1

        # Footnotes
        footnote_texts: list[str] = []
        if "word/footnotes.xml" in names:
            fn_root = ET.fromstring(zf.read("word/footnotes.xml"))
            for fn in fn_root.findall("./w:footnote", NS):
                fid = fn.attrib.get(f"{W_NS}id", "0")
                try:
                    if int(fid) <= 0:
                        continue
                except ValueError:
                    continue
                ftxt = "".join(t.text or "" for t in fn.findall(".//w:t", NS)).strip()
                if ftxt:
                    footnote_texts.append(ftxt)
                    stream_chunks.append(ftxt)

        # Headers / Footers
        hf_texts: list[str] = []
        for nm in sorted(names):
            if re.match(r"^word/(header|footer)\d*\.xml$", nm):
                hf_root = ET.fromstring(zf.read(nm))
                htxt = "".join(t.text or "" for t in hf_root.findall(".//w:t", NS)).strip()
                if htxt:
                    hf_texts.append(htxt)

        # Native Charts
        chart_types: list[str] = []
        for nm in sorted(names):
            if re.match(r"^word/charts/chart\d+\.xml$", nm):
                c_root = ET.fromstring(zf.read(nm))
                if c_root.find(".//c:pieChart", NS) is not None:
                    chart_types.append("pie")
                elif c_root.find(".//c:lineChart", NS) is not None:
                    chart_types.append("line")
                elif c_root.find(".//c:barChart", NS) is not None:
                    bc = c_root.find(".//c:barChart", NS)
                    bdir = bc.find("./c:barDir", NS)
                    grp = bc.find("./c:grouping", NS)
                    if bdir is not None and bdir.attrib.get("val") == "bar":
                        chart_types.append("hbar")
                    elif grp is not None and grp.attrib.get("val") in ("stacked", "percentStacked"):
                        chart_types.append("bar_stacked")
                    else:
                        chart_types.append("bar")
                else:
                    chart_types.append("other")

        # In OOXML, section i+1 starts on a new page unless sect_types[i+1] == "continuous"
        section_page_breaks = sum(1 for st in sect_types[1:] if st != "continuous")
        logical_pages = 1 + page_breaks + section_page_breaks
        all_text = "\n".join(stream_chunks)
        body_text = "\n".join(body_prose_chunks)

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "size_bytes": docx_path.stat().st_size,
        "all_text": all_text,
        "body_text": body_text,
        "hf_text": "\n".join(hf_texts),
        "data_tables": data_tables,
        "banner_cards": banner_cards,
        "headings": headings,
        "lists": lists,
        "toc_tabs": toc_tabs,
        "omml_formulas": omml_formulas,
        "footnotes": footnote_texts,
        "headers_footers": hf_texts,
        "charts": chart_types,
        "colored_runs": colored_runs,
        "bold_runs": bold_runs,
        "supsub_runs": supsub_runs,
        "serif_fonts": serif_fonts,
        "logical_pages": logical_pages,
        "two_col_sections": two_col_sections,
    }


# =============================================================================
# Quantitative Scoring Functions
# =============================================================================
def score_reading_order(reading_blocks: list[dict[str, Any]], pred_stream_norm: str) -> float | None:
    """Compute pairwise block ordering concordance (0-100%) across ground-truth reading blocks."""
    if not pred_stream_norm:
        return 0.0 if len(reading_blocks) >= 2 else None

    positions: list[int] = []
    claimed_starts: set[int] = set()

    def find_all(needle: str) -> list[int]:
        out: list[int] = []
        start = 0
        while True:
            idx = pred_stream_norm.find(needle, start)
            if idx < 0:
                break
            out.append(idx)
            start = idx + max(1, len(needle) // 2)
        return out

    for rb in reading_blocks:
        b_norm = norm_alnum(rb.get("text", ""))
        if len(b_norm) < 6:
            continue
        # Try multiple short probes from the block so minor 1-char OCR typos don't miss the block
        probes = []
        L = len(b_norm)
        for frac in (0.0, 0.25, 0.5, 0.72):
            start = int(frac * max(0, L - 8))
            p = b_norm[start:start + min(10, L)]
            if len(p) >= 6 and p not in probes:
                probes.append(p)
        hits: list[int] = []
        for p in probes:
            hits = find_all(p)
            if hits:
                break
        if not hits and L >= 10:
            for frac in (0.1, 0.4, 0.7):
                start = int(frac * max(0, L - 6))
                hits = find_all(b_norm[start:start + 6])
                if hits:
                    break
        if hits:
            # Prefer an occurrence not already claimed by an earlier identical phrase (e.g. header vs signature)
            unclaimed = [h for h in hits if all(abs(h - c) > 6 for c in claimed_starts)]
            chosen = unclaimed[0] if unclaimed else hits[0]
            claimed_starts.add(chosen)
            positions.append(chosen)

    k = len(positions)
    if k < 2:
        return None
    concordant = 0
    total = 0
    for i in range(k):
        for j in range(i + 1, k):
            total += 1
            if positions[i] <= positions[j]:
                concordant += 1
    return 100.0 * concordant / max(1, total)


def score_tables(gt_tables: list[dict[str, Any]], pred_tables: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Match GT tables to predicted <w:tbl> elements and compute mean (TEDS%, S-TEDS%)."""
    if not gt_tables:
        return None, None
    if not pred_tables:
        return 0.0, 0.0

    gt_trees = [_gt_table_to_row_trees(t) for t in gt_tables]
    gt_trees = [t for t in gt_trees if t]
    if not gt_trees:
        return None, None

    pred_trees = [pt["row_trees"] for pt in pred_tables if pt["row_trees"]]
    if not pred_trees:
        return 0.0, 0.0

    # Also check concatenated multi-page continuation table (if multiple GT tables were stitched into 1)
    if len(gt_trees) >= 2 and len(pred_trees) == 1:
        merged_gt = list(gt_trees[0])
        hdr0 = [c[2] for c in gt_trees[0][0]] if gt_trees[0] else []
        for t in gt_trees[1:]:
            if t and [c[2] for c in t[0]] == hdr0:
                merged_gt.extend(t[1:])
            else:
                merged_gt.extend(t)
        m_teds, m_steds = compute_row_tree_teds(merged_gt, pred_trees[0])
        # Compare against independent greedy matching
        used = set()
        t_list, s_list = [], []
        for gt_t in gt_trees:
            best = (-1.0, 0.0, -1)
            for j, pr_t in enumerate(pred_trees):
                if j in used:
                    continue
                td, st = compute_row_tree_teds(gt_t, pr_t)
                if td > best[0]:
                    best = (td, st, j)
            if best[2] >= 0:
                used.add(best[2])
                t_list.append(best[0])
                s_list.append(best[1])
            else:
                t_list.append(0.0)
                s_list.append(0.0)
        if m_teds > statistics.mean(t_list):
            return m_teds, m_steds
        return statistics.mean(t_list), statistics.mean(s_list)

    used: set[int] = set()
    teds_scores: list[float] = []
    steds_scores: list[float] = []
    for gt_t in gt_trees:
        best = (-1.0, 0.0, -1)
        for j, pr_t in enumerate(pred_trees):
            if j in used:
                continue
            td, st = compute_row_tree_teds(gt_t, pr_t)
            if td > best[0]:
                best = (td, st, j)
        if best[2] >= 0:
            used.add(best[2])
            teds_scores.append(best[0])
            steds_scores.append(best[1])
        else:
            teds_scores.append(0.0)
            steds_scores.append(0.0)
    return statistics.mean(teds_scores), statistics.mean(steds_scores)


def score_formulas(gt_eqs: list[str], pred_omml: list[str], pred_all_text: str) -> tuple[float | None, int]:
    """Return (normalized math token recall %, detected OMML count)."""
    if not gt_eqs:
        return None, len(pred_omml)
    gt_toks: list[str] = []
    for eq in gt_eqs:
        gt_toks.extend(latex_to_math_tokens(eq))
    if not gt_toks:
        return None, len(pred_omml)

    pred_toks: list[str] = []
    for om in pred_omml:
        pred_toks.extend(latex_to_math_tokens(om))
    # Also credit formulas rendered cleanly as inline text/Unicode if OMML wasn't emitted,
    # weighted slightly lower (0.7) vs native OMML (1.0) so native OMML is rewarded!
    omml_c = Counter(pred_toks)
    text_c = Counter(latex_to_math_tokens(pred_all_text))
    gt_c = Counter(gt_toks)

    score_num = 0.0
    for tok, cnt in gt_c.items():
        m_omml = min(cnt, omml_c.get(tok, 0))
        rem = cnt - m_omml
        m_txt = min(rem, max(0, text_c.get(tok, 0) - m_omml))
        score_num += m_omml * 1.0 + m_txt * 0.65
    return 100.0 * score_num / max(1, len(gt_toks)), len(pred_omml)


def evaluate_case(case: dict[str, Any], feat: dict[str, Any]) -> dict[str, Any]:
    if not feat.get("ok"):
        return {
            "id": case["id"],
            "category": case["category"],
            "ok_ooxml": False,
            "errors": feat.get("errors", ["failed"]),
            "text_ned": 0.0,
            "char_recall": 0.0,
            "char_precision": 0.0,
            "anchor_recall": 0.0,
            "reading_order": None,
            "noise_leaks": 0,
            "table_teds": 0.0 if case.get("tables") else None,
            "table_steds": 0.0 if case.get("tables") else None,
            "formula_score": 0.0 if case.get("equations") else None,
            "chart_hit": 0.0 if case.get("charts") else None,
            "struct_score": 0.0,
            "struct_failed": ["ooxml_invalid"],
        }

    # Build normalized GT text: compare prose-vs-prose for Text NED (matching OmniDocBench protocol,
    # since tables sit inline in documents and are evaluated separately by TEDS/S-TEDS), while
    # measuring Char Recall & Precision across ALL text (body + tables + footnotes).
    gt_prose_parts = [case.get("full_text", "")]
    for fn in case.get("footnotes") or []:
        gt_prose_parts.append(fn)
    gt_prose_norm = norm_alnum("\n".join(gt_prose_parts))

    gt_all_parts = list(gt_prose_parts)
    for tbl in case.get("tables") or []:
        for row in tbl.get("rows") or []:
            gt_all_parts.append(" ".join(c for c in row if c))
    gt_all_norm = norm_alnum("\n".join(gt_all_parts))

    pred_all_norm = norm_alnum(feat["all_text"])
    pred_body_norm = norm_alnum(feat["body_text"] + ("\n" + "\n".join(feat["footnotes"]) if feat["footnotes"] else ""))

    if (case.get("tables") or case.get("equations")) and gt_prose_norm:
        # Compare body prose directly; if a table wasn't detected as <w:tbl> and fell into body_text,
        # also allow all-text comparison only when pred has no data_tables
        if feat["data_tables"] or feat["omml_formulas"]:
            text_ned = (1.0 - Levenshtein.normalized_distance(gt_prose_norm, pred_body_norm)) * 100.0
        else:
            text_ned = (1.0 - Levenshtein.normalized_distance(gt_all_norm, pred_all_norm)) * 100.0
    elif gt_all_norm:
        text_ned = (1.0 - Levenshtein.normalized_distance(gt_all_norm, pred_all_norm)) * 100.0
    else:
        text_ned = 100.0

    if gt_all_norm:
        cg, cp = Counter(gt_all_norm), Counter(pred_all_norm)
        inter = sum(min(cg[k], cp[k]) for k in cg)
        char_recall = 100.0 * inter / max(1, len(gt_all_norm))
        char_precision = 100.0 * inter / max(1, len(pred_all_norm)) if pred_all_norm else 0.0
    else:
        char_recall = 100.0
        char_precision = 100.0

    pred_norm = pred_all_norm

    # Anchor recall
    anchors = case.get("required_anchors") or []
    pred_plus_hf = norm_alnum(feat["all_text"] + "\n" + feat["hf_text"])
    missed_anchors: list[str] = []
    if anchors:
        hit = 0
        for a in anchors:
            na = norm_alnum(a)
            if not na or na in pred_plus_hf:
                hit += 1
            else:
                missed_anchors.append(a)
        anchor_recall = 100.0 * hit / len(anchors)
    else:
        anchor_recall = 100.0

    # Reading order
    ro_score = score_reading_order(case.get("reading_blocks") or [], pred_norm)

    # Zero-leakage forbidden noise check
    leaked: list[str] = []
    for tok in case.get("forbidden_tokens") or []:
        nt = norm_alnum(tok)
        if nt and nt in pred_plus_hf:
            leaked.append(tok)

    # Table TEDS / S-TEDS
    t_teds, t_steds = score_tables(case.get("tables") or [], feat["data_tables"])

    # Formula score
    f_score, omml_cnt = score_formulas(case.get("equations") or [], feat["omml_formulas"], feat["all_text"])

    # Chart hit rate
    gt_charts = case.get("charts") or []
    chart_hit: float | None = None
    if gt_charts:
        pred_ch = list(feat["charts"])
        # Match types greedily; also grant partial credit for any chart extracted
        used_c = set()
        pts = 0.0
        for gc in gt_charts:
            want = gc.get("type", "")
            matched_idx = -1
            for j, pt in enumerate(pred_ch):
                if j not in used_c and pt == want:
                    matched_idx = j
                    break
            if matched_idx >= 0:
                used_c.add(matched_idx)
                pts += 1.0
            else:
                # Any unmatched chart gets 0.6 credit (detected editable chart, slightly diff subtype)
                for j in range(len(pred_ch)):
                    if j not in used_c:
                        used_c.add(j)
                        pts += 0.6
                        break
        chart_hit = 100.0 * pts / len(gt_charts)

    # Structural expectations checklist
    st = case.get("structure") or {}
    checks_total = 0
    checks_pass = 0
    struct_failed: list[str] = []

    def check(cond: bool, msg: str) -> None:
        nonlocal checks_total, checks_pass
        checks_total += 1
        if cond:
            checks_pass += 1
        else:
            struct_failed.append(msg)

    if st.get("min_tables", 0) > 0:
        check(len(feat["data_tables"]) >= st["min_tables"], f"tables {len(feat['data_tables'])}<{st['min_tables']}")
    if st.get("min_equations", 0) > 0:
        check(omml_cnt >= st["min_equations"], f"omml {omml_cnt}<{st['min_equations']}")
    if st.get("min_charts", 0) > 0:
        check(len(feat["charts"]) >= st["min_charts"], f"charts {len(feat['charts'])}<{st['min_charts']}")
    if st.get("min_headings", 0) > 0:
        check(feat["headings"] >= st["min_headings"], f"headings {feat['headings']}<{st['min_headings']}")
    if st.get("min_lists", 0) > 0:
        check(feat["lists"] >= st["min_lists"], f"lists {feat['lists']}<{st['min_lists']}")
    if st.get("min_footnotes", 0) > 0:
        check(len(feat["footnotes"]) >= st["min_footnotes"], f"footnotes {len(feat['footnotes'])}<{st['min_footnotes']}")
    if st.get("has_toc_tabs"):
        check(feat["toc_tabs"] >= 2, f"toc_tabs {feat['toc_tabs']}<2")
    if st.get("has_banner_card"):
        check(feat["banner_cards"] >= 1, f"banner_cards {feat['banner_cards']}<1")
    if st.get("has_header_or_footer"):
        check(len(feat["headers_footers"]) >= 1, "missing_header_or_footer")
    if st.get("has_colored_runs"):
        check(feat["colored_runs"] >= 1, "missing_colored_runs")
    if st.get("has_serif_font"):
        check(feat["serif_fonts"] >= 1, "missing_serif_font")
    if st.get("min_pages", 0) > 0:
        check(feat["logical_pages"] >= st["min_pages"], f"pages {feat['logical_pages']}<{st['min_pages']}")
    if st.get("max_pages", 0) > 0:
        check(feat["logical_pages"] <= st["max_pages"], f"pages {feat['logical_pages']}>{st['max_pages']}")
    if st.get("expect_split_spread"):
        check(feat["logical_pages"] >= 2, f"spread_not_split(pages={feat['logical_pages']})")
    if st.get("forbid_split_spread"):
        maxp = st.get("max_pages", 1)
        check(feat["logical_pages"] <= maxp, f"false_spread_split(pages={feat['logical_pages']})")
    if st.get("expect_two_col_order") and ro_score is not None:
        check(ro_score >= 85.0, f"2col_order {ro_score:.1f}%<85%")

    struct_score = (100.0 * checks_pass / checks_total) if checks_total > 0 else 100.0

    return {
        "id": case["id"],
        "category": case["category"],
        "ok_ooxml": True,
        "errors": [],
        "text_ned": round(text_ned, 2),
        "char_recall": round(char_recall, 2),
        "char_precision": round(char_precision, 2),
        "anchor_recall": round(anchor_recall, 2),
        "missed_anchors": missed_anchors[:5],
        "reading_order": round(ro_score, 2) if ro_score is not None else None,
        "noise_leaks": len(leaked),
        "leaked_tokens": leaked,
        "table_teds": round(t_teds, 2) if t_teds is not None else None,
        "table_steds": round(t_steds, 2) if t_steds is not None else None,
        "formula_score": round(f_score, 2) if f_score is not None else None,
        "omml_count": omml_cnt,
        "chart_hit": round(chart_hit, 2) if chart_hit is not None else None,
        "pred_charts": feat["charts"],
        "pred_tables": len(feat["data_tables"]),
        "pred_pages": feat["logical_pages"],
        "pred_headings": feat["headings"],
        "pred_lists": feat["lists"],
        "pred_footnotes": len(feat["footnotes"]),
        "struct_score": round(struct_score, 2),
        "struct_failed": struct_failed,
    }


def _avg(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(statistics.mean(clean), 2) if clean else None


def _med(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return round(statistics.median(clean), 2) if clean else None


def run_suite(
    suite_name: str,
    manifest_path: pathlib.Path,
    cli_path: pathlib.Path,
    models_dir: pathlib.Path,
    out_dir: pathlib.Path,
    only_filters: list[str] | None,
    limit: int,
    incremental: bool,
    skip_infer: bool,
    extra_cli_args: list[str],
    timeout_sec: int,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        print(f"[X] manifest not found: {manifest_path}", flush=True)
        return {"suite": suite_name, "error": "manifest_missing", "items": []}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    cases: list[dict[str, Any]] = manifest.get("cases", [])
    if only_filters:
        cases = [
            c for c in cases
            if any(f.lower() in c["id"].lower() or f.lower() in c["category"].lower() for f in only_filters)
        ]
    if limit > 0:
        cases = cases[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    cli_mtime = cli_path.stat().st_mtime if cli_path.is_file() else 0.0

    print(f"\n================ DOCX BENCHMARK: {suite_name} ({len(cases)} docs) ================", flush=True)
    items: list[dict[str, Any]] = []
    t_suite = time.perf_counter()

    for idx, case in enumerate(cases, 1):
        cid = case["id"]
        src = base_dir / case["input"]
        dst = out_dir / f"{cid}.docx"
        dt = 0.0

        if not src.is_file():
            print(f"  [MISS] {cid}: missing input {src}", flush=True)
            continue

        if not skip_infer:
            reuse = False
            if incremental and dst.is_file() and dst.stat().st_size > 512:
                dm = dst.stat().st_mtime
                if dm >= cli_mtime and dm >= src.stat().st_mtime:
                    reuse = True
            if not reuse:
                if dst.exists():
                    dst.unlink()
                cmd = [
                    str(cli_path),
                    "--doc",
                    str(src),
                    "--models",
                    str(models_dir),
                    "--no-auto-download",
                    "--out",
                    str(dst),
                    *case.get("extra_args", []),
                    *extra_cli_args,
                ]
                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_sec,
                    )
                    dt = time.perf_counter() - t0
                    if proc.returncode != 0:
                        feat = {"ok": False, "errors": [f"CLI exit {proc.returncode}: {proc.stderr.strip()[-200:]}"]}
                    else:
                        feat = extract_docx_features(dst)
                except subprocess.TimeoutExpired:
                    dt = time.perf_counter() - t0
                    feat = {"ok": False, "errors": [f"CLI timeout after {timeout_sec}s"]}
            else:
                feat = extract_docx_features(dst)
        else:
            feat = extract_docx_features(dst)

        res = evaluate_case(case, feat)
        res["elapsed_sec"] = round(dt, 2)
        items.append(res)

        ro_s = f"{res['reading_order']:5.1f}%" if res["reading_order"] is not None else "  N/A "
        tb_s = f"{res['table_teds']:5.1f}%" if res["table_teds"] is not None else "  N/A "
        fm_s = f"{res['formula_score']:5.1f}%" if res["formula_score"] is not None else "  N/A "
        ch_s = f"{res['chart_hit']:5.1f}%" if res["chart_hit"] is not None else "  N/A "
        st_tag = "OK " if (res["ok_ooxml"] and res["noise_leaks"] == 0 and res["text_ned"] >= 75.0) else "LOW"
        print(
            f"  [{idx:02d}/{len(cases):02d} {st_tag}] {cid[:36]:36s} | {dt:5.1f}s | "
            f"NED={res['text_ned']:5.1f}% Rec={res['char_recall']:5.1f}% RO={ro_s} "
            f"Tbl={tb_s} Eq={fm_s} Ch={ch_s} Str={res['struct_score']:5.1f}% Leak={res['noise_leaks']}",
            flush=True,
        )
        if res.get("struct_failed"):
            print(f"             struct issues: {', '.join(res['struct_failed'])}", flush=True)
        if res.get("leaked_tokens"):
            print(f"             LEAKED NOISE: {res['leaked_tokens']}", flush=True)
        if not res["ok_ooxml"]:
            print(f"             OOXML ERROR: {res['errors']}", flush=True)

    elapsed_total = round(time.perf_counter() - t_suite, 2)

    # Category & overall summary
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_cat.setdefault(it["category"], []).append(it)

    cat_summary: dict[str, Any] = {}
    print(f"\n--- [{suite_name}] CATEGORY BREAKDOWN ---", flush=True)
    print(f"  {'Category':22s} {'N':>3s} | {'NED':>6s} {'Recall':>6s} {'Anchor':>6s} {'Order':>6s} {'TEDS':>6s} {'S-TEDS':>6s} {'Math':>6s} {'Chart':>6s} {'Struct':>6s} {'Leaks':>5s}", flush=True)
    for cat, clist in sorted(by_cat.items()):
        cs = {
            "count": len(clist),
            "ooxml_pass": sum(1 for x in clist if x["ok_ooxml"]),
            "text_ned": _avg([x["text_ned"] for x in clist]),
            "char_recall": _avg([x["char_recall"] for x in clist]),
            "anchor_recall": _avg([x["anchor_recall"] for x in clist]),
            "reading_order": _avg([x["reading_order"] for x in clist]),
            "table_teds": _avg([x["table_teds"] for x in clist]),
            "table_steds": _avg([x["table_steds"] for x in clist]),
            "formula_score": _avg([x["formula_score"] for x in clist]),
            "chart_hit": _avg([x["chart_hit"] for x in clist]),
            "struct_score": _avg([x["struct_score"] for x in clist]),
            "noise_leaks": sum(x["noise_leaks"] for x in clist),
        }
        cat_summary[cat] = cs
        def fmt(v):
            return f"{v:5.1f}%" if v is not None else "   -  "
        print(
            f"  {cat:22s} {cs['count']:3d} | {fmt(cs['text_ned'])} {fmt(cs['char_recall'])} "
            f"{fmt(cs['anchor_recall'])} {fmt(cs['reading_order'])} {fmt(cs['table_teds'])} "
            f"{fmt(cs['table_steds'])} {fmt(cs['formula_score'])} {fmt(cs['chart_hit'])} "
            f"{fmt(cs['struct_score'])} {cs['noise_leaks']:5d}",
            flush=True,
        )

    overall = {
        "total": len(items),
        "ooxml_valid": sum(1 for x in items if x["ok_ooxml"]),
        "text_ned_mean": _avg([x["text_ned"] for x in items]),
        "text_ned_median": _med([x["text_ned"] for x in items]),
        "char_recall_mean": _avg([x["char_recall"] for x in items]),
        "char_precision_mean": _avg([x["char_precision"] for x in items]),
        "anchor_recall_mean": _avg([x["anchor_recall"] for x in items]),
        "reading_order_mean": _avg([x["reading_order"] for x in items]),
        "table_teds_mean": _avg([x["table_teds"] for x in items]),
        "table_steds_mean": _avg([x["table_steds"] for x in items]),
        "formula_score_mean": _avg([x["formula_score"] for x in items]),
        "chart_hit_mean": _avg([x["chart_hit"] for x in items]),
        "struct_score_mean": _avg([x["struct_score"] for x in items]),
        "total_noise_leaks": sum(x["noise_leaks"] for x in items),
        "elapsed_sec": elapsed_total,
    }

    print(f"\n--- [{suite_name}] OVERALL ({overall['total']} docs, {elapsed_total:.1f}s) ---", flush=True)
    print(
        f"  OOXML Valid: {overall['ooxml_valid']}/{overall['total']} | "
        f"NED: mean={overall['text_ned_mean']}% median={overall['text_ned_median']}% | "
        f"Recall={overall['char_recall_mean']}% Prec={overall['char_precision_mean']}% Anchor={overall['anchor_recall_mean']}%",
        flush=True,
    )
    print(
        f"  Order={overall['reading_order_mean']}% | "
        f"Table TEDS={overall['table_teds_mean']}% S-TEDS={overall['table_steds_mean']}% | "
        f"Math={overall['formula_score_mean']}% | Chart={overall['chart_hit_mean']}% | "
        f"Struct={overall['struct_score_mean']}% | NoiseLeaks={overall['total_noise_leaks']}",
        flush=True,
    )

    # Top-6 weakest cases for rapid diagnosis
    ranked = sorted(items, key=lambda x: (x["text_ned"] * 0.5 + (x["reading_order"] if x["reading_order"] is not None else 100.0) * 0.2 + x["struct_score"] * 0.3))
    print(f"  Weakest 6 cases:", flush=True)
    for w in ranked[:6]:
        print(
            f"    - {w['id']:38s} [{w['category']}] NED={w['text_ned']}% RO={w['reading_order']} TEDS={w['table_teds']} Str={w['struct_score']}% {w.get('struct_failed', [])}",
            flush=True,
        )

    return {
        "suite": suite_name,
        "manifest": str(manifest_path),
        "overall": overall,
        "categories": cat_summary,
        "items": items,
    }


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Quantitative Scanned PDF/Image-to-Word (--doc) Benchmark Harness.")
    ap.add_argument("--suite", choices=("scan", "public", "all"), default="scan")
    ap.add_argument("--cli", default=str(resolve_default_cli()))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--only", nargs="*", default=None, help="Filter case IDs / categories by substring")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on cases per suite")
    ap.add_argument("--incremental", action="store_true", help="Reuse up-to-date .docx newer than CLI & input")
    ap.add_argument("--skip-infer", action="store_true", help="Score existing .docx files without running CLI")
    ap.add_argument("--extra-args", default="", help="Extra CLI arguments (space-separated, e.g. '--doc-vlm auto')")
    ap.add_argument("--timeout", type=int, default=180, help="Per-document CLI timeout in seconds")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    cli_path = pathlib.Path(args.cli)
    if not args.skip_infer and not cli_path.is_file():
        print(f"[X] CLI binary not found: {cli_path}", flush=True)
        return 1

    extra_cli = [tok for tok in args.extra_args.split() if tok]
    suites_to_run: list[tuple[str, pathlib.Path, pathlib.Path]] = []
    if args.suite in ("scan", "all"):
        suites_to_run.append((
            "docx_scan",
            ROOT / "verify" / "benchmarks" / "private" / "docx_scan_bench" / "manifest.json",
            ROOT / "out" / "verify" / "docx_bench_scan",
        ))
    if args.suite in ("public", "all"):
        suites_to_run.append((
            "docx_public",
            ROOT / "verify" / "benchmarks" / "private" / "docx_public" / "manifest.json",
            ROOT / "out" / "verify" / "docx_bench_public",
        ))

    reports: list[dict[str, Any]] = []
    all_ooxml_ok = True
    for sname, mpath, odir in suites_to_run:
        rep = run_suite(
            sname, mpath, cli_path, pathlib.Path(args.models), odir,
            args.only, args.limit, args.incremental, args.skip_infer, extra_cli, args.timeout,
        )
        reports.append(rep)
        ov = rep.get("overall", {})
        if ov.get("ooxml_valid", 0) < ov.get("total", 0) or rep.get("error"):
            all_ooxml_ok = False

    report_path = pathlib.Path(args.json_out) if args.json_out else (ROOT / "out" / "verify" / "reports" / f"docx_bench_{args.suite}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"suites": reports}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[report] saved quantitative scorecard -> {report_path}", flush=True)
    return 0 if all_ooxml_ok else 1


if __name__ == "__main__":
    sys.exit(main())
