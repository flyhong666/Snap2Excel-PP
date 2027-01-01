"""End-to-end verification for the full-page Word (.docx) conversion pipeline (--doc).

Verifies that Snap2Excel-PP-cli.exe --doc produces valid, Word-compatible OOXML archives:
  1. Valid ZIP container containing [Content_Types].xml, _rels/.rels, and word/document.xml.
  2. Every XML/rels entry inside the .docx has zero illegal XML 1.0 control characters and
     parses strictly via xml.etree.ElementTree.
  3. Structural expectations per document: tables (<w:tbl>), text runs (<w:t>), section
     page geometry (<w:pgSz>), and native editable charts (word/charts/chart*.xml) on vector
     chart samples.

Usage:
    python tools/verify_docx.py [--cli build/Snap2Excel-PP-cli.exe] [--include-ocr]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Illegal XML 1.0 control bytes: 0x00-0x08, 0x0B, 0x0C, 0x0E-0x1F
ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
}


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


def inspect_docx(docx_path: pathlib.Path) -> dict[str, Any]:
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

        # Validate every XML / .rels part for XML-1.0 legality and well-formedness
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
                errors.append(f"{member}: contains illegal XML 1.0 control byte 0x{ord(m.group(0)):02X}")
            try:
                ET.fromstring(raw)
            except ET.ParseError as e:
                errors.append(f"{member}: XML parse error ({e})")

        tables = 0
        paragraphs = 0
        text_chars = 0
        has_pg_sz = False
        charts = len([n for n in names if n.startswith("word/charts/chart") and n.endswith(".xml")])
        embedded_xlsx = len([n for n in names if n.startswith("word/embeddings/") and n.endswith(".xlsx")])

        if "word/document.xml" in names and not errors:
            root = ET.fromstring(zf.read("word/document.xml"))
            tables = len(root.findall(".//w:tbl", NS))
            paragraphs = len(root.findall(".//w:p", NS))
            has_pg_sz = root.find(".//w:pgSz", NS) is not None
            for t_el in root.findall(".//w:t", NS):
                if t_el.text:
                    text_chars += len(t_el.text.strip())
            if not has_pg_sz:
                errors.append("word/document.xml: missing <w:pgSz> section geometry")
            if text_chars == 0 and charts == 0:
                errors.append("word/document.xml: zero extracted text characters and zero charts")

    return {
        "ok": len(errors) == 0,
        "size_bytes": docx_path.stat().st_size,
        "tables": tables,
        "paragraphs": paragraphs,
        "text_chars": text_chars,
        "charts": charts,
        "embedded_xlsx": embedded_xlsx,
        "errors": errors,
    }


def discover_cases(include_ocr: bool) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    bank_simple = ROOT / "verify" / "golden" / "private" / "bank_statement_simple_online_1p.pdf"
    if bank_simple.is_file():
        cases.append({
            "path": bank_simple,
            "extra_args": [],
            "min_tables": 1,
            "min_charts": 0,
        })

    suite_dir = ROOT / "verify" / "benchmarks" / "private" / "docx_suite"
    if suite_dir.is_dir():
        electronic_specs = [
            ("01_图文混排_综合报告.pdf", 1, 0),
            ("02_双栏排版_期刊文章.pdf", 0, 0),
            ("03_旋转与裁剪页_Rotate_CropBox.pdf", 0, 0),
            ("04_三线表与无线表_学术财务.pdf", 1, 0),
            ("05_矢量图表_柱折饼综合.pdf", 0, 1),
        ]
        for fname, min_tbl, min_chart in electronic_specs:
            p = suite_dir / fname
            if p.is_file():
                cases.append({
                    "path": p,
                    "extra_args": [],
                    "min_tables": min_tbl,
                    "min_charts": min_chart,
                })
        if include_ocr:
            ocr_specs = [
                ("06_纯扫描页_高分栅格PDF.pdf", [], 2, 0),
                ("07_纯图片_整页文档截图.png", [], 1, 0),
                ("05_矢量图表_柱折饼综合.pdf", ["--pdf-force-ocr"], 0, 3),
            ]
            for fname, extra, min_tbl, min_chart in ocr_specs:
                p = suite_dir / fname
                if p.is_file():
                    cases.append({
                        "path": p,
                        "extra_args": extra,
                        "min_tables": min_tbl,
                        "min_charts": min_chart,
                    })

    if not cases and include_ocr:
        pub_img = ROOT / "verify" / "golden" / "public" / "Clipboard_20261206_145958.png"
        if pub_img.is_file():
            cases.append({
                "path": pub_img,
                "extra_args": [],
                "min_tables": 1,
                "min_charts": 0,
            })

    return cases


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="End-to-end verification of --doc (.docx) pipeline.")
    ap.add_argument("--cli", default=str(resolve_default_cli()))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--include-ocr", action="store_true", help="Also run scanned/image --doc cases")
    args = ap.parse_args()

    cli_path = pathlib.Path(args.cli)
    if not cli_path.is_file():
        print(f"[X] CLI binary not found: {cli_path}", flush=True)
        return 1

    cases = discover_cases(include_ocr=args.include_ocr)
    if not cases:
        print("[skip] no local electronic PDF samples present for fast --doc check (pass --include-ocr for image test)", flush=True)
        return 0

    out_dir = ROOT / "out" / "verify" / "docx"
    out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for case in cases:
        src: pathlib.Path = case["path"]
        suffix = "_ocr" if "--pdf-force-ocr" in case["extra_args"] else ""
        dst = out_dir / f"{src.stem}{suffix}.docx"
        if dst.exists():
            dst.unlink()
        t0 = time.perf_counter()
        cmd = [
            str(cli_path),
            "--doc",
            str(src),
            "--models",
            str(args.models),
            "--no-auto-download",
            "--out",
            str(dst),
            *case["extra_args"],
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        dt = time.perf_counter() - t0

        info = inspect_docx(dst) if proc.returncode == 0 else {"ok": False, "errors": [f"CLI exited {proc.returncode}: {proc.stderr.strip()[-240:]}"]}
        if info["ok"]:
            if info["tables"] < case["min_tables"]:
                info["ok"] = False
                info["errors"].append(f"expected >= {case['min_tables']} table(s), got {info['tables']}")
            if info["charts"] < case["min_charts"]:
                info["ok"] = False
                info["errors"].append(f"expected >= {case['min_charts']} editable chart(s), got {info['charts']}")

        status = "PASS" if info["ok"] else "FAIL"
        if not info["ok"]:
            failures += 1
        print(
            f"  [{status}] {src.name:46s} | {dt:5.2f}s | "
            f"tbl={info.get('tables', 0)} para={info.get('paragraphs', 0)} "
            f"charts={info.get('charts', 0)} chars={info.get('text_chars', 0)}",
            flush=True,
        )
        for err in info.get("errors", []):
            print(f"         error: {err}", flush=True)
        results.append({"input": src.name, "elapsed_sec": round(dt, 2), **info})

    elapsed_all = time.perf_counter() - t_all
    report_dir = ROOT / "out" / "verify" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "docx_pipeline.json"
    report_path.write_text(
        json.dumps({"total": len(cases), "failed": failures, "elapsed_sec": round(elapsed_all, 2), "items": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[summary:docx] {len(cases) - failures}/{len(cases)} document(s) passed, {failures} failed ({elapsed_all:.1f}s)", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
