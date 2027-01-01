"""Fetch a stratified real-world hold-out benchmark from OmniDocBench v1.5 for scanned Word (--doc) evaluation.

Downloads OmniDocBench.json (cached under out/public_bench_cache/) and fetches a
stratified, zero-leakage subset of real document page PNGs spanning 12 real-world
categories (CN/EN academic papers, financial/research reports, books, colorful textbooks,
exam papers, magazines, 3-column newspapers, PPT slides, hard degraded scans with
watermarks/blur/bleed-through, hard tables, and hard math equations).

Saves images + unified ground-truth manifest.json under:
  verify/benchmarks/private/docx_public/

Usage:
    python tools/bench_gen/fetch_docx_public_benchmark.py [--per-bucket 4] [--seed 20261212]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import pathlib
import random
import re
import subprocess
import sys
from typing import Any
from urllib.parse import quote

from lxml import html as lxml_html

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "out" / "public_bench_cache"
OUT_ROOT = ROOT / "verify" / "benchmarks" / "private" / "docx_public"

META_URLS = [
    "https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/main/OmniDocBench.json",
    "https://hf-mirror.com/datasets/opendatalab/OmniDocBench/resolve/main/OmniDocBench.json",
]
IMG_BASE_URLS = [
    "https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/main/images",
    "https://hf-mirror.com/datasets/opendatalab/OmniDocBench/resolve/main/images",
]

BODY_TEXT_CATS = {
    "title",
    "text_block",
    "table_caption",
    "figure_caption",
    "equation_caption",
    "reference",
    "list_group",
    "code_txt",
}
FOOTNOTE_CATS = {"page_footnote", "table_footnote", "figure_footnote"}


def curl_download(urls: list[str], dest: pathlib.Path, max_time: int = 45) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        rc = subprocess.run(
            [
                "curl.exe",
                "-sS",
                "-f",
                "-L",
                "--retry",
                "3",
                "--connect-timeout",
                "12",
                "--max-time",
                str(max_time),
                "-o",
                str(tmp),
                url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc == 0 and tmp.is_file() and tmp.stat().st_size > 256:
            tmp.replace(dest)
            return True
    if tmp.exists():
        tmp.unlink(missing_ok=True)
    return False


def ensure_metadata() -> list[dict[str, Any]]:
    meta_path = CACHE_DIR / "OmniDocBench.json"
    if not meta_path.is_file() or meta_path.stat().st_size < 10000:
        print("[fetch] downloading OmniDocBench.json metadata...", flush=True)
        if not curl_download(META_URLS, meta_path, max_time=90):
            raise RuntimeError("Failed to download OmniDocBench.json from huggingface.co / hf-mirror.com")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def html_table_to_grid(html_str: str) -> tuple[list[list[str]], list[list[int]]]:
    if not html_str or "<tr" not in html_str.lower():
        return [], []
    wrapped = html_str if "<table" in html_str.lower() else f"<table>{html_str}</table>"
    try:
        doc = lxml_html.fromstring(wrapped)
    except Exception:
        return [], []
    trs = doc.xpath(".//tr")
    if not trs:
        return [], []

    occupied: dict[tuple[int, int], str | None] = {}
    merges: list[list[int]] = []
    max_r = 0
    max_c = 0

    for r_idx, tr in enumerate(trs):
        c_idx = 0
        for cell in tr.xpath("./td|./th"):
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            try:
                rs = max(1, int(cell.attrib.get("rowspan", "1")))
            except ValueError:
                rs = 1
            try:
                cs = max(1, int(cell.attrib.get("colspan", "1")))
            except ValueError:
                cs = 1
            text = " ".join("".join(cell.itertext()).split())
            for dr in range(rs):
                for dc in range(cs):
                    occupied[(r_idx + dr, c_idx + dc)] = text if (dr == 0 and dc == 0) else None
            if rs > 1 or cs > 1:
                merges.append([r_idx + 1, c_idx + 1, r_idx + rs, c_idx + cs])
            max_r = max(max_r, r_idx + rs)
            max_c = max(max_c, c_idx + cs)
            c_idx += cs

    if max_r == 0 or max_c == 0:
        return [], []
    grid = [[occupied.get((r, c), "") or "" for c in range(max_c)] for r in range(max_r)]
    return grid, merges


def strip_latex_delims(s: str) -> str:
    s = re.sub(r"\$\$?", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^}]*)\}", r"\1", s)
    return " ".join(s.split())


def block_sort_key(b: dict[str, Any]) -> tuple[int, float, float]:
    order = b.get("order")
    ord_val = int(order) if isinstance(order, (int, float)) else 10**9
    poly = b.get("poly") or [0, 0, 0, 0, 0, 0, 0, 0]
    y0 = float(min(poly[1::2])) if len(poly) >= 2 else 0.0
    x0 = float(min(poly[0::2])) if len(poly) >= 2 else 0.0
    return (ord_val, y0, x0)


def page_stats(item: dict[str, Any]) -> dict[str, int]:
    dets = [b for b in item.get("layout_dets", []) if not b.get("ignore")]
    text_chars = sum(
        len((b.get("text") or "").strip())
        for b in dets
        if b.get("category_type") in BODY_TEXT_CATS
    )
    tables = sum(1 for b in dets if b.get("category_type") == "table" and (b.get("html") or "").strip())
    eqs = sum(1 for b in dets if b.get("category_type") == "equation_isolated" and (b.get("latex") or "").strip())
    blocks = sum(1 for b in dets if b.get("category_type") in BODY_TEXT_CATS and len((b.get("text") or "").strip()) >= 8)
    return {"text_chars": text_chars, "tables": tables, "eqs": eqs, "blocks": blocks}


def build_case_record(
    cid: str,
    bucket: str,
    rel_img: str,
    item: dict[str, Any],
) -> dict[str, Any]:
    pinfo = item.get("page_info", {})
    pattr = pinfo.get("page_attribute", {})
    dets = sorted(
        [b for b in item.get("layout_dets", []) if not b.get("ignore")],
        key=block_sort_key,
    )

    reading_blocks: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    equations: list[str] = []
    footnotes: list[str] = []
    has_header_footer = False
    title_count = 0

    for b in dets:
        ct = b.get("category_type", "")
        if ct in ("header", "footer", "page_number"):
            has_header_footer = True
            continue
        if ct in FOOTNOTE_CATS:
            t = (b.get("text") or "").strip()
            if t:
                footnotes.append(t)
            continue
        if ct == "table":
            h = (b.get("html") or "").strip()
            if h:
                grid, merges = html_table_to_grid(h)
                if grid:
                    tables.append({"html": h, "rows": grid, "merges": merges})
            continue
        if ct == "equation_isolated":
            lx = (b.get("latex") or "").strip()
            if lx:
                equations.append(lx)
            continue
        if ct in BODY_TEXT_CATS:
            txt = (b.get("text") or "").strip()
            if not txt:
                continue
            if ct == "title":
                title_count += 1
            reading_blocks.append({
                "order": b.get("order"),
                "type": ct,
                "text": txt,
            })

    full_text_parts = [strip_latex_delims(rb["text"]) for rb in reading_blocks]
    full_text = "\n".join(p for p in full_text_parts if p)

    # Extract concise diagnostic anchors from distinct reading blocks (non-LaTeX phrases)
    anchors: list[str] = []
    for rb in reading_blocks:
        clean = strip_latex_delims(rb["text"])
        clean = re.sub(r"\s+", " ", clean).strip()
        if len(clean) >= 6 and "\\" not in clean:
            # Take up to 16 chars / 3 words as a crisp anchor
            if any("\u4e00" <= ch <= "\u9fff" for ch in clean):
                a = re.sub(r"\s+", "", clean)[:10]
            else:
                words = [w for w in re.split(r"\s+", clean) if len(w) >= 3 and w.isalpha()]
                a = " ".join(words[:3])
            if len(a) >= 4 and a not in anchors:
                anchors.append(a)
        if len(anchors) >= 8:
            break

    return {
        "id": cid,
        "category": bucket,
        "source": "OmniDocBench-v1.5",
        "source_image": pinfo.get("image_path", ""),
        "input": rel_img,
        "extra_args": [],
        "attributes": {
            "data_source": pattr.get("data_source", ""),
            "language": pattr.get("language", ""),
            "layout": pattr.get("layout", ""),
            "subset": pattr.get("subset", ""),
            "special_issue": pattr.get("special_issue", []),
            "width": pinfo.get("width", 0),
            "height": pinfo.get("height", 0),
        },
        "reading_blocks": reading_blocks,
        "full_text": full_text,
        "required_anchors": anchors,
        "forbidden_tokens": [],
        "tables": tables,
        "equations": equations,
        "footnotes": footnotes,
        "charts": [],
        "structure": {
            "min_tables": 1 if tables else 0,
            "min_equations": 1 if equations else 0,
            "min_headings": 1 if title_count >= 1 else 0,
            "min_footnotes": 0,
            "has_header_or_footer": has_header_footer,
            "layout": pattr.get("layout", "single_column"),
        },
    }


def select_stratified(meta: list[dict[str, Any]], per_bucket: int, seed: int) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(seed)
    used_imgs: set[str] = set()
    chosen: list[tuple[str, dict[str, Any]]] = []

    def pick(bucket: str, pred, count: int, prefer_multi_col: bool = False):
        cands = []
        for d in meta:
            ip = d.get("page_info", {}).get("image_path", "")
            if not ip or ip in used_imgs:
                continue
            pattr = d.get("page_info", {}).get("page_attribute", {})
            st = page_stats(d)
            if pred(pattr, st):
                cands.append((d, pattr, st))
        rng.shuffle(cands)
        if prefer_multi_col:
            cands.sort(key=lambda x: 0 if x[1].get("layout") in ("double_column", "three_column", "1andmore_column") else 1)
        picked = 0
        # Balance zh / en inside mixed buckets when possible
        zh_c = [c for c in cands if "chinese" in c[1].get("language", "") or c[1].get("language") == "en_ch_mixed"]
        en_c = [c for c in cands if c[1].get("language") == "english"]
        interleaved = []
        for i in range(max(len(zh_c), len(en_c))):
            if i < len(zh_c):
                interleaved.append(zh_c[i])
            if i < len(en_c):
                interleaved.append(en_c[i])
        seen_ids = {id(c[0]) for c in interleaved}
        for c in cands:
            if id(c[0]) not in seen_ids:
                interleaved.append(c)

        for d, _, _ in interleaved:
            if picked >= count:
                break
            ip = d["page_info"]["image_path"]
            if ip in used_imgs:
                continue
            used_imgs.add(ip)
            chosen.append((bucket, d))
            picked += 1
        print(f"  [select] {bucket:20s}: {picked}/{count} (pool={len(cands)})", flush=True)

    # 12 diverse real-world strata covering all document types, scripts, layouts & hard issues
    pick(
        "layout_hard",
        lambda a, s: a.get("subset") == "layout_hard"
        and s["text_chars"] >= 120 and s["blocks"] >= 3,
        per_bucket,
        prefer_multi_col=True,
    )
    pick(
        "academic_en",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "academic_literature"
        and a.get("language") == "english"
        and s["text_chars"] >= 250 and s["blocks"] >= 3,
        per_bucket,
        prefer_multi_col=True,
    )
    pick(
        "research_report",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "research_report"
        and (s["text_chars"] >= 120 or s["tables"] >= 1),
        per_bucket,
    )
    pick(
        "book",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "book"
        and s["text_chars"] >= 200 and s["blocks"] >= 3,
        per_bucket,
    )
    pick(
        "colorful_textbook",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "colorful_textbook"
        and s["text_chars"] >= 120 and s["blocks"] >= 3,
        per_bucket,
    )
    pick(
        "exam_paper",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "exam_paper"
        and s["text_chars"] >= 120 and s["blocks"] >= 3,
        per_bucket,
    )
    pick(
        "magazine",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "magazine"
        and s["text_chars"] >= 200 and s["blocks"] >= 3,
        per_bucket,
        prefer_multi_col=True,
    )
    pick(
        "newspaper",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "newspaper"
        and a.get("layout") in ("three_column", "double_column", "1andmore_column")
        and s["text_chars"] >= 250 and s["blocks"] >= 4,
        per_bucket,
        prefer_multi_col=True,
    )
    pick(
        "ppt_slides",
        lambda a, s: a.get("subset") == "v1.5"
        and a.get("data_source") == "PPT2PDF"
        and s["text_chars"] >= 60 and s["blocks"] >= 2,
        per_bucket,
    )
    pick(
        "scan_hard_degrad",
        lambda a, s: any(
            si in (a.get("special_issue") or [])
            for si in ("fuzzy_scan", "watermark", "with_watermark", "transparent_pages", "geometric_deformation")
        )
        and (s["text_chars"] >= 100 or s["tables"] >= 1),
        per_bucket,
    )
    pick(
        "table_hard",
        lambda a, s: (a.get("subset") == "table_hard" or s["tables"] >= 1)
        and s["tables"] >= 1,
        per_bucket,
    )
    pick(
        "equation_hard",
        lambda a, s: s["eqs"] >= 2 and s["text_chars"] >= 80,
        per_bucket,
    )
    return chosen


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Fetch stratified real-world OmniDocBench v1.5 hold-out set.")
    ap.add_argument("--per-bucket", type=int, default=4, help="Pages per category (12 categories -> default 48 pages)")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--workers", type=int, default=6, help="Parallel image download workers")
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    args = ap.parse_args()

    out_root = pathlib.Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    meta = ensure_metadata()
    print(f"[info] loaded OmniDocBench metadata: {len(meta)} total pages", flush=True)

    selected = select_stratified(meta, args.per_bucket, args.seed)
    print(f"[info] selected {len(selected)} stratified real-world pages across 12 categories", flush=True)

    download_tasks: list[tuple[int, str, dict[str, Any], pathlib.Path, str]] = []
    for idx, (bucket, item) in enumerate(selected, 1):
        img_name = item["page_info"]["image_path"]
        safe_stem = re.sub(r"[^0-9A-Za-z._-]+", "_", pathlib.Path(img_name).stem)[:48]
        cid = f"omni_{idx:02d}_{bucket}_{safe_stem}"
        ext = pathlib.Path(img_name).suffix or ".png"
        rel_path = f"{bucket}/{cid}{ext}"
        dest = out_root / rel_path
        download_tasks.append((idx, bucket, item, dest, rel_path))

    def dl_one(task: tuple[int, str, dict[str, Any], pathlib.Path, str]) -> tuple[bool, tuple[int, str, dict[str, Any], pathlib.Path, str]]:
        _, _, item, dest, _ = task
        if dest.is_file() and dest.stat().st_size > 1024:
            return True, task
        img_name = item["page_info"]["image_path"]
        enc_name = quote(img_name, safe="/._-@()")
        urls = [f"{base}/{enc_name}" for base in IMG_BASE_URLS]
        ok = curl_download(urls, dest, max_time=60)
        return ok, task

    cases: list[dict[str, Any]] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(dl_one, t) for t in download_tasks]
        done_cnt = 0
        for fut in as_completed(futs):
            ok, task = fut.result()
            done_cnt += 1
            idx, bucket, item, dest, rel_path = task
            cid = dest.stem
            if ok:
                cases.append(build_case_record(cid, bucket, rel_path, item))
                if done_cnt % 8 == 0 or done_cnt == len(download_tasks):
                    print(f"  [download] {done_cnt}/{len(download_tasks)} ready...", flush=True)
            else:
                failed += 1
                print(f"  [WARN] failed to download {item['page_info']['image_path']}", flush=True)

    cases.sort(key=lambda c: c["id"])
    manifest = {
        "suite": "docx_public",
        "source": "opendatalab/OmniDocBench (v1.5 + hard splits)",
        "seed": args.seed,
        "per_bucket": args.per_bucket,
        "total_cases": len(cases),
        "cases": cases,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[done] saved {len(cases)} real-world pages ({failed} failed) -> {manifest_path}", flush=True)
    return 0 if len(cases) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
