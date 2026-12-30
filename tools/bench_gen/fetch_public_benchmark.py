"""Fetch a stratified real-world external hold-out benchmark from PubTabNet and FinTabNet.

Uses HTTP byte-range requests via curl.exe + pyarrow.parquet.ParquetFile so only
the tiny parquet footer and 1-3 row groups (~10-30 MB total instead of ~370 MB)
are transferred from hf-mirror.com.

Saves PNG images and exact ground-truth .xlsx workbooks (preserving rowspan/colspan
merges) under:
  verify/private/holdout_public/
    pubtabnet_simple/
    pubtabnet_complex/
    fintabnet_simple/
    fintabnet_complex/

Usage:
    python tools/fetch_public_benchmark.py [--per-bucket 25] [--seed 20261212]
"""
import argparse
import io
import pathlib
import random
import subprocess
import sys

import openpyxl
import pyarrow.parquet as pq
from lxml import html as lxml_html
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "verify" / "benchmarks" / "private" / "holdout_public"

SOURCES = {
    "pubtabnet": "https://hf-mirror.com/datasets/apoidea/pubtabnet-html/resolve/main/data/validation-00000-of-00001.parquet",
    "fintabnet": "https://hf-mirror.com/datasets/docling-project/FinTabNet_OTSL/resolve/main/data/test-00000-of-00002-7d6f82c6161b0377.parquet",
}


def resolve_url(url):
    eff = subprocess.check_output(
        ["curl.exe", "-sS", "-I", "-L", "-o", "NUL", "-w", "%{url_effective}", url],
        text=True,
    ).strip()
    hdr = subprocess.check_output(
        ["curl.exe", "-sS", "-I", "-L", url],
        text=True,
        errors="ignore",
    )
    cl = 0
    for line in hdr.splitlines():
        if line.lower().startswith("content-length:"):
            cl = int(line.split(":", 1)[1].strip())
    return eff, cl


class CurlRangeFile(io.RawIOBase):
    """Seekable read-only file backed by curl.exe HTTP byte-range requests."""

    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        data = subprocess.check_output(
            ["curl.exe", "-sS", "-f", "--retry", "5", "--retry-all-errors", "--connect-timeout", "15", "--max-time", "90", "-r", f"{self.pos}-{end}", self.url]
        )
        self.pos += len(data)
        return data


def html_table_to_grid(html_str):
    if not html_str or "<tr" not in html_str.lower():
        return [], [], False
    wrapped = html_str if "<table" in html_str.lower() else f"<table>{html_str}</table>"
    doc = lxml_html.fromstring(wrapped)
    trs = doc.xpath(".//tr")
    if not trs:
        return [], [], False

    occupied = {}
    merges = []
    has_span = False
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
            if rs > 1 or cs > 1:
                has_span = True
            text = " ".join("".join(cell.itertext()).split())
            for dr in range(rs):
                for dc in range(cs):
                    occupied[(r_idx + dr, c_idx + dc)] = text if (dr == 0 and dc == 0) else None
            if rs > 1 or cs > 1:
                merges.append((r_idx + 1, c_idx + 1, r_idx + rs, c_idx + cs))
            max_r = max(max_r, r_idx + rs)
            max_c = max(max_c, c_idx + cs)
            c_idx += cs

    if max_r == 0 or max_c == 0:
        return [], [], False

    grid = [[occupied.get((r, c), "") for c in range(max_c)] for r in range(max_r)]
    return grid, merges, has_span


def save_xlsx(path, grid, merges):
    wb = openpyxl.Workbook()
    ws = wb.active
    for r_idx, row in enumerate(grid, 1):
        for c_idx, val in enumerate(row, 1):
            if val is not None and val != "":
                ws.cell(r_idx, c_idx, val)
    for r1, c1, r2, c2 in merges:
        ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def extract_image_bytes(img_col_val):
    if isinstance(img_col_val, dict):
        return img_col_val.get("bytes")
    if isinstance(img_col_val, (bytes, bytearray)):
        return bytes(img_col_val)
    return None


def rebuild_fintabnet_html(html_tokens, cells):
    if isinstance(html_tokens, str):
        return html_tokens
    if not isinstance(html_tokens, list):
        return ""
    if isinstance(cells, list) and len(cells) == 1 and isinstance(cells[0], list):
        cells = cells[0]
    out = []
    cell_idx = 0
    i = 0
    n = len(html_tokens)
    while i < n:
        tok = html_tokens[i]
        if tok == "<td>" and i + 1 < n and html_tokens[i + 1] == "</td>":
            txt = ""
            if cells and cell_idx < len(cells):
                c = cells[cell_idx]
                if isinstance(c, dict):
                    toks = c.get("tokens", [])
                    txt = "".join(t for t in toks if not (t.startswith("<") and t.endswith(">")))
                elif isinstance(c, str):
                    txt = c
            cell_idx += 1
            out.append(f"<td>{txt}</td>")
            i += 2
        elif tok == "<td" and i + 2 < n:
            j = i + 1
            tag = "<td"
            while j < n and html_tokens[j] != ">":
                tag += html_tokens[j]
                j += 1
            tag += ">"
            txt = ""
            if cells and cell_idx < len(cells):
                c = cells[cell_idx]
                if isinstance(c, dict):
                    toks = c.get("tokens", [])
                    txt = "".join(t for t in toks if not (t.startswith("<") and t.endswith(">")))
                elif isinstance(c, str):
                    txt = c
            cell_idx += 1
            if j + 1 < n and html_tokens[j + 1] == "</td>":
                out.append(f"{tag}{txt}</td>")
                i = j + 2
            else:
                out.append(f"{tag}{txt}")
                i = j + 1
        else:
            out.append(tok)
            i += 1
    return "".join(out)


def sample_pubtabnet(out_root, per_bucket, rng):
    eff, sz = resolve_url(SOURCES["pubtabnet"])
    pf = pq.ParquetFile(CurlRangeFile(eff, sz))
    cols = pf.schema.names
    html_col = "html_table" if "html_table" in cols else "html"
    rg_ids = list(range(pf.num_row_groups))
    rng.shuffle(rg_ids)

    simple_items, complex_items = [], []
    for rg_id in rg_ids:
        if len(simple_items) >= per_bucket and len(complex_items) >= per_bucket:
            break
        print(f"[pubtabnet] reading row_group {rg_id}...", flush=True)
        tbl = pf.read_row_group(rg_id, columns=[html_col, "image"])
        htmls = tbl[html_col].to_pylist()
        imgs = tbl["image"]
        order = list(range(len(htmls)))
        rng.shuffle(order)
        for i in order:
            if len(simple_items) >= per_bucket and len(complex_items) >= per_bucket:
                break
            h = htmls[i]
            if not h or len(h) > 35000:
                continue
            grid, merges, has_span = html_table_to_grid(h)
            if not grid:
                continue
            nrows, ncols = len(grid), len(grid[0])
            non_empty = sum(1 for r in grid for v in r if v)
            if nrows < 3 or ncols < 3 or nrows > 32 or ncols > 14 or non_empty < 8:
                continue
            raw = extract_image_bytes(imgs[i].as_py())
            if not raw:
                continue
            if has_span and len(complex_items) < per_bucket:
                complex_items.append((raw, grid, merges))
            elif (not has_span) and len(simple_items) < per_bucket:
                simple_items.append((raw, grid, merges))

    for bucket, items in [("pubtabnet_simple", simple_items), ("pubtabnet_complex", complex_items)]:
        bdir = out_root / bucket
        bdir.mkdir(parents=True, exist_ok=True)
        for seq, (raw, grid, merges) in enumerate(items, 1):
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            stem = f"{bucket}_{seq:02d}"
            im.save(bdir / f"{stem}.png")
            save_xlsx(bdir / f"{stem}.xlsx", grid, merges)
        print(f"  saved {len(items)} samples -> {bdir}", flush=True)


def sample_fintabnet(out_root, per_bucket, rng):
    eff, sz = resolve_url(SOURCES["fintabnet"])
    pf = pq.ParquetFile(CurlRangeFile(eff, sz))
    cols = pf.schema_arrow.names
    read_cols = [c for c in ("html", "html_restored", "cells", "image") if c in cols]
    rg_ids = list(range(pf.num_row_groups))
    rng.shuffle(rg_ids)

    simple_items, complex_items = [], []
    for rg_id in rg_ids:
        if len(simple_items) >= per_bucket and len(complex_items) >= per_bucket:
            break
        print(f"[fintabnet] reading row_group {rg_id}...", flush=True)
        tbl = pf.read_row_group(rg_id, columns=read_cols)
        html_col = "html" if "html" in read_cols else "html_restored"
        htmls = tbl[html_col].to_pylist()
        cells_list = tbl["cells"].to_pylist() if "cells" in read_cols else [None] * len(htmls)
        imgs = tbl["image"]
        order = list(range(len(htmls)))
        rng.shuffle(order)
        for i in order:
            if len(simple_items) >= per_bucket and len(complex_items) >= per_bucket:
                break
            h = rebuild_fintabnet_html(htmls[i], cells_list[i])
            if not h or len(h) > 35000:
                continue
            grid, merges, has_span = html_table_to_grid(h)
            if not grid:
                continue
            nrows, ncols = len(grid), len(grid[0])
            non_empty = sum(1 for r in grid for v in r if v)
            if nrows < 3 or ncols < 3 or nrows > 32 or ncols > 14 or non_empty < 8:
                continue
            raw = extract_image_bytes(imgs[i].as_py())
            if not raw:
                continue
            if has_span and len(complex_items) < per_bucket:
                complex_items.append((raw, grid, merges))
            elif (not has_span) and len(simple_items) < per_bucket:
                simple_items.append((raw, grid, merges))

    for bucket, items in [("fintabnet_simple", simple_items), ("fintabnet_complex", complex_items)]:
        bdir = out_root / bucket
        bdir.mkdir(parents=True, exist_ok=True)
        for seq, (raw, grid, merges) in enumerate(items, 1):
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            stem = f"{bucket}_{seq:02d}"
            im.save(bdir / f"{stem}.png")
            save_xlsx(bdir / f"{stem}.xlsx", grid, merges)
        print(f"  saved {len(items)} samples -> {bdir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-bucket", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    if len(list((OUT_ROOT / "pubtabnet_simple").glob("*.png"))) < args.per_bucket or len(list((OUT_ROOT / "pubtabnet_complex").glob("*.png"))) < args.per_bucket:
        sample_pubtabnet(OUT_ROOT, args.per_bucket, rng)
    else:
        print("[pubtabnet] already present, skipping", flush=True)
    sample_fintabnet(OUT_ROOT, args.per_bucket, rng)
    print(f"Done. Public hold-out corpus ready at {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
