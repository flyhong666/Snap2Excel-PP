"""Compare two .xlsx workbooks across sheets, cell values, and merged-cell spans.

Usage:
    python tools/compare_xlsx.py <expected.xlsx> <actual.xlsx> [--json]
                                 [--allow-diffs-json '[{"sheet":0,"row":29,"col":11,"expected":"钦北区","actual":"饮北区"}]']

Exit code 0 when all sheets, merged ranges, and cells match (excluding explicitly
allowed known diffs that still match their exact expected->actual signature), 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import openpyxl

warnings.filterwarnings(
    "ignore",
    message="Workbook contains no default style.*",
    category=UserWarning,
)


def _norm_merges(ws) -> set[tuple[int, int, int, int]]:
    out: set[tuple[int, int, int, int]] = set()
    for rng in ws.merged_cells.ranges:
        if rng.max_row > rng.min_row or rng.max_col > rng.min_col:
            out.add((rng.min_row, rng.min_col, rng.max_row, rng.max_col))
    return out


def _load_workbook_sheets(path: Path) -> list[dict[str, Any]]:
    wb = openpyxl.load_workbook(path, data_only=False)
    sheets = []
    for ws in wb.worksheets:
        rows = []
        for row in ws.iter_rows(values_only=True):
            rows.append(["" if v is None else str(v) for v in row])
        while rows and all(c == "" for c in rows[-1]):
            rows.pop()
        if rows:
            max_used_col = 0
            for r in rows:
                for idx, val in enumerate(r):
                    if val != "":
                        max_used_col = max(max_used_col, idx + 1)
            for mr in _norm_merges(ws):
                max_used_col = max(max_used_col, mr[3])
            rows = [r[:max_used_col] for r in rows]
        sheets.append({
            "title": ws.title,
            "rows": rows,
            "merges": _norm_merges(ws),
        })
    wb.close()
    return sheets


def compare_workbooks(
    expected_path: str | Path,
    actual_path: str | Path,
    known_diffs: list[dict[str, Any]] | None = None,
    known_merge_diffs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exp_sheets = _load_workbook_sheets(Path(expected_path))
    act_sheets = _load_workbook_sheets(Path(actual_path))

    allowed_map: dict[tuple[int, int, int], tuple[str, str]] = {}
    for item in (known_diffs or []):
        key = (int(item.get("sheet", 0)), int(item["row"]), int(item["col"]))
        allowed_map[key] = (str(item["expected"]), str(item["actual"]))

    allowed_missing_merges: set[tuple[int, int, int, int]] = {
        tuple(int(x) for x in m) for m in (known_merge_diffs or {}).get("missing", [])
    }
    allowed_extra_merges: set[tuple[int, int, int, int]] = {
        tuple(int(x) for x in m) for m in (known_merge_diffs or {}).get("extra", [])
    }

    sheet_count_mismatch = len(exp_sheets) != len(act_sheets)
    unexpected_cells: list[dict[str, Any]] = []
    tolerated_cells: list[dict[str, Any]] = []
    merge_mismatches: list[dict[str, Any]] = []
    tolerated_merges = 0
    shapes: list[dict[str, Any]] = []

    num_sheets = max(len(exp_sheets), len(act_sheets))
    for s_idx in range(num_sheets):
        es = exp_sheets[s_idx] if s_idx < len(exp_sheets) else {"title": "<missing>", "rows": [], "merges": set()}
        as_ = act_sheets[s_idx] if s_idx < len(act_sheets) else {"title": "<missing>", "rows": [], "merges": set()}

        e_rows, a_rows = es["rows"], as_["rows"]
        er_n = len(e_rows)
        ec_n = max((len(r) for r in e_rows), default=0)
        ar_n = len(a_rows)
        ac_n = max((len(r) for r in a_rows), default=0)
        nr = max(er_n, ar_n)
        nc = max(ec_n, ac_n)
        shapes.append({
            "sheet": s_idx,
            "expected_shape": [er_n, ec_n],
            "actual_shape": [ar_n, ac_n],
            "expected_merges": len(es["merges"]),
            "actual_merges": len(as_["merges"]),
        })

        for r in range(nr):
            for c in range(nc):
                ev = e_rows[r][c] if r < er_n and c < len(e_rows[r]) else ""
                av = a_rows[r][c] if r < ar_n and c < len(a_rows[r]) else ""
                if ev != av:
                    key = (s_idx, r + 1, c + 1)
                    rec = {
                        "sheet": s_idx,
                        "row": r + 1,
                        "col": c + 1,
                        "expected": ev,
                        "actual": av,
                    }
                    if key in allowed_map and allowed_map[key] == (ev, av):
                        tolerated_cells.append(rec)
                    else:
                        unexpected_cells.append(rec)

        raw_missing = es["merges"] - as_["merges"]
        raw_extra = as_["merges"] - es["merges"]
        if s_idx == 0:
            tolerated_merges += len(raw_missing & allowed_missing_merges) + len(raw_extra & allowed_extra_merges)
            missing_merges = sorted(raw_missing - allowed_missing_merges)
            extra_merges = sorted(raw_extra - allowed_extra_merges)
        else:
            missing_merges = sorted(raw_missing)
            extra_merges = sorted(raw_extra)
        if missing_merges or extra_merges:
            merge_mismatches.append({
                "sheet": s_idx,
                "missing": [list(m) for m in missing_merges],
                "extra": [list(m) for m in extra_merges],
            })

    ok = (not sheet_count_mismatch) and (not unexpected_cells) and (not merge_mismatches)
    return {
        "ok": ok,
        "expected_sheets": len(exp_sheets),
        "actual_sheets": len(act_sheets),
        "shapes": shapes,
        "unexpected_cell_diffs": unexpected_cells,
        "tolerated_known_diffs": tolerated_cells,
        "tolerated_merge_diffs": tolerated_merges,
        "merge_mismatches": merge_mismatches,
    }


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Compare two .xlsx workbooks (cells + merged spans + sheets).")
    ap.add_argument("expected")
    ap.add_argument("actual")
    ap.add_argument("--allow-diffs-json", default="[]")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    known = json.loads(args.allow_diffs_json)
    res = compare_workbooks(args.expected, args.actual, known_diffs=known)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 1

    if res["expected_sheets"] != res["actual_sheets"]:
        print(f"[sheet-count] expected={res['expected_sheets']} actual={res['actual_sheets']}")

    for d in res["unexpected_cell_diffs"][:30]:
        prefix = f"[S{d['sheet'] + 1} " if res["expected_sheets"] > 1 else "["
        print(f"{prefix}{d['row']},{d['col']}] expected={d['expected']!r} actual={d['actual']!r}")
    if len(res["unexpected_cell_diffs"]) > 30:
        print(f"... and {len(res['unexpected_cell_diffs']) - 30} more cell diff(s)")

    for mm in res["merge_mismatches"]:
        for r1, c1, r2, c2 in mm["missing"][:15]:
            print(f"[merge missing] R{r1}C{c1}:R{r2}C{c2}")
        for r1, c1, r2, c2 in mm["extra"][:15]:
            print(f"[merge extra]   R{r1}C{c1}:R{r2}C{c2}")

    s0 = res["shapes"][0] if res["shapes"] else {"expected_shape": [0, 0], "actual_shape": [0, 0], "expected_merges": 0, "actual_merges": 0}
    er, ec = s0["expected_shape"]
    ar, ac = s0["actual_shape"]
    shape_str = f"{er}x{ec}" if (er, ec) == (ar, ac) else f"{er}x{ec} -> {ar}x{ac}"
    merge_err_cnt = sum(len(m["missing"]) + len(m["extra"]) for m in res["merge_mismatches"])
    tol_note = f" ({len(res['tolerated_known_diffs'])} known tolerated)" if res["tolerated_known_diffs"] else ""
    print(
        f"{shape_str} (merges {s0['actual_merges']}/{s0['expected_merges']}), "
        f"{len(res['unexpected_cell_diffs'])} unexpected cell diff(s), "
        f"{merge_err_cnt} merge diff(s){tol_note}"
    )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
