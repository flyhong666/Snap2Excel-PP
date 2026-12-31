"""Declarative Golden Regression & Full-DL Verification for Snap2Excel-PP.

Driven by verify/golden_manifest.json:
  - Profile 'core' (default): pins --algorithm self --no-dl --no-slanext --no-layout --no-doc-ori
    so the 6-model core baseline is 100% deterministic regardless of extra models in models/.
    Verifies cell values, merged-cell spans (rowspan/colspan), and sheet counts.
  - Profile 'dl': exercises the shipping default (--algorithm auto + all installed auxiliary DL
    models) and enforces TEDS / S-TEDS structural & text accuracy thresholds.

Reference .xlsx files under verify/golden/ are immutable and are NEVER written by this tool.
Actual outputs are written under out/verify/golden_<profile>/.

Usage:
    python tools/verify_golden.py [--profile core|dl] [--only-pdf] [--only STEM ...]
                                  [--cli build/Snap2Excel-PP-cli.exe] [--models models]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import compare_xlsx  # noqa: E402
import verify_accuracy  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".pdf"}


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


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Declarative Golden Verification for Snap2Excel-PP.")
    ap.add_argument("--cli", default=str(resolve_default_cli()))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--manifest", default=str(ROOT / "verify" / "golden_manifest.json"))
    ap.add_argument("--profile", choices=("core", "dl"), default="core")
    ap.add_argument("--only-pdf", action="store_true", help="Only run fast electronic PDF golden samples")
    ap.add_argument("--only", nargs="*", default=None, help="Filter by sample stem substring(s)")
    ap.add_argument("--incremental", action="store_true", help="Reuse existing outputs newer than CLI binary & input")
    ap.add_argument("--skip-infer", action="store_true", help="Compare existing outputs without invoking CLI")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    cli_path = pathlib.Path(args.cli)
    if not args.skip_infer and not cli_path.is_file():
        print(f"[X] CLI binary not found: {cli_path} (run build.bat or build_cmake.bat first)", flush=True)
        return 1

    manifest_path = pathlib.Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prof_cfg = manifest["profiles"][args.profile]
    overrides: dict[str, dict[str, Any]] = manifest.get("sample_overrides", {})
    excluded: dict[str, str] = manifest.get("excluded_samples", {})

    candidates: list[tuple[str, pathlib.Path]] = []
    for corp in manifest.get("corpora", []):
        cdir = ROOT / corp["dir"]
        if cdir.is_dir():
            for p in sorted(cdir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    candidates.append((corp["name"], p))

    samples: list[tuple[str, pathlib.Path]] = []
    for corp_name, p in candidates:
        if p.stem in excluded:
            if not args.only_pdf and not args.only:
                rel = p.relative_to(ROOT).as_posix()
                print(f"[skip] {rel} — {excluded[p.stem]}", flush=True)
            continue
        ov = overrides.get(p.stem, {})
        is_pdf = p.suffix.lower() == ".pdf" or ov.get("kind") == "pdf_text"
        if args.only_pdf and not is_pdf:
            continue
        if args.only and not any(tok.lower() in p.stem.lower() for tok in args.only):
            continue
        samples.append((corp_name, p))

    if not samples:
        if args.only_pdf:
            print("[skip] no electronic PDF golden samples present in current checkout", flush=True)
            return 0
        print("[X] no matching golden samples found", flush=True)
        return 1

    missing_refs = [p for _, p in samples if not p.with_suffix(".xlsx").is_file()]
    for p in missing_refs:
        print(f"[X] missing golden reference: {p.with_suffix('.xlsx').relative_to(ROOT).as_posix()}", flush=True)
    if missing_refs:
        return 1

    actual_dir = ROOT / "out" / "verify" / f"golden_{args.profile}"
    actual_dir.mkdir(parents=True, exist_ok=True)
    base_args: list[str] = list(prof_cfg.get("base_args", []))

    # Group PDF text-layer samples separately from OCR image samples so fast PDF runs
    # don't wait behind heavy model initialization, and identical extra_args share a process.
    t_start = time.perf_counter()
    if not args.skip_infer:
        cli_mtime = cli_path.stat().st_mtime if cli_path.is_file() else 0.0
        to_infer: list[pathlib.Path] = []
        for _, p in samples:
            stale = actual_dir / f"{p.stem}.xlsx"
            if args.incremental and stale.is_file():
                out_mtime = stale.stat().st_mtime
                if out_mtime >= cli_mtime and out_mtime >= p.stat().st_mtime:
                    continue
            if stale.exists():
                stale.unlink()
            to_infer.append(p)

        batches: dict[tuple[bool, tuple[str, ...]], list[pathlib.Path]] = {}
        for p in to_infer:
            ov = overrides.get(p.stem, {})
            is_pdf = p.suffix.lower() == ".pdf" or ov.get("kind") == "pdf_text"
            prof_extra = ov.get("profile_extra_args", {}).get(args.profile, [])
            extra = tuple([*ov.get("extra_args", []), *prof_extra])
            batches.setdefault((is_pdf, extra), []).append(p)

        # Run PDF batches first (instant), then image OCR batches
        for (is_pdf, extra), batch in sorted(batches.items(), key=lambda x: (0 if x[0][0] else 1, x[0][1])):
            b_t0 = time.perf_counter()
            tag = "pdf" if is_pdf else "ocr"
            extra_str = (" " + " ".join(extra)) if extra else ""
            print(
                f"[run:{args.profile}:{tag}] {len(batch)} sample(s){extra_str} ...",
                flush=True,
            )
            cmd = [
                str(cli_path),
                *map(str, batch),
                "--models",
                str(args.models),
                *base_args,
                "--out-dir",
                str(actual_dir),
                *extra,
            ]
            proc = subprocess.run(cmd)
            elapsed = time.perf_counter() - b_t0
            if proc.returncode != 0:
                print(f"[X] CLI failed with exit code {proc.returncode} ({elapsed:.1f}s)", flush=True)
                return 1
            print(f"[done:{args.profile}:{tag}] {elapsed:.2f}s", flush=True)

    total_elapsed = time.perf_counter() - t_start
    mode = prof_cfg.get("mode", "exact_cells_and_merges")
    failures = 0
    report_items: list[dict[str, Any]] = []

    if mode == "exact_cells_and_merges":
        for corp_name, p in samples:
            ref = p.with_suffix(".xlsx")
            act = actual_dir / f"{p.stem}.xlsx"
            if not act.is_file():
                print(f"[FAIL] {p.name}: missing output {act}", flush=True)
                failures += 1
                report_items.append({"sample": p.name, "corpus": corp_name, "ok": False, "missing_output": True})
                continue

            known = overrides.get(p.stem, {}).get("known_diffs", [])
            known_merges = overrides.get(p.stem, {}).get("known_merge_diffs", {})
            cmp_res = compare_xlsx.compare_workbooks(ref, act, known_diffs=known, known_merge_diffs=known_merges)
            s0 = cmp_res["shapes"][0] if cmp_res["shapes"] else {
                "expected_shape": [0, 0], "actual_shape": [0, 0], "expected_merges": 0, "actual_merges": 0
            }
            er, ec = s0["expected_shape"]
            ar, ac = s0["actual_shape"]
            shape_txt = f"{er}x{ec}" if (er, ec) == (ar, ac) else f"{er}x{ec}->{ar}x{ac}"
            n_unexp = len(cmp_res["unexpected_cell_diffs"])
            n_tol = len(cmp_res["tolerated_known_diffs"]) + int(cmp_res.get("tolerated_merge_diffs", 0))
            n_merr = sum(len(m["missing"]) + len(m["extra"]) for m in cmp_res["merge_mismatches"])
            status = "PASS" if cmp_res["ok"] else "FAIL"
            tol_txt = f", {n_tol} known-diff tolerated" if n_tol else ""
            print(
                f"  [{status}] {p.name:46s} | {shape_txt:9s} | merges {s0['actual_merges']:2d}/{s0['expected_merges']:2d} "
                f"| diffs={n_unexp}, merge_diffs={n_merr}{tol_txt}",
                flush=True,
            )
            if not cmp_res["ok"]:
                failures += 1
                for d in cmp_res["unexpected_cell_diffs"][:12]:
                    print(f"         cell [{d['row']},{d['col']}] expected={d['expected']!r} actual={d['actual']!r}", flush=True)
                for mm in cmp_res["merge_mismatches"]:
                    for mr in mm["missing"][:6]:
                        print(f"         missing merge R{mr[0]}C{mr[1]}:R{mr[2]}C{mr[3]}", flush=True)
                    for mr in mm["extra"][:6]:
                        print(f"         extra merge   R{mr[0]}C{mr[1]}:R{mr[2]}C{mr[3]}", flush=True)

            report_items.append({
                "sample": p.name,
                "corpus": corp_name,
                "ok": cmp_res["ok"],
                "shape": s0,
                "unexpected_cell_diffs": n_unexp,
                "tolerated_known_diffs": n_tol,
                "merge_diffs": n_merr,
            })
    else:
        min_mean_teds = float(prof_cfg.get("min_mean_teds", 95.0))
        min_item_teds = float(prof_cfg.get("min_item_teds", 85.0))
        teds_scores: list[float] = []
        for corp_name, p in samples:
            ref = p.with_suffix(".xlsx")
            act = actual_dir / f"{p.stem}.xlsx"
            if not act.is_file():
                print(f"  [FAIL] {p.name}: missing output {act}", flush=True)
                failures += 1
                report_items.append({"sample": p.name, "corpus": corp_name, "ok": False, "missing_output": True})
                continue
            t_res = verify_accuracy.compare_teds(ref, act)
            l_res = verify_accuracy.compare_loose(ref, act)
            g_res = verify_accuracy.compare_grid(ref, act)
            teds = round(t_res["teds"], 2)
            steds = round(t_res["s_teds"], 2)
            loose = round(l_res["score"], 2)
            grid = round(g_res["score"], 2)
            teds_scores.append(teds)
            item_ok = teds >= min_item_teds
            if not item_ok:
                failures += 1
            status = "PASS" if item_ok else "FAIL"
            print(
                f"  [{status}] {p.name:46s} | TEDS={teds:5.1f}% S-TEDS={steds:5.1f}% "
                f"Loose={loose:5.1f}% Grid={grid:5.1f}%",
                flush=True,
            )
            report_items.append({
                "sample": p.name,
                "corpus": corp_name,
                "ok": item_ok,
                "teds": teds,
                "s_teds": steds,
                "loose": loose,
                "grid": grid,
            })
        mean_teds = statistics.mean(teds_scores) if teds_scores else 0.0
        print(f"  Mean TEDS={mean_teds:.2f}% (gate >= {min_mean_teds:.1f}%, item gate >= {min_item_teds:.1f}%)", flush=True)
        if mean_teds < min_mean_teds:
            failures += 1

    report_dir = ROOT / "out" / "verify" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = pathlib.Path(args.json_out) if args.json_out else (report_dir / f"golden_{args.profile}.json")
    summary = {
        "profile": args.profile,
        "mode": mode,
        "total_samples": len(samples),
        "passed": len(samples) - failures,
        "failed": failures,
        "elapsed_sec": round(total_elapsed, 2),
        "items": report_items,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    passed = len(samples) - failures
    print(
        f"[summary:{args.profile}] {passed}/{len(samples)} sample(s) passed, {failures} failed "
        f"({total_elapsed:.1f}s) -> {report_path.relative_to(ROOT).as_posix()}",
        flush=True,
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
