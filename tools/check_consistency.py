"""Verify repository metadata, manifest cross-references, golden corpus integrity, and root hygiene."""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEX64 = re.compile(r"^[0-9a-f]{64}$")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".pdf"}
FORBIDDEN_ROOT_EXTS = {".obj", ".res", ".exp", ".ilk", ".pdb", ".exe", ".dll"}


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    failures = 0

    # 1. Version single-source-of-truth check
    ver_h = ROOT / "resources" / "app_version.h"
    ver_txt = ver_h.read_text(encoding="utf-8")
    m = re.search(r'#define\s+APP_VERSION_STRING\s+"([0-9]+\.[0-9]+\.[0-9]+)"', ver_txt)
    app_ver = ""
    if not m:
        print("[X] resources/app_version.h: missing APP_VERSION_STRING")
        failures += 1
    else:
        app_ver = m.group(1)
        rel_notes = ROOT / "RELEASE_NOTES.md"
        if rel_notes.is_file():
            rn_txt = rel_notes.read_text(encoding="utf-8")
            if app_ver not in rn_txt:
                print(f"[X] RELEASE_NOTES.md does not mention current version {app_ver}")
                failures += 1
        print(f"[ok] app_version.h: v{app_ver}")

    # 2. models.json schema & SHA-256 verification
    models_json = ROOT / "resources" / "models.json"
    data = json.loads(models_json.read_text(encoding="utf-8"))
    models = data.get("models", [])
    if not models:
        print("[X] resources/models.json: empty models list")
        failures += 1

    seen_ids: set[str] = set()
    seen_dirs: set[str] = set()
    file_count = 0
    for entry in models:
        mid = entry.get("id", "")
        mdir = entry.get("dir", "")
        if not mid or not mdir:
            print(f"[X] models.json: model missing id or dir: {entry}")
            failures += 1
            continue
        if mid in seen_ids:
            print(f"[X] models.json: duplicate model id '{mid}'")
            failures += 1
        seen_ids.add(mid)
        seen_dirs.add(mdir)
        files = entry.get("files", [])
        if not files:
            print(f"[X] models.json: model '{mid}' has no files")
            failures += 1
        for fitem in files:
            file_count += 1
            name = fitem.get("name", "")
            sha = fitem.get("sha256", "")
            sz = fitem.get("size", 0)
            if not name or not isinstance(sz, int) or sz <= 0 or not HEX64.match(sha):
                print(f"[X] models.json: invalid file entry in '{mid}': {fitem}")
                failures += 1

    if failures == 0:
        print(f"[ok] models.json: {len(seen_ids)} models, {file_count} verified file entries")

    # 3. Cross-check config.json and pipeline.json against models.json
    cfg_json = ROOT / "resources" / "config.json"
    cfg = json.loads(cfg_json.read_text(encoding="utf-8"))
    cfg_refs: list[tuple[str, str]] = []
    for section in ("structure", "det", "rec"):
        for item in cfg.get(section, []):
            if "dir" in item:
                cfg_refs.append((f"config.json:{section}", item["dir"]))
    for k, v in cfg.get("aux", {}).items():
        if isinstance(v, str) and v:
            cfg_refs.append((f"config.json:aux.{k}", v))

    pipe_json = ROOT / "resources" / "pipeline.json"
    pipe = json.loads(pipe_json.read_text(encoding="utf-8"))
    for k in ("structure", "det", "rec", "table_cls", "wired_cell_det", "wireless_cell_det"):
        if k in pipe:
            cfg_refs.append((f"pipeline.json:{k}", pipe[k]))

    bad_refs = 0
    for src_key, mdir in cfg_refs:
        if mdir not in seen_dirs:
            print(f"[X] {src_key} references unknown model dir '{mdir}' (absent from models.json)")
            failures += 1
            bad_refs += 1
    if bad_refs == 0:
        print(f"[ok] config.json & pipeline.json: {len(cfg_refs)} model cross-references valid")

    # 4. Golden manifest & public golden corpus integrity
    gm_path = ROOT / "verify" / "golden_manifest.json"
    if not gm_path.is_file():
        print("[X] verify/golden_manifest.json missing")
        failures += 1
    else:
        gm = json.loads(gm_path.read_text(encoding="utf-8"))
        profiles = gm.get("profiles", {})
        if "core" not in profiles or "dl" not in profiles:
            print("[X] verify/golden_manifest.json: missing 'core' or 'dl' profile")
            failures += 1
        excluded = set(gm.get("excluded_samples", {}).keys())
        public_checked = 0
        for corp in gm.get("corpora", []):
            cdir = ROOT / corp["dir"]
            if not cdir.is_dir():
                if corp.get("required"):
                    print(f"[X] required golden corpus directory missing: {corp['dir']}")
                    failures += 1
                continue
            inputs = sorted(p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            if corp.get("required") and not inputs:
                print(f"[X] required golden corpus is empty: {corp['dir']}")
                failures += 1
            for inp in inputs:
                if inp.stem in excluded:
                    continue
                ref = inp.with_suffix(".xlsx")
                if not ref.is_file():
                    print(f"[X] missing golden reference .xlsx for {inp.relative_to(ROOT).as_posix()}")
                    failures += 1
                elif corp["name"] == "public":
                    public_checked += 1
        if failures == 0:
            prov = gm.get("provenance", {})
            print(f"[ok] golden_manifest.json: schema valid, {public_checked} committed public golden pair(s), {len(prov)} provenance record(s)")

    # 4b. Real-world long-table & triage manifest check
    rw_path = ROOT / "verify" / "realworld_manifest.json"
    if not rw_path.is_file():
        print("[X] verify/realworld_manifest.json missing")
        failures += 1
    else:
        rw = json.loads(rw_path.read_text(encoding="utf-8"))
        cases = rw.get("cases", [])
        if not cases:
            print("[X] verify/realworld_manifest.json: empty cases list")
            failures += 1
        req_checked = 0
        for case in cases:
            if case.get("required"):
                inp = ROOT / case["input"]
                gt = ROOT / case["ground_truth"]
                if not inp.is_file() or not gt.is_file():
                    print(f"[X] realworld_manifest.json required case '{case.get('id')}' missing input or ground_truth")
                    failures += 1
                else:
                    req_checked += 1
        if failures == 0:
            print(f"[ok] realworld_manifest.json: {len(cases)} case(s) configured ({req_checked} required public long-table pair(s))")

    # 5. Repository root hygiene check
    stray_root = []
    for p in ROOT.iterdir():
        if p.is_file() and (p.suffix.lower() in FORBIDDEN_ROOT_EXTS or p.name == "kernel.errors.txt"):
            stray_root.append(p.name)
    if stray_root:
        print(f"[X] stray build/scratch artifacts in repo root: {', '.join(sorted(stray_root))}")
        failures += 1
    else:
        print("[ok] repo root hygiene: clean")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
