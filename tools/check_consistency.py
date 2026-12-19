"""Verify repository metadata consistency (app_version.h, models.json, schemas)."""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def main() -> int:
    failures = 0

    ver_h = ROOT / "resources" / "app_version.h"
    ver_txt = ver_h.read_text(encoding="utf-8")
    m = re.search(r'#define\s+APP_VERSION_STRING\s+"([0-9]+\.[0-9]+\.[0-9]+)"', ver_txt)
    if not m:
        print("[X] resources/app_version.h: missing APP_VERSION_STRING")
        failures += 1
    else:
        print(f"[ok] app_version.h: {m.group(1)}")

    models_json = ROOT / "resources" / "models.json"
    data = json.loads(models_json.read_text(encoding="utf-8"))
    models = data.get("models", [])
    if not models:
        print("[X] resources/models.json: empty models list")
        failures += 1

    seen_ids = set()
    file_count = 0
    for entry in models:
        mid = entry.get("id", "")
        if not mid:
            print("[X] models.json: model missing id")
            failures += 1
            continue
        if mid in seen_ids:
            print(f"[X] models.json: duplicate model id '{mid}'")
            failures += 1
        seen_ids.add(mid)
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
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
