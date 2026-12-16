"""Download + verify + extract the PaddleX inference models into ./models.

The model tarballs are uncompressed tar archives; size and sha256 come from resources/models.json.

Usage:
    python tools/fetch_models.py [--dest models] [--default-models | --only SLANet_plus ...]
"""
import argparse
import hashlib
import json
import os
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(spec, dest_root):
    name = spec["id"]
    out_dir = os.path.join(dest_root, spec["dir"])

    # ONNX models are distributed as loose files (model.onnx + inference.yml), each with its
    # own URL/size/sha256, instead of a single {name}_infer.tar archive.
    if spec.get("files"):
        os.makedirs(out_dir, exist_ok=True)
        for f in spec["files"]:
            path = os.path.join(out_dir, f["name"])
            if not os.path.exists(path) or (f["size"] and os.path.getsize(path) != f["size"]):
                print(f"downloading {name}/{f['name']} ({f['size'] or '?'} bytes)")
                urllib.request.urlretrieve(f["url"], path)
            if f["size"] and os.path.getsize(path) != f["size"]:
                raise SystemExit(f"{name}/{f['name']}: size mismatch")
            if f["sha256"] and sha256(path) != f["sha256"]:
                raise SystemExit(f"{name}/{f['name']}: sha256 mismatch")
        print(f"{name}: ready in {out_dir}")
        return

    url = spec["url_template"].format(name=name)
    tar_path = os.path.join(dest_root, name + "_infer.tar")

    if not os.path.exists(tar_path) or os.path.getsize(tar_path) != spec["size"]:
        print(f"downloading {name} ({spec['size']} bytes)")
        urllib.request.urlretrieve(url, tar_path)
    if os.path.getsize(tar_path) != spec["size"]:
        raise SystemExit(f"{name}: size mismatch")
    if spec["sha256"] and sha256(tar_path) != spec["sha256"]:
        raise SystemExit(f"{name}: sha256 mismatch")

    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        for m in members:
            # Flatten the leading <name>_infer/ directory.
            base = os.path.basename(m.name)
            with tf.extractfile(m) as src, open(os.path.join(out_dir, base), "wb") as dst:
                dst.write(src.read())
    print(f"{name}: ready in {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.join(HERE, "models"))
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--only", nargs="*")
    sel.add_argument(
        "--default-models",
        "--default",
        action="store_true",
        dest="default_models",
        help="only download the recommended default models",
    )
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(HERE, "resources", "models.json"), encoding="utf-8"))
    os.makedirs(args.dest, exist_ok=True)
    for spec in cfg["models"]:
        if args.default_models and not spec.get("default"):
            continue
        if args.only and spec["id"] not in args.only:
            continue
        if not spec.get("files") and not spec.get("size"):
            print(f"skipping {spec['id']} (no size/hash recorded)")
            continue
        fetch({**spec, "url_template": cfg["url_template"]}, args.dest)


if __name__ == "__main__":
    main()
