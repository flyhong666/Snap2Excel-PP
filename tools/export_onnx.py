"""Export Paddle 3.0 PIR models (inference.json + inference.pdiparams) to lossless FP32 ONNX.

Usage:
    python tools/export_onnx.py --models-dir models [--manifest out/onnx_manifest.json]

Notes:
  - Requires paddle2onnx >= 2.1.0 with paddlepaddle == 3.1.0 (paddlepaddle 3.3.x has an ABI
    mismatch with paddle2onnx_cpp2py_export.pyd).
  - Automatically patches SLANet_plus's Loop.0 scalar-condition shape mismatch (0D declared
    vs 1D [1] inferred by paddle2onnx) by inserting Reshape(..., []) nodes.
  - Outputs model.onnx alongside inference.yml in each model directory and writes a SHA256
    manifest JSON ready for free ModelScope / hf-mirror.com hosting.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patch_slanet_loop_cond(onnx_path: Path) -> bool:
    """Fix paddle2onnx 2.1.0 Loop.0 0D-vs-1D boolean condition shape mismatch in SLANet/SLANeXt."""
    model = onnx.load(str(onnx_path))
    patched = False
    for idx in range(len(model.graph.node) - 1, -1, -1):
        node = model.graph.node[idx]
        if node.op_type != "Loop" or len(node.input) < 2:
            continue
        cond_name = node.input[1]
        empty_shape_name = f"{node.name}_empty_shape"
        if not any(init.name == empty_shape_name for init in model.graph.initializer):
            model.graph.initializer.append(
                helper.make_tensor(empty_shape_name, TensorProto.INT64, [0], [])
            )
        outer_scalar = f"{cond_name}_scalar0d"
        if not any(n.output and n.output[0] == outer_scalar for n in model.graph.node):
            reshape_outer = helper.make_node(
                "Reshape", [cond_name, empty_shape_name], [outer_scalar],
                name=f"{node.name}_cond_squeeze_outer"
            )
            model.graph.node.insert(idx, reshape_outer)
            node.input[1] = outer_scalar
            patched = True
        for attr in node.attribute:
            if attr.name == "body" and attr.g and attr.g.output:
                body = attr.g
                body_cond = body.output[0].name
                body_scalar = f"{body_cond}_scalar0d"
                if not any(n.output and n.output[0] == body_scalar for n in body.node):
                    body.initializer.append(
                        helper.make_tensor(empty_shape_name, TensorProto.INT64, [0], [])
                    )
                    body.node.append(
                        helper.make_node(
                            "Reshape", [body_cond, empty_shape_name], [body_scalar],
                            name=f"{node.name}_cond_squeeze_body"
                        )
                    )
                    body.output[0].name = body_scalar
                    patched = True
    if patched:
        onnx.save(model, str(onnx_path))
    return patched


def export_model(model_dir: Path, force: bool = False) -> Path:
    import paddle2onnx

    out_path = model_dir / "model.onnx"
    if out_path.is_file() and not force:
        return out_path
    prog = model_dir / "inference.json"
    params = model_dir / "inference.pdiparams"
    if not prog.is_file() or not params.is_file():
        raise FileNotFoundError(f"Missing inference.json/pdiparams in {model_dir}")
    onnx_bytes = paddle2onnx.export(
        str(prog), str(params), opset_version=17, enable_optimize=False
    )
    out_path.write_bytes(onnx_bytes)
    if "SLANet" in model_dir.name or "SLANeXt" in model_dir.name:
        patch_slanet_loop_cond(out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--manifest", type=Path, default=Path("out/models_onnx_manifest.json"))
    ap.add_argument("--force", action="store_true", help="Re-export even if model.onnx exists")
    args = ap.parse_args()

    entries = []
    for sub in sorted(args.models_dir.iterdir()):
        if not sub.is_dir():
            continue
        onnx_file = sub / "model.onnx"
        if not onnx_file.is_file() or args.force:
            if not (sub / "inference.json").is_file():
                continue
            print(f"[export] {sub.name} -> model.onnx ...")
            onnx_file = export_model(sub, force=args.force)
        yml_file = sub / "inference.yml"
        item = {
            "id": sub.name,
            "onnx": {
                "file": f"{sub.name}/model.onnx",
                "size": onnx_file.stat().st_size,
                "sha256": sha256_file(onnx_file),
            },
        }
        if yml_file.is_file():
            item["yml"] = {
                "file": f"{sub.name}/inference.yml",
                "size": yml_file.stat().st_size,
                "sha256": sha256_file(yml_file),
            }
        entries.append(item)
        print(f"[ok] {sub.name:38s} {onnx_file.stat().st_size/1e6:6.2f} MB  sha256={item['onnx']['sha256'][:12]}...")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps({"models": entries}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Manifest written to {args.manifest} ({len(entries)} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
