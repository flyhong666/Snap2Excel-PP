"""Provision the build-only inference dependencies that are gitignored.

Downloads and lays out the exact Windows x64 runtimes expected by build.bat,
build_gui.bat, CMakeLists.txt, and scripts/package_release.py:

  third_party/onnxruntime/{include,lib,bin}  ONNX Runtime DirectML 1.24.4 + DirectML 1.15.4
  third_party/openvino/bin                   OpenVINO 2026.3.1 CPU/GPU runtime + TBB + cache.json

Usage:
    python scripts/fetch_build_deps.py
"""
import argparse
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "out" / "deps"

ORT_VER = "1.24.4"
DML_VER = "1.15.4"
OV_VER = "2026.3.1"
OPENCL_SDK_VER = "v2026.05.29"
OPENCL_SDK_URL = (
    f"https://github.com/KhronosGroup/OpenCL-SDK/releases/download/"
    f"{OPENCL_SDK_VER}/OpenCL-SDK-{OPENCL_SDK_VER}-Win-x64.zip"
)

ORT_DML_NUPKG_URL = (
    f"https://api.nuget.org/v3-flatcontainer/"
    f"microsoft.ml.onnxruntime.directml/{ORT_VER}/"
    f"microsoft.ml.onnxruntime.directml.{ORT_VER}.nupkg"
)
DML_NUPKG_URL = (
    f"https://api.nuget.org/v3-flatcontainer/"
    f"microsoft.ai.directml/{DML_VER}/"
    f"microsoft.ai.directml.{DML_VER}.nupkg"
)
OV_PYPI_JSON_URL = f"https://pypi.org/pypi/openvino/{OV_VER}/json"

OV_REQUIRED_FILES = [
    "openvino_c.dll",
    "openvino.dll",
    "openvino_intel_cpu_plugin.dll",
    "openvino_intel_gpu_plugin.dll",
    "openvino_onnx_frontend.dll",
    "cache.json",
    "tbb12.dll",
    "tbbbind_2_5.dll",
    "tbbmalloc.dll",
]


def curl(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} ({dest.stat().st_size} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[get ] {url}")
    cmd = [
        "curl", "-L", "--fail", "--retry", "8", "--retry-delay", "5",
        "--retry-all-errors", "--max-time", "1800", "-o", str(tmp), url,
    ]
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit(f"download failed: {url}")
    tmp.replace(dest)
    print(f"[ok  ] {dest.name} ({dest.stat().st_size} bytes)")


def extract_member_suffix(zip_path: Path, suffix: str, dest: Path) -> bool:
    norm = suffix.replace("\\", "/").lower()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/").lower()
            if name == norm or name.endswith("/" + norm):
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(info))
                return True
    return False


def provision_ort_dml(keep_archive: bool) -> None:
    ort_dir = ROOT / "third_party" / "onnxruntime"
    needed = [
        ort_dir / "include" / "onnxruntime_cxx_api.h",
        ort_dir / "lib" / "onnxruntime.lib",
        ort_dir / "bin" / "onnxruntime.dll",
        ort_dir / "bin" / "onnxruntime_providers_shared.dll",
        ort_dir / "bin" / "DirectML.dll",
    ]
    if all(p.is_file() for p in needed):
        print("[skip] third_party/onnxruntime already provisioned")
        return

    ort_pkg = DL / f"microsoft.ml.onnxruntime.directml.{ORT_VER}.nupkg"
    curl(ORT_DML_NUPKG_URL, ort_pkg)
    with zipfile.ZipFile(ort_pkg) as z:
        inc_count = 0
        for info in z.infolist():
            fn = info.filename.replace("\\", "/")
            if fn.startswith("build/native/include/") and not info.is_dir():
                rel = fn[len("build/native/include/"):]
                out = ort_dir / "include" / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(info))
                inc_count += 1
        if inc_count == 0:
            raise SystemExit("no headers found in ONNX Runtime DirectML nupkg")
    for src_suffix, dst in [
        ("runtimes/win-x64/native/onnxruntime.lib", ort_dir / "lib" / "onnxruntime.lib"),
        ("runtimes/win-x64/native/onnxruntime.dll", ort_dir / "bin" / "onnxruntime.dll"),
        (
            "runtimes/win-x64/native/onnxruntime_providers_shared.dll",
            ort_dir / "bin" / "onnxruntime_providers_shared.dll",
        ),
    ]:
        if not extract_member_suffix(ort_pkg, src_suffix, dst):
            raise SystemExit(f"missing {src_suffix} in {ort_pkg.name}")

    dml_pkg = DL / f"microsoft.ai.directml.{DML_VER}.nupkg"
    curl(DML_NUPKG_URL, dml_pkg)
    if not extract_member_suffix(dml_pkg, "bin/x64-win/DirectML.dll", ort_dir / "bin" / "DirectML.dll"):
        raise SystemExit(f"missing bin/x64-win/DirectML.dll in {dml_pkg.name}")

    if not keep_archive:
        ort_pkg.unlink(missing_ok=True)
        dml_pkg.unlink(missing_ok=True)
    print(f"[ok  ] third_party/onnxruntime provisioned (ORT {ORT_VER} + DirectML {DML_VER})")


def resolve_ov_wheel_url() -> tuple[str, str]:
    with urllib.request.urlopen(OV_PYPI_JSON_URL, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    for entry in data.get("urls", []):
        fn = entry.get("filename", "")
        if "cp312-win_amd64.whl" in fn:
            return fn, entry["url"]
    for entry in data.get("urls", []):
        fn = entry.get("filename", "")
        if fn.endswith("win_amd64.whl"):
            return fn, entry["url"]
    raise SystemExit(f"no win_amd64 wheel found for openvino=={OV_VER}")


def provision_openvino(keep_archive: bool) -> None:
    ov_bin = ROOT / "third_party" / "openvino" / "bin"
    if all((ov_bin / name).is_file() for name in OV_REQUIRED_FILES):
        print("[skip] third_party/openvino already provisioned")
        return

    whl_name, whl_url = resolve_ov_wheel_url()
    whl_path = DL / whl_name
    curl(whl_url, whl_path)
    for name in OV_REQUIRED_FILES:
        if not extract_member_suffix(whl_path, name, ov_bin / name):
            raise SystemExit(f"missing {name} in {whl_name}")

    if not keep_archive:
        whl_path.unlink(missing_ok=True)
    print(f"[ok  ] third_party/openvino provisioned (OpenVINO {OV_VER})")


def provision_opencl_icd(keep_archive: bool) -> None:
    dst = ROOT / "third_party" / "openvino" / "bin" / "OpenCL.dll"
    if dst.is_file() and dst.stat().st_size > 0:
        print("[skip] third_party/openvino/bin/OpenCL.dll already provisioned")
        return

    sdk_zip = DL / f"OpenCL-SDK-{OPENCL_SDK_VER}-Win-x64.zip"
    curl(OPENCL_SDK_URL, sdk_zip)
    if not extract_member_suffix(sdk_zip, "bin/OpenCL.dll", dst):
        raise SystemExit(f"missing bin/OpenCL.dll in {sdk_zip.name}")
    if not keep_archive:
        sdk_zip.unlink(missing_ok=True)
    print(f"[ok  ] OpenCL 3.0 ICD loader provisioned ({OPENCL_SDK_VER})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    DL.mkdir(parents=True, exist_ok=True)
    provision_ort_dml(args.keep_archive)
    provision_openvino(args.keep_archive)
    provision_opencl_icd(args.keep_archive)
    return 0


if __name__ == "__main__":
    sys.exit(main())
