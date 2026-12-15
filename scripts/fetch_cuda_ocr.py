"""Fetch the CUDA 12 OCR runtime used by the optional CUDA OCR / full release packs.

Downloads ONNX Runtime 1.24.4 Windows x64 GPU (for onnxruntime_providers_cuda.dll),
CUDA 12.8 runtime components (cudart, cuBLAS, cuFFT, cuRAND), and cuDNN 9.11 DLLs,
then prepares:

  out/cuda_ort/ort-gpu-lib/   onnxruntime_providers_cuda.dll
  out/cuda_ort/runtime/       CUDA 12 + cuDNN 9 runtime DLLs

Usage:
    python scripts/fetch_cuda_ocr.py
    python scripts/fetch_cuda_ocr.py --keep-archives
"""
import argparse
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "out" / "cuda_ort"
DL = WORK / "dl"
RUNTIME = WORK / "runtime"
GPU_LIB = WORK / "ort-gpu-lib"

ORT_VER = "1.24.4"
# cuDNN 9.8.0 has a regression with asymmetric padding (Conv.2 2x2 SAME_UPPER in
# HGNetV2 models -> CUDNN_FE failure 8: HEURISTIC_QUERY_FAILED); fixed in 9.10/9.11+.
CUDNN_PYPI_VER = "9.11.1.4"

ORT_GPU_URL = (
    f"https://github.com/microsoft/onnxruntime/releases/download/"
    f"v{ORT_VER}/onnxruntime-win-x64-gpu-{ORT_VER}.zip"
)
CUDA_REDIST_URLS = [
    "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.0.json",
    "https://developer.download.nvidia.cn/compute/cuda/redist/redistrib_12.8.0.json",
]
CUDNN_PYPI_JSON_URL = f"https://pypi.org/pypi/nvidia-cudnn-cu12/{CUDNN_PYPI_VER}/json"

CUDA_COMPONENTS = ["cuda_cudart", "libcublas", "libcufft", "libcurand"]
CUDA_DLLS = {
    "cuda_cudart": ["cudart64_12.dll"],
    "libcublas": ["cublas64_12.dll", "cublasLt64_12.dll"],
    "libcufft": ["cufft64_11.dll"],
    "libcurand": ["curand64_10.dll"],
}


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


def fetch_json(url: str) -> dict:
    dest = DL / Path(url).name
    curl(url, dest)
    return json.loads(dest.read_text(encoding="utf-8"))


def extract_member(zip_path: Path, name: str, dest: Path) -> bool:
    target = name.lower()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            fn = info.filename.replace("\\", "/")
            if fn.lower() == target or fn.lower().endswith("/" + target):
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(info))
                return True
    return False


def resolve_cudnn_wheel_url() -> tuple[str, str]:
    with urllib.request.urlopen(CUDNN_PYPI_JSON_URL, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    for entry in data.get("urls", []):
        fn = entry.get("filename", "")
        if fn.endswith("win_amd64.whl"):
            return fn, entry["url"]
    raise SystemExit(f"no win_amd64 wheel found for nvidia-cudnn-cu12=={CUDNN_PYPI_VER}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-archives", action="store_true")
    args = ap.parse_args()

    DL.mkdir(parents=True, exist_ok=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    GPU_LIB.mkdir(parents=True, exist_ok=True)

    # 1. ONNX Runtime CUDA 12 execution provider DLL.
    ort_gpu_zip = DL / f"onnxruntime-win-x64-gpu-{ORT_VER}.zip"
    curl(ORT_GPU_URL, ort_gpu_zip)
    if not extract_member(ort_gpu_zip, "onnxruntime_providers_cuda.dll",
                          GPU_LIB / "onnxruntime_providers_cuda.dll"):
        raise SystemExit(f"missing onnxruntime_providers_cuda.dll in {ort_gpu_zip.name}")

    # 2. CUDA 12.8 runtime components.
    cuda_redist = None
    for url in CUDA_REDIST_URLS:
        try:
            cuda_redist = fetch_json(url)
            break
        except SystemExit as e:
            print(f"[warn] {e}", file=sys.stderr)
    if cuda_redist is None:
        raise SystemExit("could not fetch the CUDA 12.8 redistributable manifest")
    for comp in CUDA_COMPONENTS:
        rel = cuda_redist[comp]["windows-x86_64"]["relative_path"]
        url = "https://developer.download.nvidia.com/compute/cuda/redist/" + rel
        archive = DL / Path(rel).name
        curl(url, archive)
        for name in CUDA_DLLS[comp]:
            if not extract_member(archive, name, RUNTIME / name):
                raise SystemExit(f"missing {name} in {archive.name}")

    # 3. cuDNN 9.11 runtime DLLs (extract every cudnn*.dll from the wheel).
    cudnn_name, cudnn_url = resolve_cudnn_wheel_url()
    cudnn_whl = DL / cudnn_name
    curl(cudnn_url, cudnn_whl)
    extracted_cudnn = 0
    with zipfile.ZipFile(cudnn_whl) as z:
        for info in z.infolist():
            fn = info.filename.replace("\\", "/")
            base = Path(fn).name
            if base.lower().startswith("cudnn") and base.lower().endswith(".dll"):
                (RUNTIME / base).write_bytes(z.read(info))
                extracted_cudnn += 1
    if extracted_cudnn == 0:
        raise SystemExit(f"no cudnn*.dll found in {cudnn_name}")

    if not args.keep_archives:
        for pattern in ("*.zip", "*.whl"):
            for archive in DL.glob(pattern):
                archive.unlink(missing_ok=True)

    total = sum(p.stat().st_size for p in RUNTIME.glob("*.dll"))
    print(f"CUDA 12 + cuDNN 9 DLLs -> {RUNTIME} ({total/1e6:.1f} MB, {extracted_cudnn} cuDNN DLLs)")
    print(f"ORT CUDA EP DLL        -> {GPU_LIB}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
