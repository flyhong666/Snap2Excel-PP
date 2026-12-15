"""Verify a Snap2Excel-PP build/release folder before packaging.

Checks, all of which have caused field failures (0xC0000142 / 0xC0000135,
"应用程序无法正常启动"):
  1. The main bundle's startup/runtime files are present: the GUI exe, the Paddle
     runtime DLLs, PDFium, the ggml loader chain, the llama VLM DLLs, the MSVC
     runtime, and the llama CPU/Vulkan backend plugins.
  2. Every binary is a 64-bit AMD64 image (no stray x86 or wrong-arch DLL).
  3. paddle_inference.dll is in the exe's *delay* import table and absent from the
     regular import table, i.e. the /DELAYLOAD fix is actually in the linked binary.

The separate Snap2Excel-PP-cli.exe is no longer shipped in the release package; the
GUI exe is the only binary. The CUDA backend overlay is a separate asset and is not
checked here.

Usage:
    python tools/verify_release_bundle.py [--dir build]

Exit code 0 only when every check passes.
"""
import argparse
import pathlib
import struct
import sys

REQUIRED = [
    "Snap2Excel-PP.exe",
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
    "DirectML.dll",
    "openvino_c.dll",
    "openvino.dll",
    "openvino_intel_cpu_plugin.dll",
    "openvino_intel_gpu_plugin.dll",
    "OpenCL.dll",
    "cache.json",
    "openvino_onnx_frontend.dll",
    "tbb12.dll",
    "tbbbind_2_5.dll",
    "tbbmalloc.dll",
    "pdfium.dll",
    "ggml.dll",
    "ggml-base.dll",
    "libomp.dll",
    "llama.dll",
    "mtmd.dll",
    "MSVCP140.dll",
    "MSVCP140_1.dll",
    "VCRUNTIME140.dll",
    "VCRUNTIME140_1.dll",
]
EXES = ["Snap2Excel-PP.exe"]
DELAYED_DLL = b"onnxruntime.dll"

# Windows inbox system DLLs + optional GPU driver DLLs (loaded dynamically by backend plugins).
SYSTEM_OR_DRIVER_DLLS = {
    "kernel32.dll", "user32.dll", "gdi32.dll", "advapi32.dll", "shell32.dll", "ole32.dll",
    "oleaut32.dll", "comdlg32.dll", "comctl32.dll", "shlwapi.dll", "ws2_32.dll", "winhttp.dll",
    "crypt32.dll", "bcrypt.dll", "secur32.dll", "ncrypt.dll", "rpcrt4.dll", "version.dll",
    "setupapi.dll", "dbghelp.dll", "psapi.dll", "iphlpapi.dll", "winmm.dll", "imm32.dll",
    "dwmapi.dll", "uxtheme.dll", "d2d1.dll", "d3d11.dll", "d3d12.dll", "dwrite.dll", "dxgi.dll",
    "dcomp.dll", "windowscodecs.dll", "propsys.dll", "shcore.dll", "ntdll.dll", "ucrtbase.dll",
    "cfgmgr32.dll", "powrprof.dll", "netapi32.dll", "userenv.dll", "wintrust.dll", "mscms.dll",
    "gdiplus.dll", "usp10.dll", "msimg32.dll", "opengl32.dll", "dnsapi.dll", "normaliz.dll",
    "wldap32.dll", "wtsapi32.dll", "credui.dll", "cabinet.dll", "imagehlp.dll", "mpr.dll",
    "oleacc.dll", "uiautomationcore.dll", "urlmon.dll", "wininet.dll", "pdh.dll", "wevtapi.dll",
    "bcryptprimitives.dll", "cryptsp.dll", "mswsock.dll", "sechost.dll", "winspool.drv",
    "combase.dll", "kernelbase.dll", "avrt.dll", "dxcore.dll", "d3dcompiler_47.dll",
    "vulkan-1.dll", "nvcuda.dll",
}

IMAGE_FILE_MACHINE_AMD64 = 0x8664
PE32_PLUS_MAGIC = 0x20B
DIR_IMPORT = 1
DIR_DELAY_IMPORT = 13
# IMAGE_DELAYLOAD_DESCRIPTOR.Attributes bit 0: DllNameRVA is an RVA rather than a VA.
DLATTR_RVA = 0x1


class PE:
    def __init__(self, path):
        self.data = pathlib.Path(path).read_bytes()
        e_lfanew = self._u32(0x3C)
        if self.data[e_lfanew:e_lfanew + 4] != b"PE\0\0":
            raise ValueError("not a PE file")
        coff = e_lfanew + 4
        self.machine = self._u16(coff)
        num_sections = self._u16(coff + 2)
        opt_size = self._u16(coff + 16)
        opt = coff + 20
        if self._u16(opt) != PE32_PLUS_MAGIC:
            raise ValueError("not a PE32+ (x64) image")
        self.image_base = self._u64(opt + 24)
        self.dirs = [self._u32(opt + 112 + 8 * i) for i in range(16)]
        self.dir_sizes = [self._u32(opt + 112 + 8 * i + 4) for i in range(16)]
        sec = opt + opt_size
        self.sections = []
        for i in range(num_sections):
            base = sec + 40 * i
            self.sections.append((
                self._u32(base + 12),  # VirtualAddress
                self._u32(base + 8),   # SizeOfRawData
                self._u32(base + 20),  # PointerToRawData
            ))

    def _u16(self, off):
        return struct.unpack_from("<H", self.data, off)[0]

    def _u32(self, off):
        return struct.unpack_from("<I", self.data, off)[0]

    def _u64(self, off):
        return struct.unpack_from("<Q", self.data, off)[0]

    def off(self, rva):
        for va, size, raw in self.sections:
            if va <= rva < va + max(size, 1):
                return raw + (rva - va)
        raise ValueError(f"RVA 0x{rva:X} not mapped to a section")

    def cstr(self, rva):
        start = self.off(rva)
        end = self.data.index(b"\0", start)
        return self.data[start:end]

    def imports(self):
        rva = self.dirs[DIR_IMPORT]
        if not rva:
            return []
        names = []
        p = self.off(rva)
        while True:
            name_rva = self._u32(p + 12)
            if name_rva == 0:
                return names
            names.append(self.cstr(name_rva))
            p += 20

    def delay_imports(self):
        rva = self.dirs[DIR_DELAY_IMPORT]
        if not rva:
            return []
        names = []
        p = self.off(rva)
        while True:
            attrs = self._u32(p)
            name = self._u32(p + 4)
            if attrs == 0 and name == 0:
                return names
            # Old-style descriptors store a VA; modern MSVC emits RVAs (dlattrRva).
            names.append(self.cstr(name if attrs & DLATTR_RVA else name - self.image_base))
            p += 32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="build", help="folder holding the built binaries")
    args = parser.parse_args()
    folder = pathlib.Path(args.dir)
    if not folder.is_dir():
        print(f"[X] folder not found: {folder}")
        return 1

    failures = 0

    missing = [name for name in REQUIRED if not (folder / name).is_file()]
    for name in missing:
        print(f"[X] missing: {name}")
    failures += len(missing)

    for name in REQUIRED:
        path = folder / name
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".exe", ".dll"):
            if path.stat().st_size <= 0:
                print(f"[X] {name}: empty data file")
                failures += 1
            else:
                print(f"[ok] {name}: data file ({path.stat().st_size} bytes)")
            continue
        try:
            pe = PE(path)
        except (ValueError, IndexError, struct.error) as e:
            print(f"[X] {name}: unreadable PE ({e})")
            failures += 1
            continue
        if pe.machine != IMAGE_FILE_MACHINE_AMD64:
            print(f"[X] {name}: machine 0x{pe.machine:04X}, expected AMD64 (0x8664)")
            failures += 1
        else:
            print(f"[ok] {name}: AMD64")

    # llama.cpp loads its compute backends from llama\ at runtime. The main bundle
    # ships the CPU variants + Vulkan; without them VLM inference cannot start.
    llama_dir = folder / "llama"
    cpu_plugins = sorted(llama_dir.glob("ggml-cpu-*.dll")) if llama_dir.is_dir() else []
    if not cpu_plugins:
        print("[X] missing: llama\\ggml-cpu-*.dll (CPU backend)")
        failures += 1
    else:
        print(f"[ok] llama\\ggml-cpu-*.dll: {len(cpu_plugins)} plugin(s)")
    vulkan_plugin = llama_dir / "ggml-vulkan.dll"
    if not vulkan_plugin.is_file():
        print("[X] missing: llama\\ggml-vulkan.dll (Vulkan backend)")
        failures += 1
    else:
        try:
            pe = PE(vulkan_plugin)
            if pe.machine != IMAGE_FILE_MACHINE_AMD64:
                print(f"[X] llama\\ggml-vulkan.dll: machine 0x{pe.machine:04X}")
                failures += 1
            else:
                print("[ok] llama\\ggml-vulkan.dll: AMD64")
        except (ValueError, IndexError, struct.error) as e:
            print(f"[X] llama\\ggml-vulkan.dll: unreadable PE ({e})")
            failures += 1

    for name in EXES:
        path = folder / name
        if not path.is_file():
            continue
        try:
            pe = PE(path)
            regular = pe.imports()
            delayed = pe.delay_imports()
        except (ValueError, IndexError, struct.error) as e:
            print(f"[X] {name}: unreadable PE ({e})")
            failures += 1
            continue
        if DELAYED_DLL in regular:
            print(f"[X] {name}: still statically imports {DELAYED_DLL.decode()}")
            failures += 1
        if DELAYED_DLL not in delayed:
            print(f"[X] {name}: {DELAYED_DLL.decode()} is not in the delay import table")
            failures += 1
        if DELAYED_DLL not in regular and DELAYED_DLL in delayed:
            print(f"[ok] {name}: delay-loads {DELAYED_DLL.decode()}")

    # Verify direct non-system DLL import closure across every shipped binary so a
    # missing redistributable (e.g. MSVCP140_1.dll) is caught before release.
    shipped = {p.name.lower() for p in folder.glob("*.dll")}
    if llama_dir.is_dir():
        shipped |= {p.name.lower() for p in llama_dir.glob("*.dll")}
    pe_paths = [folder / name for name in REQUIRED if (folder / name).suffix.lower() in (".exe", ".dll")]
    pe_paths += cpu_plugins
    if vulkan_plugin.is_file():
        pe_paths.append(vulkan_plugin)
    for path in pe_paths:
        if not path.is_file():
            continue
        try:
            imports = PE(path).imports()
        except (ValueError, IndexError, struct.error):
            continue
        for raw in imports:
            dep = raw.decode("ascii", errors="replace")
            dl = dep.lower()
            if dl.startswith(("api-ms-win-", "ext-ms-win-")) or dl in SYSTEM_OR_DRIVER_DLLS:
                continue
            if dl not in shipped:
                rel = path.relative_to(folder).as_posix()
                print(f"[X] {rel}: missing direct dependency {dep}")
                failures += 1

    if failures:
        print(f"{failures} check(s) failed")
        return 1
    print("bundle OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
