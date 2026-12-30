#pragma once
// Pure-C++ policy predicates for MinerU2.5-Pro VLM escalation, UMA iGPU device
// selection, and physical-memory headroom guards (OpenCV-free for fast unit testing).
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi.h>
#endif

namespace tr {
namespace vlm_policy {

// Minimum available physical RAM (in MiB) required before opportunistic Stage-2
// `--algorithm auto` escalation loads the local 1.72 GB MinerU2.5-Pro-1.2B VLM
// (398 MB Q4_K_M decoder + 1,264 MB FP16 mmproj + ~350 MB KV/ViT scratch).
// Below 2048 MiB, loading mmproj triggers >130,000 4-KB PageIn swap faults on disk.
constexpr uint64_t kMinAvailPhysRamForAutoVlmMB = 2048ULL;

// Minimum dedicated VRAM (in bytes) required to automatically offload the 1.72 GB
// VLM + mmproj to GPU in VlmDevice::Auto mode. Rejects UMA integrated GPUs (e.g.
// Intel Iris Xe with 128 MB dedicated aperture) where Vulkan_Host DMA pinning and
// shared-RAM double buffering stall low-memory systems.
constexpr uint64_t kMinDedicatedVramForAutoVlmBytes = 1536ULL * 1024ULL * 1024ULL;

// Returns true when an OCR recognition box carries substantive lexical/numeric content
// rather than 1-2 character symbol/formatting-mark noise (such as Word paragraph marks
// '↵' misread as 't'/'It'/'Ht'/'↓', empty-cell slashes '/', or lonely checkboxes '□').
inline bool isSubstantiveOcrToken(const std::string& raw) {
  size_t a = 0;
  while (a < raw.size() && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
  size_t b = raw.size();
  while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
  if (a >= b) return false;

  int asciiDigits = 0;
  int asciiAlnum = 0;
  int substantiveUnicode = 0;

  size_t i = a;
  while (i < b) {
    const unsigned char c = static_cast<unsigned char>(raw[i]);
    if (c < 0x80) {
      if (std::isdigit(c)) {
        ++asciiDigits;
        ++asciiAlnum;
      } else if (std::isalpha(c)) {
        ++asciiAlnum;
      }
      ++i;
    } else if ((c & 0xE0) == 0xC0 && i + 1 < b) {
      // 2-byte UTF-8 (Latin-extended, Greek, Cyrillic, etc.)
      ++substantiveUnicode;
      i += 2;
    } else if ((c & 0xF0) == 0xE0 && i + 2 < b) {
      // 3-byte UTF-8: 0xE2 covers U+2000..U+2FFF (general punctuation, arrows '↓'/'↵',
      // math operators, geometric shapes '□'). CJK ideographs/kana/fullwidth live in
      // 0xE3..0xEF and are always substantive lexical characters.
      if (c != 0xE2) {
        ++substantiveUnicode;
      }
      i += 3;
    } else if ((c & 0xF8) == 0xF0 && i + 3 < b) {
      ++substantiveUnicode;
      i += 4;
    } else {
      ++i;
    }
  }

  if (substantiveUnicode >= 1) return true;
  if (asciiDigits >= 2) return true;
  if (asciiAlnum >= 3) return true;
  return false;
}

// Returns true for non-numeric 1-2 character symbol / formatting-mark noise tokens
// (e.g. Word '↵' paragraph marks misread as 't'/'It'/'Ht'/'k'/'↓', stray '+'/'|'/'□'),
// while preserving single-digit numeric cells ('0'..'9') as real data tokens.
inline bool isFormattingMarkNoiseToken(const std::string& raw) {
  if (isSubstantiveOcrToken(raw)) return false;
  for (unsigned char c : raw) {
    if (c < 0x80 && std::isdigit(c)) return false;
  }
  size_t a = 0;
  while (a < raw.size() && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
  return a < raw.size();
}

// Returns true when a strong-wired table has confident substantive text alongside a flood
// of non-numeric 1-2 char formatting-mark boxes (e.g. empty Word table cells showing '↵'),
// indicating those formatting-mark boxes should be excluded from Auto fallback routing so
// duplicate 1-char tokens ('t') do not manufacture false spatial-order energy or VLM reloads.
inline bool shouldFilterFormattingMarkNoiseForAuto(bool isStrongWired,
                                                   int substRec,
                                                   double substMeanScore,
                                                   int formattingNoiseCount) {
  return isStrongWired && substRec >= 8 && substMeanScore >= 0.86 && formattingNoiseCount >= 8;
}

// Determines whether low average OCR confidence on a structurally clean strong-wired
// table is merely driven by non-substantive formatting marks / empty-cell symbols
// (e.g. 100+ Word '↵' paragraph marks in empty form cells) while the real multi-char
// headers and values have high recognition confidence.
inline bool shouldUseSubstantiveConfidenceForTierA(bool isStrongWired,
                                                   double physicalEnergy,
                                                   double ocrMatchRatio,
                                                   int totalNonEmptyRec,
                                                   int substRec) {
  if (!isStrongWired) return false;
  if (physicalEnergy >= 12.0 || ocrMatchRatio < 0.92) return false;
  if (substRec < 8) return false;
  const int noiseTokens = totalNonEmptyRec - substRec;
  return noiseTokens >= 6;
}

inline bool hasEnoughRamForOpportunisticVlm(
    uint64_t availPhysBytes,
    uint64_t minRequiredMB = kMinAvailPhysRamForAutoVlmMB) {
  return availPhysBytes >= minRequiredMB * 1024ULL * 1024ULL;
}

inline bool shouldUseGpuForVlmAuto(bool hasDedicatedGpuDevice, uint64_t dedicatedVramBytes) {
  return hasDedicatedGpuDevice && dedicatedVramBytes >= kMinDedicatedVramForAutoVlmBytes;
}

#ifdef _WIN32
inline uint64_t queryAvailablePhysicalRamBytes() {
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    return static_cast<uint64_t>(ms.ullAvailPhys);
  }
  return 0;
}

// Dynamically probes DXGI adapters (without requiring dxgi.lib at link time) and returns
// the maximum DedicatedVideoMemory across hardware (non-software) GPU adapters.
inline uint64_t queryMaxHardwareDedicatedVramBytes() {
  HMODULE hDxgi = LoadLibraryW(L"dxgi.dll");
  if (!hDxgi) return 0;
  struct LibGuard {
    HMODULE h;
    ~LibGuard() {
      if (h) FreeLibrary(h);
    }
  } guard{hDxgi};

  using CreateDXGIFactory1Fn = HRESULT(WINAPI*)(REFIID, void**);
  auto fnCreate = reinterpret_cast<CreateDXGIFactory1Fn>(
      GetProcAddress(hDxgi, "CreateDXGIFactory1"));
  if (!fnCreate) return 0;

  // IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
  static const GUID kIidFactory1 = {
      0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
  IDXGIFactory1* factory = nullptr;
  if (FAILED(fnCreate(kIidFactory1, reinterpret_cast<void**>(&factory))) || !factory) {
    return 0;
  }

  uint64_t bestDedicated = 0;
  for (UINT idx = 0;; ++idx) {
    IDXGIAdapter1* adapter = nullptr;
    if (factory->EnumAdapters1(idx, &adapter) == DXGI_ERROR_NOT_FOUND || !adapter) break;
    DXGI_ADAPTER_DESC1 desc{};
    if (SUCCEEDED(adapter->GetDesc1(&desc))) {
      if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
        const uint64_t vram = static_cast<uint64_t>(desc.DedicatedVideoMemory);
        if (vram > bestDedicated) bestDedicated = vram;
      }
    }
    adapter->Release();
  }
  factory->Release();
  return bestDedicated;
}
#endif

}  // namespace vlm_policy
}  // namespace tr
