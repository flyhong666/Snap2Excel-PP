#pragma once
// Preflight check for the local ONNX Runtime (+ optional DirectML / OpenVINO) runtime.
//
// Both exes delay-load onnxruntime.dll (/DELAYLOAD), so a missing DLL or an enterprise
// policy that blocks the unsigned DLL no longer kills the process inside the loader
// (0xc0000142 / 0xc000001d) before main/wWinMain runs. Instead the first local
// recognition calls checkLocalRuntime(): it loads the DLL chain itself under SEH and
// turns any failure into a message the UI can show.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <intrin.h>

#include <atomic>
#include <cstdio>
#include <functional>
#include <string>

#include "win_path.h"

namespace tr {

// True when the CPU advertises AVX and the OS has enabled XMM/YMM state saving.
inline bool cpuHasAvx() {
  int regs[4] = {0, 0, 0, 0};
  __cpuid(regs, 0);
  if (regs[0] < 1) return false;
  __cpuid(regs, 1);
  constexpr int kOsxsave = 1 << 27;
  constexpr int kAvx = 1 << 28;
  if ((regs[2] & kOsxsave) == 0 || (regs[2] & kAvx) == 0) return false;
  return (_xgetbv(0) & 0x6) == 0x6;
}

// Directory of the running exe (no trailing slash).
inline std::wstring moduleDir() {
  std::wstring path(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), (DWORD)path.size());
    if (n == 0) return L"";
    if (n < path.size()) {
      path.resize(n);
      break;
    }
    path.resize(path.size() * 2);
  }
  const size_t slash = path.find_last_of(L"\\/");
  return slash == std::wstring::npos ? L"" : path.substr(0, slash);
}

// SEH-safe LoadLibraryExW: a DllMain that faults surfaces as `exception` here instead
// of terminating the process. Kept free of C++ objects so MSVC allows __try in it.
inline HMODULE loadDllChecked(const wchar_t* path, DWORD* error, DWORD* exception) {
  *error = 0;
  *exception = 0;
  HMODULE module = nullptr;
  __try {
    module = LoadLibraryExW(
        path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    *exception = GetExceptionCode();
    return nullptr;
  }
  if (module == nullptr) *error = GetLastError();
  return module;
}

// Returns an empty string when the local ONNX Runtime is usable; otherwise a Chinese
// message naming the failing component and the likely cause.
inline std::wstring checkLocalRuntime(
    const std::function<void(const std::wstring&)>& onLoadingDll = nullptr,
    const std::atomic<bool>* cancel = nullptr) {
  struct DllSpec {
    const wchar_t* name;
    bool required;
  };
  const DllSpec kDlls[] = {
      {L"DirectML.dll", false},
      {L"onnxruntime_providers_shared.dll", false},
      {L"onnxruntime.dll", true},
  };
  const std::wstring dir = moduleDir();
  for (const DllSpec& spec : kDlls) {
    if (cancel && cancel->load()) return L"";
    const wchar_t* name = spec.name;
    const std::wstring path = dir.empty() ? std::wstring(name) : dir + L"\\" + name;
    const std::wstring winPath = toWin32LongPath(path);
    if (GetFileAttributesW(winPath.c_str()) == INVALID_FILE_ATTRIBUTES) {
      if (!spec.required) continue;
      return std::wstring(L"程序目录缺少本地推理组件 ") + name +
             L"。请完整解压发布包（不要只复制 exe），或重新下载后再试。";
    }
    if (onLoadingDll) onLoadingDll(name);
    DWORD error = 0;
    DWORD exception = 0;
    if (loadDllChecked(winPath.c_str(), &error, &exception) != nullptr) continue;

    if (exception != 0) {
      wchar_t code[16];
      swprintf_s(code, L"0x%08X", (unsigned)exception);
      return std::wstring(L"本地推理组件 ") + name + L" 加载时崩溃（异常码 " + code +
             L"）。请更新显卡 / 芯片组驱动后重试，并把程序目录加入安全软件白名单。";
    }
    if (error == ERROR_MOD_NOT_FOUND || error == ERROR_DLL_NOT_FOUND) {
      return std::wstring(L"本地推理组件 ") + name +
             L" 的依赖文件缺失（错误 126）。请完整解压发布包后重试（如仍报错可安装最新 VC++ 运行库）。";
    }
    if (error == ERROR_DLL_INIT_FAILED) {
      return std::wstring(L"本地推理组件 ") + name +
             L" 初始化失败（0xc0000142），通常是企业安全策略（AppLocker / WDAC、杀毒软件、"
             L"EDR）拦截了未签名 DLL，或下载锁定（MotW）未解除。请把程序目录加入信任白名单，"
             L"或右键 zip → 属性 → 解除锁定后重新解压。";
    }
    if (error == ERROR_ACCESS_DENIED) {
      return std::wstring(L"本地推理组件 ") + name +
             L" 被系统拒绝加载（错误 5），可能被安全软件隔离或文件权限受限。"
             L"请检查杀毒软件的隔离记录与目录权限。";
    }
    if (error == ERROR_BAD_EXE_FORMAT) {
      return std::wstring(L"本地推理组件 ") + name +
             L" 与当前程序架构不符（错误 193）。请使用 win64 发布包。";
    }
    return std::wstring(L"本地推理组件 ") + name + L" 加载失败（错误 " +
           std::to_wstring(error) + L"）。请重新解压发布包后重试。";
  }
  return L"";
}

}  // namespace tr
