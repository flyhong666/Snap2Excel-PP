#pragma once
// Unhandled SEH crash minidump writer (zero link-time dependency: dynamically loads dbghelp.dll).
// Writes logs\crash_<app>_<YYYYMMDD_HHMMSS>_<pid>.dmp on fatal crashes so GPU/driver/PDF
// crashes in the field leave an actionable stack trace without requiring a debugger.
#include <windows.h>

#include <atomic>
#include <cstdio>
#include <string>

#include "logger.h"

namespace tr {
namespace crash_detail {

// Minimal dbghelp.h definitions so we do not require linking dbghelp.lib or pulling in dbghelp.h.
struct MiniDumpExceptionInfo {
  DWORD threadId;
  EXCEPTION_POINTERS* exceptionPointers;
  BOOL clientPointers;
};

using MiniDumpWriteDumpFn = BOOL(WINAPI*)(HANDLE hProcess, DWORD processId, HANDLE hFile,
                                          DWORD dumpType, MiniDumpExceptionInfo* exceptionParam,
                                          void* userStreamParam, void* callbackParam);

constexpr DWORD kMiniDumpWithDataSegs = 0x00000001;
constexpr DWORD kMiniDumpWithHandleData = 0x00000004;
constexpr DWORD kMiniDumpWithThreadInfo = 0x00001000;

inline wchar_t gDumpDir[MAX_PATH] = {};
inline wchar_t gAppTag[64] = {};
inline std::atomic<bool> gHandlingCrash{false};

inline LONG WINAPI unhandledFilter(EXCEPTION_POINTERS* ep) {
  if (gHandlingCrash.exchange(true)) return EXCEPTION_EXECUTE_HANDLER;

  const DWORD code = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionCode : 0;
  const void* addr = (ep && ep->ExceptionRecord) ? ep->ExceptionRecord->ExceptionAddress : nullptr;
  TR_LOG_ERROR("crash", "unhandled SEH exception code=0x%08lX addr=%p", (unsigned long)code, addr);

  if (gDumpDir[0] != L'\0') {
    CreateDirectoryW(gDumpDir, nullptr);
    SYSTEMTIME st{};
    GetLocalTime(&st);
    wchar_t path[MAX_PATH * 2]{};
    std::swprintf(path, sizeof(path) / sizeof(path[0]),
                  L"%s\\crash_%s_%04u%02u%02u_%02u%02u%02u_%lu.dmp", gDumpDir,
                  gAppTag[0] ? gAppTag : L"app", (unsigned)st.wYear, (unsigned)st.wMonth,
                  (unsigned)st.wDay, (unsigned)st.wHour, (unsigned)st.wMinute, (unsigned)st.wSecond,
                  (unsigned long)GetCurrentProcessId());

    HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll");
    if (dbghelp) {
      auto writeDump =
          reinterpret_cast<MiniDumpWriteDumpFn>(GetProcAddress(dbghelp, "MiniDumpWriteDump"));
      if (writeDump) {
        HANDLE hFile = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile != INVALID_HANDLE_VALUE) {
          MiniDumpExceptionInfo mei{};
          mei.threadId = GetCurrentThreadId();
          mei.exceptionPointers = ep;
          mei.clientPointers = FALSE;
          const DWORD flags =
              kMiniDumpWithDataSegs | kMiniDumpWithHandleData | kMiniDumpWithThreadInfo;
          const BOOL ok =
              writeDump(GetCurrentProcess(), GetCurrentProcessId(), hFile, flags, &mei, nullptr,
                        nullptr);
          CloseHandle(hFile);
          if (ok) {
            TR_LOG_ERROR("crash", "minidump written successfully");
          } else {
            DeleteFileW(path);
          }
        }
      }
      FreeLibrary(dbghelp);
    }
  }
  tr::shutdownLogger();
  return EXCEPTION_EXECUTE_HANDLER;
}

}  // namespace crash_detail

inline void installCrashDumpHandler(const std::wstring& appTag, const std::wstring& logsDir) {
  std::wcsncpy(crash_detail::gAppTag, appTag.c_str(),
               (sizeof(crash_detail::gAppTag) / sizeof(wchar_t)) - 1);
  crash_detail::gAppTag[(sizeof(crash_detail::gAppTag) / sizeof(wchar_t)) - 1] = L'\0';
  std::wcsncpy(crash_detail::gDumpDir, logsDir.c_str(),
               (sizeof(crash_detail::gDumpDir) / sizeof(wchar_t)) - 1);
  crash_detail::gDumpDir[(sizeof(crash_detail::gDumpDir) / sizeof(wchar_t)) - 1] = L'\0';
  SetUnhandledExceptionFilter(crash_detail::unhandledFilter);
}

}  // namespace tr
