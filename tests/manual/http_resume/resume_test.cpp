// Scratch verification: exercises the resumable httpDownload from model_fetch.cpp
// directly (the anonymous namespace is reachable by including the translation unit).
#include <cstdio>
#include <string>

#include "../../../src/model_fetch.cpp"

int main(int argc, char** argv) {
  if (argc < 4) {
    printf("usage: resume_test <url> <dest> <cancel-after-bytes>\n");
    return 2;
  }
  const std::wstring url = tr::widen(argv[1]);
  const std::wstring dest = tr::widen(argv[2]);
  const long long cancelAfter = atoll(argv[3]);

  std::atomic<bool> cancel{false};
  std::atomic<long long> seen{0};
  std::wstring error;
  const bool ok = tr::httpDownload(
      url, dest, &cancel,
      [&](int pct) {
        // Simulate an interruption: flip cancel once enough bytes are on disk.
        long long sz = 0;
        if (tr::fileSizeOf(dest, sz) && sz >= cancelAfter) cancel = true;
        seen = pct;
      },
      error, false, true);
  long long sz = 0;
  tr::fileSizeOf(dest, sz);
  printf("ok=%d bytes=%lld pct=%lld error=%ls\n", ok ? 1 : 0, sz, (long long)seen.load(),
         error.c_str());
  return ok ? 0 : 1;
}
