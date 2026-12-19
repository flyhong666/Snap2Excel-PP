#pragma once
// Built-in Watt Toolkit (Steam++) style GitHub direct accelerator.
//
// Why this exists:
// In mainland China, standard HTTPS connections to github.com and *.githubusercontent.com
// frequently suffer from DNS pollution and TLS ClientHello SNI resets (TCP RST).
//
// How it works (zero third-party proxy servers, zero external DLLs):
// 1. Resolves clean IPv4 addresses via domestic IP-literal DoH (AliDNS 223.5.5.5,
//    DNSPod 1.12.12.12, Cloudflare 1.1.1.1) with an in-memory TTL cache and system DNS fallback.
// 2. Opens a direct TCP connection to GitHub's official IP on port 443 and performs a Windows
//    SChannel TLS handshake with an empty SNI (pszTargetName = nullptr), bypassing SNI inspection.
// 3. Strictly verifies the server's TLS certificate chain and hostname against the *real*
//    target host (github.com / release-assets.githubusercontent.com / etc.) via CryptoAPI
//    CertVerifyCertificateChainPolicy(CERT_CHAIN_POLICY_SSL), preserving full HTTPS security.
// 4. Sends the real HTTP/1.1 Host header inside the encrypted TLS tunnel, following HTTPS
//    redirects (e.g. github.com -> release-assets.githubusercontent.com) and supporting Range
//    requests, chunked transfer encoding, timeouts, and immediate cancellation.
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace tr {

// True when `host` is a GitHub domain that supports empty-SNI direct TLS acceleration.
bool isGithubDirectHost(const std::wstring& host);

// True when `url` is an HTTPS URL targeting a GitHub direct-acceleration host.
bool isGithubDirectUrl(const std::wstring& url);

// Thread-safe group of active sockets that can be closed immediately on cancel / race win.
class DirectAbortGroup {
 public:
  DirectAbortGroup() = default;
  DirectAbortGroup(const DirectAbortGroup&) = delete;
  DirectAbortGroup& operator=(const DirectAbortGroup&) = delete;

  bool registerSocket(std::uintptr_t sock);
  bool unregisterSocket(std::uintptr_t sock);
  bool isAborted();
  void abortAll();

 private:
  std::mutex mu_;
  bool aborted_ = false;
  std::vector<std::uintptr_t> sockets_;
};

struct DirectResponseHeaders {
  int status = 0;
  long long contentLength = -1;
  std::wstring contentRange;
  std::wstring contentType;
  std::wstring contentEncoding;
  bool chunked = false;
};

struct DirectRequestOptions {
  int connectTimeoutMs = 4000;
  int ioTimeoutMs = 6000;
  bool noCache = false;
  std::wstring rangeHeader;  // e.g. L"Range: bytes=0-262143\r\n"
  const std::atomic<bool>* cancel = nullptr;
  DirectAbortGroup* abortGroup = nullptr;
};

// Perform a streaming HTTP/1.1 GET over Watt-Toolkit-style empty-SNI SChannel TLS.
//
// - Follows up to 6 HTTPS redirects (never downgrades HTTPS -> HTTP).
// - Once final response headers arrive, invokes `onHeaders(headers)`. If `onHeaders` returns
//   false, aborts immediately without reading the body (caller sets its own error).
// - Streams decoded body bytes (handling both Content-Length and chunked transfer encoding)
//   to `onChunk(data, len)`. Returning false from `onChunk` stops reading early (e.g. after
//   reading a probe prefix or on write error).
// - Returns true if the request completed normally (or was cleanly stopped by `onChunk` when
//   `error` is left empty); returns false with a concise Chinese message in `error` otherwise.
bool githubDirectGetStream(
    const std::wstring& initialUrl, const DirectRequestOptions& opt,
    const std::function<bool(const DirectResponseHeaders&, std::wstring& error)>& onHeaders,
    const std::function<bool(const char*, size_t, std::wstring& error)>& onChunk,
    std::wstring& error);

// Resolve IPv4 addresses for `host` via DoH (cached) with system DNS fallback.
// Exposed for unit testing and diagnostics.
std::vector<std::string> resolveGithubHostIps(const std::wstring& host, int timeoutMs = 2500,
                                              const std::atomic<bool>* cancel = nullptr);

}  // namespace tr
