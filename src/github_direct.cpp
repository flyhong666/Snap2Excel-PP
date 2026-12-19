#include "github_direct.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define SECURITY_WIN32

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <schannel.h>
#include <security.h>
#include <wincrypt.h>
#include <winhttp.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cwctype>
#include <mutex>
#include <nlohmann/json.hpp>
#include <unordered_map>

namespace tr {
namespace {

using Clock = std::chrono::steady_clock;

void ensureWinsockInit() {
  static std::once_flag once;
  std::call_once(once, [] {
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
  });
}

std::wstring toLowerW(std::wstring s) {
  for (wchar_t& c : s) c = (wchar_t)towlower(c);
  return s;
}

std::string toLowerA(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
  }
  return s;
}

std::string wideToAscii(const std::wstring& w) {
  std::string out;
  out.reserve(w.size());
  for (wchar_t c : w) {
    if (c < 0x80) out.push_back((char)c);
  }
  return out;
}

std::wstring asciiToWide(const std::string& s) {
  std::wstring out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back((wchar_t)c);
  return out;
}

std::string trimAscii(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  size_t e = s.size();
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n'))
    --e;
  return s.substr(b, e - b);
}

bool isValidPublicIpv4(const std::string& ip) {
  in_addr addr{};
  if (inet_pton(AF_INET, ip.c_str(), &addr) != 1) return false;
  const uint32_t h = ntohl(addr.s_addr);
  const uint8_t a = (uint8_t)(h >> 24);
  const uint8_t b = (uint8_t)((h >> 16) & 0xFF);
  // Reject 0.0.0.0/8, 127.0.0.0/8 (loopback), 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16,
  // 169.254.0.0/16 (link-local), and 198.18.0.0/15 (benchmark / fake-ip TUN pool).
  if (a == 0 || a == 10 || a == 127) return false;
  if (a == 169 && b == 254) return false;
  if (a == 172 && b >= 16 && b <= 31) return false;
  if (a == 192 && b == 168) return false;
  if (a == 198 && (b == 18 || b == 19)) return false;
  if (a >= 224) return false;
  return true;
}

struct ParsedUrl {
  bool secure = true;
  std::wstring host;
  INTERNET_PORT port = 443;
  std::wstring path;
};

bool crackUrl(const std::wstring& url, ParsedUrl& out) {
  URL_COMPONENTS c{};
  c.dwStructSize = sizeof(c);
  c.dwSchemeLength = c.dwHostNameLength = c.dwUrlPathLength = c.dwExtraInfoLength = (DWORD)-1;
  if (!WinHttpCrackUrl(url.c_str(), (DWORD)url.size(), 0, &c)) return false;
  if (c.nScheme != INTERNET_SCHEME_HTTPS && c.nScheme != INTERNET_SCHEME_HTTP) return false;
  out.secure = (c.nScheme == INTERNET_SCHEME_HTTPS);
  out.host.assign(c.lpszHostName, c.dwHostNameLength);
  out.port = c.nPort;
  out.path.assign(c.lpszUrlPath, c.dwUrlPathLength);
  if (c.dwExtraInfoLength) out.path.append(c.lpszExtraInfo, c.dwExtraInfoLength);
  if (out.path.empty()) out.path = L"/";
  return !out.host.empty();
}

bool resolveRedirect(const std::wstring& baseUrl, const std::wstring& location,
                     std::wstring& outUrl) {
  if (location.empty()) return false;
  if (location.rfind(L"https://", 0) == 0) {
    outUrl = location;
    return true;
  }
  if (location.rfind(L"http://", 0) == 0) {
    if (baseUrl.rfind(L"https://", 0) == 0) return false;  // disallow HTTPS -> HTTP downgrade
    outUrl = location;
    return true;
  }
  ParsedUrl base;
  if (!crackUrl(baseUrl, base)) return false;
  const std::wstring scheme = base.secure ? L"https" : L"http";
  const bool defaultPort = (base.secure && base.port == 443) || (!base.secure && base.port == 80);
  const std::wstring origin =
      scheme + L"://" + base.host + (defaultPort ? L"" : (L":" + std::to_wstring(base.port)));
  if (location.rfind(L"//", 0) == 0) {
    outUrl = scheme + L":" + location;
    return true;
  }
  if (location[0] == L'/') {
    outUrl = origin + location;
    return true;
  }
  const size_t slash = base.path.find_last_of(L'/');
  const std::wstring dir = slash == std::wstring::npos ? L"/" : base.path.substr(0, slash + 1);
  outUrl = origin + dir + location;
  return true;
}

// --- DoH DNS resolver with 5-minute TTL cache ----------------------------------------

struct DnsCacheEntry {
  std::vector<std::string> ips;
  Clock::time_point expires;
};

std::mutex gDnsCacheMutex;
std::unordered_map<std::string, DnsCacheEntry> gDnsCache;

bool queryDohEndpoint(const std::wstring& dohHost, const std::wstring& path, int timeoutMs,
                      const std::atomic<bool>* cancel, std::vector<std::string>& outIps) {
  if (cancel && cancel->load()) return false;
  HINTERNET session = WinHttpOpen(L"Snap2Excel-PP/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                  WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
  if (!session) return false;
  WinHttpSetTimeouts(session, timeoutMs, timeoutMs, timeoutMs, timeoutMs);

  HINTERNET connect = WinHttpConnect(session, dohHost.c_str(), INTERNET_DEFAULT_HTTPS_PORT, 0);
  HINTERNET request =
      connect ? WinHttpOpenRequest(connect, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                   WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE)
              : nullptr;

  std::string body;
  bool ok = false;
  if (request) {
    WinHttpAddRequestHeaders(request, L"Accept: application/dns-json\r\n", (DWORD)-1L,
                             WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    if (WinHttpSendRequest(request, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0,
                           0) &&
        WinHttpReceiveResponse(request, nullptr)) {
      DWORD status = 0;
      DWORD statusLen = sizeof(status);
      if (WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                              WINHTTP_HEADER_NAME_BY_INDEX, &status, &statusLen,
                              WINHTTP_NO_HEADER_INDEX) &&
          status == 200) {
        char buf[4096];
        for (;;) {
          if (cancel && cancel->load()) break;
          DWORD read = 0;
          if (!WinHttpReadData(request, buf, sizeof(buf), &read) || read == 0) break;
          if (body.size() + read > 65536) break;
          body.append(buf, read);
        }
        ok = !body.empty();
      }
    }
  }
  if (request) WinHttpCloseHandle(request);
  if (connect) WinHttpCloseHandle(connect);
  WinHttpCloseHandle(session);
  if (!ok) return false;

  const auto j = nlohmann::json::parse(body, nullptr, false);
  if (j.is_discarded() || !j.contains("Answer") || !j["Answer"].is_array()) return false;
  for (const auto& ans : j["Answer"]) {
    if (!ans.is_object()) continue;
    if (ans.value("type", 0) != 1) continue;
    const std::string ip = ans.value("data", std::string());
    if (isValidPublicIpv4(ip) &&
        std::find(outIps.begin(), outIps.end(), ip) == outIps.end()) {
      outIps.push_back(ip);
    }
  }
  return !outIps.empty();
}

// --- Non-blocking Winsock2 + SChannel TLS socket (empty SNI) -------------------------

struct TlsSocket {
  SOCKET sock = INVALID_SOCKET;
  DirectAbortGroup* abortGroup = nullptr;
  CredHandle cred{};
  bool hasCred = false;
  CtxtHandle ctxt{};
  bool hasCtxt = false;
  SecPkgContext_StreamSizes sizes{};
  std::vector<char> encBuf;    // unread encrypted bytes from socket
  std::vector<char> plainBuf;  // decrypted application bytes waiting for caller
  size_t plainOff = 0;
  bool tlsEof = false;

  TlsSocket() = default;
  TlsSocket(const TlsSocket&) = delete;
  TlsSocket& operator=(const TlsSocket&) = delete;

  ~TlsSocket() { close(); }

  void close() {
    if (hasCtxt) {
      DeleteSecurityContext(&ctxt);
      hasCtxt = false;
    }
    if (hasCred) {
      FreeCredentialsHandle(&cred);
      hasCred = false;
    }
    if (sock != INVALID_SOCKET) {
      if (!abortGroup || abortGroup->unregisterSocket((std::uintptr_t)sock)) {
        closesocket(sock);
      }
      sock = INVALID_SOCKET;
    }
  }

  bool isCancelled(const std::atomic<bool>* cancel) const {
    if (cancel && cancel->load()) return true;
    if (abortGroup && abortGroup->isAborted()) return true;
    return false;
  }

  bool waitSocket(bool forWrite, int timeoutMs, const std::atomic<bool>* cancel) {
    const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
    for (;;) {
      if (isCancelled(cancel)) return false;
      const auto remainMs =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
      if (remainMs <= 0) return false;
      const long sliceMs = (long)(std::min<long long>)(remainMs, 100);

      fd_set fds;
      FD_ZERO(&fds);
      FD_SET(sock, &fds);
      fd_set errfds;
      FD_ZERO(&errfds);
      FD_SET(sock, &errfds);
      timeval tv{};
      tv.tv_sec = sliceMs / 1000;
      tv.tv_usec = (sliceMs % 1000) * 1000;

      const int r = select(0, forWrite ? nullptr : &fds, forWrite ? &fds : nullptr, &errfds, &tv);
      if (r < 0) return false;
      if (r > 0) {
        if (FD_ISSET(sock, &errfds)) return false;
        return true;
      }
    }
  }

  bool rawSendAll(const char* data, size_t len, int timeoutMs, const std::atomic<bool>* cancel) {
    size_t sent = 0;
    while (sent < len) {
      if (!waitSocket(true, timeoutMs, cancel)) return false;
      const int chunk = (int)(std::min<size_t>)(len - sent, 65536);
      const int n = ::send(sock, data + sent, chunk, 0);
      if (n <= 0) {
        const int err = WSAGetLastError();
        if (err == WSAEWOULDBLOCK) continue;
        return false;
      }
      sent += (size_t)n;
    }
    return true;
  }

  int rawRecvSome(char* dst, size_t cap, int timeoutMs, const std::atomic<bool>* cancel) {
    for (;;) {
      if (!waitSocket(false, timeoutMs, cancel)) return -1;
      const int n = ::recv(sock, dst, (int)(std::min<size_t>)(cap, 65536), 0);
      if (n > 0) return n;
      if (n == 0) return 0;
      const int err = WSAGetLastError();
      if (err == WSAEWOULDBLOCK) continue;
      return -1;
    }
  }

  bool connectTcp(const std::string& ip, uint16_t port, int timeoutMs,
                  const std::atomic<bool>* cancel) {
    ensureWinsockInit();
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) != 1) return false;

    SOCKET s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    u_long nonBlocking = 1;
    ioctlsocket(s, FIONBIO, &nonBlocking);

    if (abortGroup && !abortGroup->registerSocket((std::uintptr_t)s)) {
      closesocket(s);
      return false;
    }
    sock = s;

    const int rc = ::connect(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
    if (rc == SOCKET_ERROR) {
      const int err = WSAGetLastError();
      if (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS) return false;
      if (!waitSocket(true, timeoutMs, cancel)) return false;
      int soErr = 0;
      int soLen = sizeof(soErr);
      if (getsockopt(sock, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&soErr), &soLen) != 0 ||
          soErr != 0) {
        return false;
      }
    }
    return true;
  }

  bool verifyCertificateForHost(const std::wstring& realHost) {
    PCCERT_CONTEXT certCtx = nullptr;
    if (QueryContextAttributesW(&ctxt, SECPKG_ATTR_REMOTE_CERT_CONTEXT, &certCtx) != SEC_E_OK ||
        !certCtx) {
      return false;
    }
    CERT_CHAIN_PARA chainPara{};
    chainPara.cbSize = sizeof(chainPara);
    PCCERT_CHAIN_CONTEXT chainCtx = nullptr;
    const BOOL gotChain = CertGetCertificateChain(nullptr, certCtx, nullptr, certCtx->hCertStore,
                                                  &chainPara, 0, nullptr, &chainCtx);
    bool valid = false;
    if (gotChain && chainCtx) {
      SSL_EXTRA_CERT_CHAIN_POLICY_PARA sslPara{};
      sslPara.cbSize = sizeof(sslPara);
      sslPara.dwAuthType = AUTHTYPE_SERVER;
      sslPara.pwszServerName = const_cast<LPWSTR>(realHost.c_str());

      CERT_CHAIN_POLICY_PARA policyPara{};
      policyPara.cbSize = sizeof(policyPara);
      policyPara.pvExtraPolicyPara = &sslPara;

      CERT_CHAIN_POLICY_STATUS policyStatus{};
      policyStatus.cbSize = sizeof(policyStatus);

      if (CertVerifyCertificateChainPolicy(CERT_CHAIN_POLICY_SSL, chainCtx, &policyPara,
                                           &policyStatus) &&
          policyStatus.dwError == 0) {
        valid = true;
      }
      CertFreeCertificateChain(chainCtx);
    }
    CertFreeCertificateContext(certCtx);
    return valid;
  }

  bool handshakeNoSni(const std::wstring& realHost, bool omitSni, int timeoutMs,
                      const std::atomic<bool>* cancel) {
    SCHANNEL_CRED sc{};
    sc.dwVersion = SCHANNEL_CRED_VERSION;
    sc.grbitEnabledProtocols = 0;  // let OS negotiate TLS 1.3 / 1.2
    sc.dwFlags =
        SCH_CRED_MANUAL_CRED_VALIDATION | SCH_CRED_NO_DEFAULT_CREDS | SCH_USE_STRONG_CRYPTO;

    TimeStamp expiry{};
    if (AcquireCredentialsHandleW(nullptr, const_cast<LPWSTR>(UNISP_NAME_W), SECPKG_CRED_OUTBOUND,
                                  nullptr, &sc, nullptr, nullptr, &cred, &expiry) != SEC_E_OK) {
      return false;
    }
    hasCred = true;

    // Watt Toolkit core principle: pass nullptr as pszTargetName so Windows SChannel omits the
    // TLS SNI extension in ClientHello, bypassing SNI-based TCP resets while we still strictly
    // verify the server's certificate against `realHost` immediately after the handshake.
    LPWSTR targetSni = omitSni ? nullptr : const_cast<LPWSTR>(realHost.c_str());

    const DWORD reqFlags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT |
                           ISC_REQ_CONFIDENTIALITY | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM |
                           ISC_REQ_MANUAL_CRED_VALIDATION;
    DWORD outFlags = 0;

    SecBuffer outBuf{};
    outBuf.BufferType = SECBUFFER_TOKEN;
    SecBufferDesc outDesc{SECBUFFER_VERSION, 1, &outBuf};

    SECURITY_STATUS st = InitializeSecurityContextW(&cred, nullptr, targetSni, reqFlags, 0, 0,
                                                    nullptr, 0, &ctxt, &outDesc, &outFlags,
                                                    &expiry);
    if (st != SEC_I_CONTINUE_NEEDED) {
      if (outBuf.pvBuffer) FreeContextBuffer(outBuf.pvBuffer);
      return false;
    }
    hasCtxt = true;

    if (outBuf.cbBuffer > 0 && outBuf.pvBuffer) {
      const bool sent =
          rawSendAll(reinterpret_cast<const char*>(outBuf.pvBuffer), outBuf.cbBuffer, timeoutMs,
                     cancel);
      FreeContextBuffer(outBuf.pvBuffer);
      if (!sent) return false;
    }

    char recvTmp[16384];
    while (st == SEC_I_CONTINUE_NEEDED || st == SEC_E_INCOMPLETE_MESSAGE) {
      if (encBuf.empty() || st == SEC_E_INCOMPLETE_MESSAGE) {
        const int n = rawRecvSome(recvTmp, sizeof(recvTmp), timeoutMs, cancel);
        if (n <= 0) return false;
        encBuf.insert(encBuf.end(), recvTmp, recvTmp + n);
        if (encBuf.size() > 256 * 1024) return false;
      }

      SecBuffer inBufs[2]{};
      inBufs[0].BufferType = SECBUFFER_TOKEN;
      inBufs[0].pvBuffer = encBuf.data();
      inBufs[0].cbBuffer = (unsigned long)encBuf.size();
      inBufs[1].BufferType = SECBUFFER_EMPTY;
      SecBufferDesc inDesc{SECBUFFER_VERSION, 2, inBufs};

      SecBuffer stepOut{};
      stepOut.BufferType = SECBUFFER_TOKEN;
      SecBufferDesc stepOutDesc{SECBUFFER_VERSION, 1, &stepOut};

      st = InitializeSecurityContextW(&cred, &ctxt, targetSni, reqFlags, 0, 0, &inDesc, 0, nullptr,
                                      &stepOutDesc, &outFlags, &expiry);

      if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED ||
          (FAILED(st) && (outFlags & ISC_RET_EXTENDED_ERROR))) {
        if (stepOut.cbBuffer > 0 && stepOut.pvBuffer) {
          const bool sent =
              rawSendAll(reinterpret_cast<const char*>(stepOut.pvBuffer), stepOut.cbBuffer,
                         timeoutMs, cancel);
          FreeContextBuffer(stepOut.pvBuffer);
          if (!sent) return false;
        }
      } else if (stepOut.pvBuffer) {
        FreeContextBuffer(stepOut.pvBuffer);
      }

      if (st == SEC_E_INCOMPLETE_MESSAGE) continue;

      if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED) {
        if (inBufs[1].BufferType == SECBUFFER_EXTRA && inBufs[1].cbBuffer > 0) {
          const size_t extra = inBufs[1].cbBuffer;
          const size_t consumed = encBuf.size() - extra;
          std::memmove(encBuf.data(), encBuf.data() + consumed, extra);
          encBuf.resize(extra);
        } else {
          encBuf.clear();
        }
      } else {
        return false;
      }
    }

    if (st != SEC_E_OK) return false;
    if (!verifyCertificateForHost(realHost)) return false;
    if (QueryContextAttributesW(&ctxt, SECPKG_ATTR_STREAM_SIZES, &sizes) != SEC_E_OK) return false;
    return true;
  }

  bool tlsWriteAll(const char* data, size_t len, int timeoutMs, const std::atomic<bool>* cancel) {
    std::vector<char> msg(sizes.cbHeader + sizes.cbMaximumMessage + sizes.cbTrailer);
    size_t off = 0;
    while (off < len) {
      const size_t chunk = (std::min<size_t>)(len - off, sizes.cbMaximumMessage);
      std::memcpy(msg.data() + sizes.cbHeader, data + off, chunk);

      SecBuffer bufs[4]{};
      bufs[0].BufferType = SECBUFFER_STREAM_HEADER;
      bufs[0].pvBuffer = msg.data();
      bufs[0].cbBuffer = sizes.cbHeader;
      bufs[1].BufferType = SECBUFFER_DATA;
      bufs[1].pvBuffer = msg.data() + sizes.cbHeader;
      bufs[1].cbBuffer = (unsigned long)chunk;
      bufs[2].BufferType = SECBUFFER_STREAM_TRAILER;
      bufs[2].pvBuffer = msg.data() + sizes.cbHeader + chunk;
      bufs[2].cbBuffer = sizes.cbTrailer;
      bufs[3].BufferType = SECBUFFER_EMPTY;
      SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};

      if (EncryptMessage(&ctxt, 0, &desc, 0) != SEC_E_OK) return false;
      const size_t total = bufs[0].cbBuffer + bufs[1].cbBuffer + bufs[2].cbBuffer;
      if (!rawSendAll(msg.data(), total, timeoutMs, cancel)) return false;
      off += chunk;
    }
    return true;
  }

  // Returns >0 bytes read, 0 on clean EOF, -1 on error/timeout/cancel.
  int tlsReadSome(char* dst, size_t cap, int timeoutMs, const std::atomic<bool>* cancel) {
    if (plainOff < plainBuf.size()) {
      const size_t avail = plainBuf.size() - plainOff;
      const size_t take = (std::min)(cap, avail);
      std::memcpy(dst, plainBuf.data() + plainOff, take);
      plainOff += take;
      if (plainOff == plainBuf.size()) {
        plainBuf.clear();
        plainOff = 0;
      }
      return (int)take;
    }
    if (tlsEof) return 0;

    char recvTmp[16384];
    for (;;) {
      if (encBuf.empty()) {
        const int n = rawRecvSome(recvTmp, sizeof(recvTmp), timeoutMs, cancel);
        if (n < 0) return -1;
        if (n == 0) {
          tlsEof = true;
          return 0;
        }
        encBuf.insert(encBuf.end(), recvTmp, recvTmp + n);
      }

      SecBuffer bufs[4]{};
      bufs[0].BufferType = SECBUFFER_DATA;
      bufs[0].pvBuffer = encBuf.data();
      bufs[0].cbBuffer = (unsigned long)encBuf.size();
      bufs[1].BufferType = SECBUFFER_EMPTY;
      bufs[2].BufferType = SECBUFFER_EMPTY;
      bufs[3].BufferType = SECBUFFER_EMPTY;
      SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};

      const SECURITY_STATUS st = DecryptMessage(&ctxt, &desc, 0, nullptr);
      if (st == SEC_E_INCOMPLETE_MESSAGE) {
        const int n = rawRecvSome(recvTmp, sizeof(recvTmp), timeoutMs, cancel);
        if (n <= 0) return -1;
        encBuf.insert(encBuf.end(), recvTmp, recvTmp + n);
        continue;
      }
      if (st == SEC_I_CONTEXT_EXPIRED) {
        tlsEof = true;
        encBuf.clear();
        return 0;
      }

      // Extract any decrypted plaintext and trailing extra ciphertext before mutating encBuf.
      std::vector<char> decrypted;
      std::vector<char> extra;
      for (int i = 0; i < 4; ++i) {
        if (bufs[i].BufferType == SECBUFFER_DATA && bufs[i].cbBuffer > 0) {
          const char* p = reinterpret_cast<const char*>(bufs[i].pvBuffer);
          decrypted.insert(decrypted.end(), p, p + bufs[i].cbBuffer);
        } else if (bufs[i].BufferType == SECBUFFER_EXTRA && bufs[i].cbBuffer > 0) {
          const char* p = reinterpret_cast<const char*>(bufs[i].pvBuffer);
          extra.assign(p, p + bufs[i].cbBuffer);
        }
      }
      encBuf = std::move(extra);

      if (st == SEC_I_RENEGOTIATE) {
        // Handle TLS 1.3 post-handshake messages (e.g. NewSessionTicket) or renegotiation.
        SecBuffer inBufs[2]{};
        inBufs[0].BufferType = SECBUFFER_TOKEN;
        inBufs[0].pvBuffer = encBuf.empty() ? nullptr : encBuf.data();
        inBufs[0].cbBuffer = (unsigned long)encBuf.size();
        inBufs[1].BufferType = SECBUFFER_EMPTY;
        SecBufferDesc inDesc{SECBUFFER_VERSION, 2, inBufs};
        SecBuffer outBuf{};
        outBuf.BufferType = SECBUFFER_TOKEN;
        SecBufferDesc outDesc{SECBUFFER_VERSION, 1, &outBuf};
        DWORD outFlags = 0;
        TimeStamp expiry{};
        const DWORD reqFlags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT |
                               ISC_REQ_CONFIDENTIALITY | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM |
                               ISC_REQ_MANUAL_CRED_VALIDATION;
        const SECURITY_STATUS rst = InitializeSecurityContextW(
            &cred, &ctxt, nullptr, reqFlags, 0, 0, &inDesc, 0, nullptr, &outDesc, &outFlags,
            &expiry);
        if (outBuf.cbBuffer > 0 && outBuf.pvBuffer) {
          const bool sent =
              rawSendAll(reinterpret_cast<const char*>(outBuf.pvBuffer), outBuf.cbBuffer,
                         timeoutMs, cancel);
          FreeContextBuffer(outBuf.pvBuffer);
          if (!sent) return -1;
        }
        if (rst != SEC_E_OK && rst != SEC_I_CONTINUE_NEEDED) return -1;
        if (inBufs[1].BufferType == SECBUFFER_EXTRA && inBufs[1].cbBuffer > 0) {
          const size_t ex = inBufs[1].cbBuffer;
          const size_t consumed = encBuf.size() - ex;
          std::memmove(encBuf.data(), encBuf.data() + consumed, ex);
          encBuf.resize(ex);
        } else {
          encBuf.clear();
        }
      } else if (st != SEC_E_OK) {
        return -1;
      }

      if (!decrypted.empty()) {
        const size_t take = (std::min)(cap, decrypted.size());
        std::memcpy(dst, decrypted.data(), take);
        if (take < decrypted.size()) {
          plainBuf.assign(decrypted.begin() + (ptrdiff_t)take, decrypted.end());
          plainOff = 0;
        }
        return (int)take;
      }
    }
  }
};

// Parse HTTP/1.1 response status + headers from `headerBlock` (without trailing \r\n\r\n).
bool parseHttpHeaders(const std::string& headerBlock, DirectResponseHeaders& out,
                      std::wstring& outLocation) {
  out = DirectResponseHeaders{};
  outLocation.clear();

  size_t lineEnd = headerBlock.find("\r\n");
  const std::string statusLine =
      lineEnd == std::string::npos ? headerBlock : headerBlock.substr(0, lineEnd);
  const size_t sp1 = statusLine.find(' ');
  if (sp1 == std::string::npos) return false;
  size_t codeStart = sp1 + 1;
  while (codeStart < statusLine.size() && statusLine[codeStart] == ' ') ++codeStart;
  if (codeStart + 3 > statusLine.size()) return false;
  out.status = std::atoi(statusLine.substr(codeStart, 3).c_str());
  if (out.status < 100 || out.status > 599) return false;

  if (lineEnd == std::string::npos) return true;
  size_t pos = lineEnd + 2;
  while (pos < headerBlock.size()) {
    size_t next = headerBlock.find("\r\n", pos);
    const std::string line =
        next == std::string::npos ? headerBlock.substr(pos) : headerBlock.substr(pos, next - pos);
    pos = next == std::string::npos ? headerBlock.size() : next + 2;
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string name = toLowerA(trimAscii(line.substr(0, colon)));
    const std::string val = trimAscii(line.substr(colon + 1));
    if (name == "location") {
      outLocation = asciiToWide(val);
    } else if (name == "content-length") {
      char* end = nullptr;
      const long long v = std::strtoll(val.c_str(), &end, 10);
      if (end && end != val.c_str() && v >= 0) out.contentLength = v;
    } else if (name == "content-range") {
      out.contentRange = asciiToWide(val);
    } else if (name == "content-type") {
      out.contentType = asciiToWide(val);
    } else if (name == "content-encoding") {
      out.contentEncoding = asciiToWide(val);
    } else if (name == "transfer-encoding") {
      if (toLowerA(val).find("chunked") != std::string::npos) out.chunked = true;
    }
  }
  return true;
}

bool streamChunkedBody(TlsSocket& tls, std::string& pending, int timeoutMs,
                       const std::atomic<bool>* cancel,
                       const std::function<bool(const char*, size_t, std::wstring& error)>& onChunk,
                       std::wstring& error) {
  auto ensureBytes = [&](size_t need) -> bool {
    char buf[16384];
    while (pending.size() < need) {
      const int n = tls.tlsReadSome(buf, sizeof(buf), timeoutMs, cancel);
      if (n <= 0) {
        error = tls.isCancelled(cancel) ? L"已取消" : L"下载中断（网络错误）";
        return false;
      }
      pending.append(buf, (size_t)n);
    }
    return true;
  };

  for (;;) {
    // Read chunk-size line terminated by \r\n.
    size_t crlf = pending.find("\r\n");
    while (crlf == std::string::npos) {
      char buf[4096];
      const int n = tls.tlsReadSome(buf, sizeof(buf), timeoutMs, cancel);
      if (n <= 0) {
        error = tls.isCancelled(cancel) ? L"已取消" : L"下载中断（网络错误）";
        return false;
      }
      pending.append(buf, (size_t)n);
      if (pending.size() > 65536) {
        error = L"服务器返回了无效的分块数据";
        return false;
      }
      crlf = pending.find("\r\n");
    }
    const std::string sizeLine = trimAscii(pending.substr(0, crlf));
    pending.erase(0, crlf + 2);
    char* end = nullptr;
    const unsigned long long chunkSize = std::strtoull(sizeLine.c_str(), &end, 16);
    if (!end || end == sizeLine.c_str()) {
      error = L"服务器返回了无效的分块长度";
      return false;
    }
    if (chunkSize == 0) return true;

    unsigned long long remain = chunkSize;
    while (remain > 0) {
      if (pending.empty()) {
        if (!ensureBytes(1)) return false;
      }
      const size_t take = (size_t)(std::min<unsigned long long>)(remain, pending.size());
      if (onChunk) {
        if (!onChunk(pending.data(), take, error)) return error.empty();
      }
      pending.erase(0, take);
      remain -= take;
    }
    if (!ensureBytes(2)) return false;
    if (pending[0] != '\r' || pending[1] != '\n') {
      error = L"服务器返回了损坏的分块数据";
      return false;
    }
    pending.erase(0, 2);
  }
}

}  // namespace

bool isGithubDirectHost(const std::wstring& host) {
  const std::wstring h = toLowerW(host);
  if (h == L"github.com" || h == L"api.github.com" || h == L"codeload.github.com" ||
      h == L"uploads.github.com") {
    return true;
  }
  const std::wstring suffix = L".githubusercontent.com";
  if (h.size() > suffix.size() && h.compare(h.size() - suffix.size(), suffix.size(), suffix) == 0) {
    return true;
  }
  return false;
}

bool isGithubDirectUrl(const std::wstring& url) {
  ParsedUrl u;
  return crackUrl(url, u) && u.secure && isGithubDirectHost(u.host);
}

bool DirectAbortGroup::registerSocket(std::uintptr_t sock) {
  if (sock == (std::uintptr_t)INVALID_SOCKET) return false;
  std::lock_guard<std::mutex> lock(mu_);
  if (aborted_) return false;
  sockets_.push_back(sock);
  return true;
}

bool DirectAbortGroup::unregisterSocket(std::uintptr_t sock) {
  if (sock == (std::uintptr_t)INVALID_SOCKET) return false;
  std::lock_guard<std::mutex> lock(mu_);
  auto it = std::find(sockets_.begin(), sockets_.end(), sock);
  if (it == sockets_.end()) return false;
  sockets_.erase(it);
  return true;
}

bool DirectAbortGroup::isAborted() {
  std::lock_guard<std::mutex> lock(mu_);
  return aborted_;
}

void DirectAbortGroup::abortAll() {
  std::vector<std::uintptr_t> toClose;
  {
    std::lock_guard<std::mutex> lock(mu_);
    aborted_ = true;
    toClose.swap(sockets_);
  }
  for (std::uintptr_t s : toClose) {
    closesocket((SOCKET)s);
  }
}

std::vector<std::string> resolveGithubHostIps(const std::wstring& host, int timeoutMs,
                                              const std::atomic<bool>* cancel) {
  const std::string key = toLowerA(wideToAscii(host));
  if (key.empty()) return {};

  {
    std::lock_guard<std::mutex> lock(gDnsCacheMutex);
    auto it = gDnsCache.find(key);
    if (it != gDnsCache.end() && Clock::now() < it->second.expires && !it->second.ips.empty()) {
      return it->second.ips;
    }
  }

  std::vector<std::string> ips;
  const std::wstring wKey = asciiToWide(key);
  // IP-literal DoH JSON endpoints (no DNS bootstrap needed, valid TLS certs for IP SANs).
  // AliDNS & DNSPod work reliably in mainland China; Cloudflare 1.1.1.1 serves overseas fallback.
  const std::pair<const wchar_t*, std::wstring> kDohServers[] = {
      {L"223.5.5.5", L"/resolve?name=" + wKey + L"&type=1"},
      {L"1.12.12.12", L"/resolve?name=" + wKey + L"&type=1"},
      {L"1.1.1.1", L"/dns-query?name=" + wKey + L"&type=A"},
  };
  for (const auto& srv : kDohServers) {
    if (cancel && cancel->load()) return {};
    if (queryDohEndpoint(srv.first, srv.second, timeoutMs, cancel, ips)) break;
  }

  // Fallback to system DNS if all DoH endpoints failed.
  if (ips.empty() && !(cancel && cancel->load())) {
    ensureWinsockInit();
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(key.c_str(), "443", &hints, &res) == 0 && res) {
      for (addrinfo* p = res; p; p = p->ai_next) {
        if (p->ai_family != AF_INET) continue;
        char buf[INET_ADDRSTRLEN]{};
        const auto* sin = reinterpret_cast<const sockaddr_in*>(p->ai_addr);
        if (inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) {
          const std::string ip(buf);
          if (std::find(ips.begin(), ips.end(), ip) == ips.end()) ips.push_back(ip);
        }
      }
      freeaddrinfo(res);
    }
  }

  if (!ips.empty()) {
    std::lock_guard<std::mutex> lock(gDnsCacheMutex);
    gDnsCache[key] = {ips, Clock::now() + std::chrono::minutes(5)};
  }
  return ips;
}

bool githubDirectGetStream(
    const std::wstring& initialUrl, const DirectRequestOptions& opt,
    const std::function<bool(const DirectResponseHeaders&, std::wstring& error)>& onHeaders,
    const std::function<bool(const char*, size_t, std::wstring& error)>& onChunk,
    std::wstring& error) {
  error.clear();
  std::wstring currentUrl = initialUrl;

  for (int hop = 0; hop < 6; ++hop) {
    if ((opt.cancel && opt.cancel->load()) || (opt.abortGroup && opt.abortGroup->isAborted())) {
      error = L"已取消";
      return false;
    }
    ParsedUrl u;
    if (!crackUrl(currentUrl, u) || !u.secure) {
      error = L"下载地址无效";
      return false;
    }

    const bool useNoSni = isGithubDirectHost(u.host);
    const std::vector<std::string> ips =
        resolveGithubHostIps(u.host, (std::min)(opt.connectTimeoutMs, 2500), opt.cancel);
    if (ips.empty()) {
      error = (opt.cancel && opt.cancel->load()) ? L"已取消" : L"无法解析 GitHub 服务器地址";
      return false;
    }

    TlsSocket tls;
    tls.abortGroup = opt.abortGroup;
    bool connected = false;
    const size_t maxTries = (std::min<size_t>)(ips.size(), 3);
    for (size_t i = 0; i < maxTries; ++i) {
      if ((opt.cancel && opt.cancel->load()) || (opt.abortGroup && opt.abortGroup->isAborted())) {
        error = L"已取消";
        return false;
      }
      tls.close();
      if (tls.connectTcp(ips[i], u.port, opt.connectTimeoutMs, opt.cancel) &&
          tls.handshakeNoSni(u.host, useNoSni, opt.connectTimeoutMs, opt.cancel)) {
        connected = true;
        break;
      }
    }
    if (!connected) {
      error = tls.isCancelled(opt.cancel) ? L"已取消" : L"直连 GitHub 握手失败";
      return false;
    }

    std::string req;
    req.reserve(512);
    req += "GET " + wideToAscii(u.path) + " HTTP/1.1\r\n";
    req += "Host: " + wideToAscii(u.host) + "\r\n";
    req += "User-Agent: Snap2Excel-PP/1.0\r\n";
    req += "Accept: */*\r\n";
    req += "Accept-Encoding: identity\r\n";
    if (opt.noCache) {
      req += "Cache-Control: no-cache\r\nPragma: no-cache\r\n";
    }
    if (!opt.rangeHeader.empty()) {
      req += wideToAscii(opt.rangeHeader);
      if (req.size() < 2 || req[req.size() - 2] != '\r' || req[req.size() - 1] != '\n') {
        req += "\r\n";
      }
    }
    req += "Connection: close\r\n\r\n";

    if (!tls.tlsWriteAll(req.data(), req.size(), opt.ioTimeoutMs, opt.cancel)) {
      error = tls.isCancelled(opt.cancel) ? L"已取消" : L"发送直连请求失败";
      return false;
    }

    // Read response header block up to \r\n\r\n.
    std::string pending;
    size_t hdrEnd = std::string::npos;
    char buf[16384];
    while (hdrEnd == std::string::npos) {
      const int n = tls.tlsReadSome(buf, sizeof(buf), opt.ioTimeoutMs, opt.cancel);
      if (n <= 0) {
        error = tls.isCancelled(opt.cancel) ? L"已取消" : L"接收直连响应失败";
        return false;
      }
      pending.append(buf, (size_t)n);
      hdrEnd = pending.find("\r\n\r\n");
      if (hdrEnd == std::string::npos && pending.size() > 65536) {
        error = L"服务器响应头过大";
        return false;
      }
    }

    const std::string headerBlock = pending.substr(0, hdrEnd);
    pending.erase(0, hdrEnd + 4);

    DirectResponseHeaders hdrs;
    std::wstring location;
    if (!parseHttpHeaders(headerBlock, hdrs, location)) {
      error = L"服务器响应格式无效";
      return false;
    }

    if ((hdrs.status == 301 || hdrs.status == 302 || hdrs.status == 303 || hdrs.status == 307 ||
         hdrs.status == 308) &&
        !location.empty()) {
      std::wstring nextUrl;
      if (resolveRedirect(currentUrl, location, nextUrl)) {
        currentUrl = std::move(nextUrl);
        continue;
      }
    }

    if (onHeaders) {
      if (!onHeaders(hdrs, error)) return false;
    }

    if (hdrs.chunked) {
      return streamChunkedBody(tls, pending, opt.ioTimeoutMs, opt.cancel, onChunk, error);
    }

    // Stream fixed Content-Length or close-delimited body.
    long long received = 0;
    if (!pending.empty()) {
      size_t take = pending.size();
      if (hdrs.contentLength >= 0 && (long long)take > hdrs.contentLength) {
        take = (size_t)hdrs.contentLength;
      }
      if (take > 0 && onChunk) {
        if (!onChunk(pending.data(), take, error)) return error.empty();
      }
      received += (long long)take;
      pending.clear();
    }

    while (hdrs.contentLength < 0 || received < hdrs.contentLength) {
      const int n = tls.tlsReadSome(buf, sizeof(buf), opt.ioTimeoutMs, opt.cancel);
      if (n < 0) {
        error = tls.isCancelled(opt.cancel) ? L"已取消" : L"下载中断（网络错误）";
        return false;
      }
      if (n == 0) break;
      size_t take = (size_t)n;
      if (hdrs.contentLength >= 0 && received + (long long)take > hdrs.contentLength) {
        take = (size_t)(hdrs.contentLength - received);
      }
      if (take > 0 && onChunk) {
        if (!onChunk(buf, take, error)) return error.empty();
      }
      received += (long long)take;
    }

    if (hdrs.contentLength >= 0 && received < hdrs.contentLength) {
      error = L"下载数据不完整";
      return false;
    }
    return true;
  }

  error = L"重定向次数过多";
  return false;
}

}  // namespace tr
