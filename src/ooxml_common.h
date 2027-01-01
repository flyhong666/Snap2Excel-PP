#pragma once
// Neutral OOXML packaging & table cell primitives shared by both:
//   - Excel (.xlsx) spreadsheet export (src/xlsx.h)
//   - Word (.docx) document export (src/doc_docx.h, third_party/minidocx)
// Keeps .xlsx and .docx modules decoupled from each other.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "win_path.h"

namespace tr {

// Merge information for one grid cell. A cell is either the anchor of a merge
// (anchorRow < 0) or hidden underneath one (anchorRow/anchorCol point at the anchor).
struct CellSpan {
  int rowspan = 1;
  int colspan = 1;
  int anchorRow = -1;
  int anchorCol = -1;
};

// Optional per-cell horizontal alignment override for table editing & export.
// Default (0) preserves existing behavior (Golden Test bit-compatible).
enum class CellAlign : uint8_t {
  Default = 0,
  Left = 1,
  Center = 2,
  Right = 3,
};

// Optional per-cell visual styling sampled from the source image (background fill,
// font color, bold emphasis, per-edge borders, and diagonal slash headers).
// Default-constructed values preserve legacy/Golden styling cleanly.
struct CellVisualStyle {
  uint32_t fillRgb = 0;       // 0xRRGGBB background fill (valid when hasFill)
  uint32_t fontRgb = 0;       // 0xRRGGBB foreground ink color (valid when hasFontColor)
  uint8_t borderMask = 0x0F;  // bit0=top, bit1=right, bit2=bottom, bit3=left, bit4=diagDown, bit5=diagUp
  int8_t fontSizePt = 0;      // 0 = default (11pt)
  bool hasFill = false;
  bool hasFontColor = false;
  bool bold = false;
  bool hasExplicitBorders = false;  // true => honor borderMask instead of default 4-side box
};

// Normalized [0..1] bounding box of a recognized table cell on its source image.
struct CellNormRect {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  bool valid() const { return x1 > x0 && y1 > y0; }
};

namespace ooxml {

inline uint32_t crc32(const void* data, size_t len) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      table[i] = c;
    }
    init = true;
  }
  uint32_t crc = 0xFFFFFFFFu;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

inline void put16(std::string& s, uint16_t v) {
  s.push_back(static_cast<char>(v & 0xFF));
  s.push_back(static_cast<char>((v >> 8) & 0xFF));
}

inline void put32(std::string& s, uint32_t v) {
  for (int i = 0; i < 4; ++i) s.push_back(static_cast<char>((v >> (8 * i)) & 0xFF));
}

struct ZipEntry {
  std::string name;
  std::string data;
  uint32_t crc = 0;
  uint32_t offset = 0;
};

// Decodes one UTF-8 sequence starting at `in[i]` (>= 0x80). Returns true and advances `i`
// only when the sequence is well-formed UTF-8 AND a legal XML 1.0 Unicode scalar value.
inline bool consumeValidXmlUtf8(const std::string& in, size_t& i, std::string& out) {
  const unsigned char c0 = static_cast<unsigned char>(in[i]);
  int len = 0;
  uint32_t cp = 0;
  uint32_t minCp = 0;
  if ((c0 & 0xE0) == 0xC0) {
    len = 2;
    cp = c0 & 0x1Fu;
    minCp = 0x80u;
  } else if ((c0 & 0xF0) == 0xE0) {
    len = 3;
    cp = c0 & 0x0Fu;
    minCp = 0x800u;
  } else if ((c0 & 0xF8) == 0xF0) {
    len = 4;
    cp = c0 & 0x07u;
    minCp = 0x10000u;
  } else {
    ++i;
    return false;
  }
  if (i + static_cast<size_t>(len) > in.size()) {
    i = in.size();
    return false;
  }
  for (int k = 1; k < len; ++k) {
    const unsigned char ck = static_cast<unsigned char>(in[i + static_cast<size_t>(k)]);
    if ((ck & 0xC0) != 0x80) {
      ++i;
      return false;
    }
    cp = (cp << 6) | (ck & 0x3Fu);
  }
  const bool validXmlCp =
      (cp >= minCp) &&
      ((cp <= 0xD7FFu) || (cp >= 0xE000u && cp <= 0xFFFDu) || (cp >= 0x10000u && cp <= 0x10FFFFu));
  if (validXmlCp) {
    out.append(in, i, static_cast<size_t>(len));
  }
  i += static_cast<size_t>(len);
  return validXmlCp;
}

// Sanitizes raw UTF-8 text before passing to DOM serializers (e.g. pugixml / minidocx):
// converts vertical tab (0x0B, Word soft line break) and form feed (0x0C) to '\n', and
// strips all illegal XML 1.0 control bytes and malformed UTF-8 sequences.
inline std::string sanitizeXmlText(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  size_t i = 0;
  while (i < in.size()) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    if (c == '\t' || c == '\n' || c == '\r') {
      out.push_back(static_cast<char>(c));
      ++i;
    } else if (c == 0x0B || c == 0x0C) {
      out.push_back('\n');
      ++i;
    } else if (c < 0x20) {
      ++i;
    } else if (c < 0x80) {
      out.push_back(static_cast<char>(c));
      ++i;
    } else {
      consumeValidXmlUtf8(in, i, out);
    }
  }
  return out;
}

// UTF-8 -> XML-escaped text (also strips characters outside the XML 1.0 range).
inline std::string xmlEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 16);
  size_t i = 0;
  while (i < in.size()) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    if (c == '&') { out += "&amp;"; ++i; }
    else if (c == '<') { out += "&lt;"; ++i; }
    else if (c == '>') { out += "&gt;"; ++i; }
    else if (c == '"') { out += "&quot;"; ++i; }
    else if (c == '\'') { out += "&apos;"; ++i; }
    else if (c == '\n' || c == 0x0B) { out += "&#10;"; ++i; }
    else if (c < 0x20) { ++i; }
    else if (c < 0x80) { out.push_back(static_cast<char>(c)); ++i; }
    else { consumeValidXmlUtf8(in, i, out); }
  }
  return out;
}

// 0-based column index -> Excel column letters (A, B, ..., Z, AA, ...).
inline std::string colName(int col0) {
  std::string s;
  int n = col0;
  while (true) {
    s.insert(s.begin(), static_cast<char>('A' + n % 26));
    n = n / 26 - 1;
    if (n < 0) break;
  }
  return s;
}

// Serializes a complete ZIP package into a byte string (store method, zero dependencies).
inline std::string buildZipBytes(std::vector<ZipEntry>& entries) {
  std::string out;
  for (auto& e : entries) {
    e.crc = crc32(e.data.data(), e.data.size());
    e.offset = static_cast<uint32_t>(out.size());
    put32(out, 0x04034b50u);
    put16(out, 20);      // version needed
    put16(out, 0x0800);  // flags: UTF-8 names
    put16(out, 0);       // method: store
    put16(out, 0);       // mod time
    put16(out, 0x21);    // mod date (1980-01-01)
    put32(out, e.crc);
    put32(out, static_cast<uint32_t>(e.data.size()));
    put32(out, static_cast<uint32_t>(e.data.size()));
    put16(out, static_cast<uint16_t>(e.name.size()));
    put16(out, 0);
    out += e.name;
    out += e.data;
  }
  const uint32_t centralStart = static_cast<uint32_t>(out.size());
  for (const auto& e : entries) {
    put32(out, 0x02014b50u);
    put16(out, 20);
    put16(out, 20);
    put16(out, 0x0800);
    put16(out, 0);
    put16(out, 0);
    put16(out, 0x21);
    put32(out, e.crc);
    put32(out, static_cast<uint32_t>(e.data.size()));
    put32(out, static_cast<uint32_t>(e.data.size()));
    put16(out, static_cast<uint16_t>(e.name.size()));
    put16(out, 0);
    put16(out, 0);
    put16(out, 0);
    put16(out, 0);
    put32(out, 0);
    put32(out, e.offset);
    out += e.name;
  }
  const uint32_t centralSize = static_cast<uint32_t>(out.size()) - centralStart;
  put32(out, 0x06054b50u);
  put16(out, 0);
  put16(out, 0);
  put16(out, static_cast<uint16_t>(entries.size()));
  put16(out, static_cast<uint16_t>(entries.size()));
  put32(out, centralSize);
  put32(out, centralStart);
  put16(out, 0);
  return out;
}

inline void writeZipFile(const std::string& path, std::vector<ZipEntry>& entries) {
  const std::string out = buildZipBytes(entries);
  std::wstring why;
  if (!writeFileBytes(path, out.data(), out.size(), &why)) {
    throw std::runtime_error("无法写入文件：" + path + "（" +
                             narrowUtf8(why.empty() ? L"未知原因" : why) + "）");
  }
}

}  // namespace ooxml
}  // namespace tr
