#pragma once
// Minimal, dependency-free XLSX writer.
//
// Produces a valid OOXML workbook with one worksheet, all cells written as inline strings
// (matching how paddlex's tablepyxl path materialises every cell as a string). ZIP entries are
// stored (method 0) so no compression library is needed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cwctype>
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
namespace xlsx_detail {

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
  const uint8_t* p = (const uint8_t*)data;
  for (size_t i = 0; i < len; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

inline void put16(std::string& s, uint16_t v) {
  s.push_back((char)(v & 0xFF));
  s.push_back((char)((v >> 8) & 0xFF));
}
inline void put32(std::string& s, uint32_t v) {
  for (int i = 0; i < 4; ++i) s.push_back((char)((v >> (8 * i)) & 0xFF));
}

struct ZipEntry {
  std::string name;
  std::string data;
  uint32_t crc = 0;
  uint32_t offset = 0;
};

// UTF-8 -> XML-escaped text (also escapes characters outside the XML 1.0 range).
inline std::string xmlEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 16);
  size_t i = 0;
  while (i < in.size()) {
    unsigned char c = in[i];
    if (c == '&') { out += "&amp;"; i++; }
    else if (c == '<') { out += "&lt;"; i++; }
    else if (c == '>') { out += "&gt;"; i++; }
    else if (c == '"') { out += "&quot;"; i++; }
    else if (c == '\'') { out += "&apos;"; i++; }
    // A line break inside a cell (OCR text spanning two lines) must survive as a
    // character reference: a raw newline in element content is normalised away.
    else if (c == '\n') { out += "&#10;"; i++; }
    else if (c < 0x20) { i++; }  // strip control chars
    else if (c < 0x80) { out.push_back((char)c); i++; }
    else {
      // Copy a full UTF-8 sequence.
      int len = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
      if (i + len > in.size()) break;
      out.append(in, i, len);
      i += len;
    }
  }
  return out;
}

inline std::string colName(int col0) {  // 0-based -> A, B, ... AA
  std::string s;
  int n = col0;
  while (true) {
    s.insert(s.begin(), (char)('A' + n % 26));
    n = n / 26 - 1;
    if (n < 0) break;
  }
  return s;
}

// Approximate display width in Excel character units (11pt Calibri / CJK).
inline double measureLineWidth(const std::string& s, size_t start, size_t end,
                               bool bold = false) {
  double w = 0.0;
  for (size_t i = start; i < end;) {
    unsigned char c = s[i];
    if (c < 0x20) {
      ++i;
    } else if (c < 0x80) {
      if (c == 'W' || c == 'M')
        w += 1.25;
      else if ((c >= 'A' && c <= 'Z') || c == '%' || c == '@' || c == '#' || c == '&')
        w += 1.12;
      else if (c == 'i' || c == 'l' || c == 'I' || c == '.' || c == ',' || c == ':' ||
               c == ';' || c == '!' || c == '|' || c == '\'' || c == ' ' || c == '(' ||
               c == ')' || c == '[' || c == ']')
        w += 0.72;
      else
        w += 1.0;
      ++i;
    } else {
      int len = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
      w += (len == 2) ? 1.15 : 2.25;
      i += (size_t)len;
    }
  }
  return bold ? (w * 1.08) : w;
}

inline double maxLineWidth(const std::string& s, bool bold = false) {
  double best = 0.0;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t nl = s.find('\n', pos);
    size_t end = (nl == std::string::npos) ? s.size() : nl;
    best = std::max(best, measureLineWidth(s, pos, end, bold));
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  return best;
}

inline int displayWidth(const std::string& s) {
  return (int)std::ceil(maxLineWidth(s, false));
}

// Visual line count when `s` is wrapped inside a cell spanning `colWidthUnits` Excel chars.
inline int countWrappedLines(const std::string& s, double colWidthUnits, bool bold = false) {
  if (s.empty()) return 1;
  const double usableW = std::max(4.0, colWidthUnits - 2.5);
  int lines = 0;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t nl = s.find('\n', pos);
    size_t end = (nl == std::string::npos) ? s.size() : nl;
    double lw = measureLineWidth(s, pos, end, bold);
    lines += (lw <= 0.0) ? 1 : std::max(1, (int)std::ceil(lw / usableW));
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  return std::max(1, lines);
}

inline bool cellNeedsWrap(const std::string& s, double colWidthUnits, bool bold = false) {
  return s.find('\n') != std::string::npos || countWrappedLines(s, colWidthUnits, bold) > 1;
}

inline std::string fmtMetric(double v) {
  double r = std::round(v * 2.0) / 2.0;
  char buf[32];
  if (std::abs(r - std::round(r)) < 0.01)
    std::snprintf(buf, sizeof(buf), "%.0f", r);
  else
    std::snprintf(buf, sizeof(buf), "%.1f", r);
  return buf;
}

}  // namespace xlsx_detail

// Sheet geometry in Excel's own units. Empty vectors mean "derive from the text".
struct SheetLayout {
  std::vector<double> colWidth;   // Excel character widths
  std::vector<double> rowHeight;  // points

  static SheetLayout fromPixels(const std::vector<double>& colPx,
                                const std::vector<double>& rowPx) {
    SheetLayout l;
    for (double px : colPx)
      l.colWidth.push_back(std::clamp(std::round(px / 7.0), 4.0, 80.0));
    for (double px : rowPx)
      l.rowHeight.push_back(std::clamp(std::round(px * 0.75), 12.0, 240.0));
    return l;
  }

  // Content-aware auto-fit: sizes columns from text (respecting colspan merges and a
  // readable max width), then sizes rows from wrapped line count (respecting rowspan merges).
  // Content- and geometry-aware auto-fit: preserves original image column/row
  // proportions when `colPx`/`rowPx` are available while guaranteeing short labels fit
  // on one line and wrapped paragraphs never clip.
  static SheetLayout autoFit(const std::vector<std::vector<std::string>>& rows,
                             const std::vector<std::vector<CellSpan>>* spans = nullptr,
                             bool boldHeader = false,
                             const std::vector<double>* colPx = nullptr,
                             const std::vector<double>* rowPx = nullptr) {
    constexpr double kMinColW = 8.0;
    constexpr double kMaxColW = 48.0;
    constexpr double kMaxGeomColW = 56.0;
    constexpr double kMergedMaxColW = 24.0;
    constexpr double kShortLabelCap = 18.0;
    constexpr double kColPad = 3.0;
    constexpr double kMinRowH = 22.0;
    constexpr double kMaxRowH = 409.0;
    constexpr double kMaxGeomRowH = 120.0;
    constexpr double kLineH = 16.5;
    constexpr double kRowPad = 8.0;

    SheetLayout out;
    int maxCols = 0;
    for (const auto& r : rows) maxCols = std::max(maxCols, (int)r.size());
    if (rows.empty() || maxCols == 0) return out;

    auto spanAt = [&](size_t r, size_t c) -> CellSpan {
      if (!spans || r >= spans->size() || c >= (*spans)[r].size()) return {};
      return (*spans)[r][c];
    };

    // Pass 1: unmerged (colspan == 1) cells determine base text widths.
    std::vector<double> textColW((size_t)maxCols, 0.0);
    for (size_t r = 0; r < rows.size(); ++r) {
      const bool bold = boldHeader && r == 0;
      for (size_t c = 0; c < rows[r].size(); ++c) {
        if (rows[r][c].empty()) continue;
        CellSpan sp = spanAt(r, c);
        if (sp.anchorRow >= 0 || sp.colspan > 1) continue;
        double need = xlsx_detail::maxLineWidth(rows[r][c], bold) + kColPad;
        textColW[c] = std::max(textColW[c], std::clamp(need, kMinColW, kMaxColW));
      }
    }

    bool useGeomCols = colPx && (int)colPx->size() == maxCols;
    double totalColPx = 0.0;
    if (useGeomCols) {
      for (double px : *colPx) {
        if (px <= 0.0) {
          useGeomCols = false;
          break;
        }
        totalColPx += px;
      }
    }

    out.colWidth.assign((size_t)maxCols, kMinColW);
    if (useGeomCols && totalColPx > 0.0) {
      std::vector<double> ratios;
      ratios.reserve((size_t)maxCols);
      double sumBase = 0.0;
      for (int c = 0; c < maxCols; ++c) {
        double bw = textColW[(size_t)c] > 0.0 ? textColW[(size_t)c] : kMinColW;
        sumBase += bw;
        if (textColW[(size_t)c] > 0.0) ratios.push_back((*colPx)[(size_t)c] / textColW[(size_t)c]);
      }
      double pxPerChar = 7.5;
      if (!ratios.empty()) {
        std::sort(ratios.begin(), ratios.end());
        pxPerChar = ratios[ratios.size() / 2];
      } else {
        pxPerChar = totalColPx / std::clamp(sumBase, 40.0, 120.0);
      }
      pxPerChar = std::max(2.0, pxPerChar);
      for (int c = 0; c < maxCols; ++c) {
        double geomW = std::clamp((*colPx)[(size_t)c] / pxPerChar, kMinColW, kMaxGeomColW);
        double shortNeed = std::min(textColW[(size_t)c], kShortLabelCap);
        out.colWidth[(size_t)c] = std::max(geomW, shortNeed);
      }
    } else {
      for (int c = 0; c < maxCols; ++c) {
        out.colWidth[(size_t)c] = std::max(kMinColW, textColW[(size_t)c]);
      }
    }

    // Pass 2: horizontally merged cells gently widen spanned columns for short values
    // (capped at kMergedMaxColW per column so long paragraphs wrap instead of stretching).
    for (size_t r = 0; r < rows.size(); ++r) {
      const bool bold = boldHeader && r == 0;
      for (size_t c = 0; c < rows[r].size(); ++c) {
        if (rows[r][c].empty()) continue;
        CellSpan sp = spanAt(r, c);
        if (sp.anchorRow >= 0 || sp.colspan <= 1) continue;
        int cEnd = std::min(maxCols, (int)c + sp.colspan);
        if (cEnd - (int)c <= 1) continue;
        double need = xlsx_detail::maxLineWidth(rows[r][c], bold) + kColPad;
        if (need > 40.0) continue;  // long merged paragraphs should wrap cleanly
        double sumW = 0.0;
        for (int cc = (int)c; cc < cEnd; ++cc) sumW += out.colWidth[(size_t)cc];
        double deficit = need - sumW;
        while (deficit > 0.25) {
          int growable = 0;
          for (int cc = (int)c; cc < cEnd; ++cc) {
            if (out.colWidth[(size_t)cc] < kMergedMaxColW - 0.01) ++growable;
          }
          if (growable == 0) break;
          double share = deficit / (double)growable;
          double added = 0.0;
          for (int cc = (int)c; cc < cEnd; ++cc) {
            double room = kMergedMaxColW - out.colWidth[(size_t)cc];
            if (room <= 0.01) continue;
            double delta = std::min(room, share);
            out.colWidth[(size_t)cc] += delta;
            added += delta;
          }
          if (added <= 0.01) break;
          deficit -= added;
        }
      }
    }
    for (double& w : out.colWidth) w = std::round(w * 2.0) / 2.0;

    // Pass 3: row heights from wrapped line counts (single-row first, then rowspan merges).
    out.rowHeight.assign(rows.size(), kMinRowH);
    for (size_t r = 0; r < rows.size(); ++r) {
      const bool bold = boldHeader && r == 0;
      for (size_t c = 0; c < rows[r].size(); ++c) {
        if (rows[r][c].empty()) continue;
        CellSpan sp = spanAt(r, c);
        if (sp.anchorRow >= 0 || sp.rowspan > 1) continue;
        int cEnd = std::min(maxCols, (int)c + std::max(1, sp.colspan));
        double spanW = 0.0;
        for (int cc = (int)c; cc < cEnd; ++cc) spanW += out.colWidth[(size_t)cc];
        int lines = xlsx_detail::countWrappedLines(rows[r][c], spanW, bold);
        double needH = std::clamp(lines * kLineH + kRowPad, kMinRowH, kMaxRowH);
        out.rowHeight[r] = std::max(out.rowHeight[r], needH);
      }
    }
    for (size_t r = 0; r < rows.size(); ++r) {
      const bool bold = boldHeader && r == 0;
      for (size_t c = 0; c < rows[r].size(); ++c) {
        if (rows[r][c].empty()) continue;
        CellSpan sp = spanAt(r, c);
        if (sp.anchorRow >= 0 || sp.rowspan <= 1) continue;
        int cEnd = std::min(maxCols, (int)c + std::max(1, sp.colspan));
        int rEnd = std::min((int)rows.size(), (int)r + sp.rowspan);
        if (rEnd - (int)r <= 1) continue;
        double spanW = 0.0;
        for (int cc = (int)c; cc < cEnd; ++cc) spanW += out.colWidth[(size_t)cc];
        int lines = xlsx_detail::countWrappedLines(rows[r][c], spanW, bold);
        double needH = lines * kLineH + kRowPad;
        double spanH = 0.0;
        for (int rr = (int)r; rr < rEnd; ++rr) spanH += out.rowHeight[(size_t)rr];
        if (needH > spanH) {
          double extra = (needH - spanH) / (double)(rEnd - (int)r);
          for (int rr = (int)r; rr < rEnd; ++rr)
            out.rowHeight[(size_t)rr] = std::min(kMaxRowH, out.rowHeight[(size_t)rr] + extra);
        }
      }
    }

    // Pass 4: preserve proportional tall rows from original image geometry (e.g. signature boxes)
    // as a minimum floor so form rows keep their visual spacing.
    if (rowPx && rowPx->size() == rows.size()) {
      std::vector<double> posRows;
      posRows.reserve(rowPx->size());
      for (double px : *rowPx) {
        if (px > 0.0) posRows.push_back(px);
      }
      if (posRows.size() == rows.size()) {
        std::sort(posRows.begin(), posRows.end());
        const double baseRowPx = std::max(8.0, posRows[posRows.size() / 4]);
        for (size_t r = 0; r < rows.size(); ++r) {
          double geomH = std::clamp(((*rowPx)[r] / baseRowPx) * 24.0, kMinRowH, kMaxGeomRowH);
          out.rowHeight[r] = std::max(out.rowHeight[r], geomH);
        }
      }
    }
    for (double& h : out.rowHeight) h = std::round(h * 2.0) / 2.0;
    return out;
  }
};

// Optional formatting upgrades for user-facing exports. Defaults stay false so
// Golden Test cell-by-cell string comparison remains bit-compatible.
struct XlsxOptions {
  bool smartTypes = false;   // write numbers/percentages/amounts as native numeric cells
  bool visualStyle = false;  // thin borders, shaded bold header row, alignment & wrapping
};
// One worksheet for the multi-sheet writer. Pointers must outlive the call.
struct SheetSpec {
  std::string name;
  const std::vector<std::vector<std::string>>* rows = nullptr;
  const std::vector<std::vector<CellSpan>>* spans = nullptr;
  const SheetLayout* layout = nullptr;
  const std::vector<std::vector<CellAlign>>* aligns = nullptr;
};

namespace xlsx_detail {

struct ParsedNumber {
  bool ok = false;
  double value = 0.0;
  bool isPercent = false;
  bool hasCommaOrCurrency = false;
};

// Recognizes plain integers, decimals, percentages, and comma/currency amounts while
// keeping leading-zero codes (e.g. "00123") and >=12-digit IDs as text.
inline ParsedNumber tryParseExcelNumber(const std::string& raw) {
  ParsedNumber out;
  size_t b = 0, e = raw.size();
  while (b < e && (raw[b] == ' ' || raw[b] == '\t')) ++b;
  while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t')) --e;
  if (b >= e) return out;

  std::string s = raw.substr(b, e - b);
  if (s.rfind("¥", 0) == 0) {
    s.erase(0, 2);
    out.hasCommaOrCurrency = true;
  } else if (s.rfind("￥", 0) == 0) {
    s.erase(0, 3);
    out.hasCommaOrCurrency = true;
  } else if (!s.empty() && s[0] == '$') {
    s.erase(0, 1);
    out.hasCommaOrCurrency = true;
  }
  while (!s.empty() && s[0] == ' ') s.erase(0, 1);
  if (s.empty()) return out;

  if (s.back() == '%') {
    out.isPercent = true;
    s.pop_back();
    while (!s.empty() && s.back() == ' ') s.pop_back();
  }
  if (s.empty()) return out;

  std::string clean;
  clean.reserve(s.size());
  int intDigits = 0;
  bool seenDot = false;
  size_t startIdx = (s[0] == '+' || s[0] == '-') ? 1 : 0;
  if (startIdx == 1) clean.push_back(s[0]);
  if (startIdx >= s.size()) return out;

  // Reject leading-zero codes like "00123" (allow "0" or "0.xxx").
  if (s[startIdx] == '0' && startIdx + 1 < s.size() && s[startIdx + 1] != '.') return out;

  for (size_t i = startIdx; i < s.size(); ++i) {
    const char ch = s[i];
    if (ch >= '0' && ch <= '9') {
      clean.push_back(ch);
      if (!seenDot) ++intDigits;
    } else if (ch == '.') {
      if (seenDot) return out;
      seenDot = true;
      clean.push_back(ch);
    } else if (ch == ',' && !seenDot) {
      out.hasCommaOrCurrency = true;
    } else {
      return out;
    }
  }
  if (intDigits == 0 && !seenDot) return out;
  if (intDigits >= 12) return out;  // preserve IDs/phone/account numbers as text

  char* endPtr = nullptr;
  double v = std::strtod(clean.c_str(), &endPtr);
  if (!endPtr || *endPtr != '\0' || !std::isfinite(v)) return out;
  if (out.isPercent) v /= 100.0;
  out.ok = true;
  out.value = v;
  return out;
}

inline std::string buildStylesXml() {
  return "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
         "<styleSheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">"
         "<fonts count=\"2\">"
         "<font><sz val=\"11\"/><name val=\"Calibri\"/></font>"
         "<font><b/><sz val=\"11\"/><name val=\"Calibri\"/></font>"
         "</fonts>"
         "<fills count=\"3\">"
         "<fill><patternFill patternType=\"none\"/></fill>"
         "<fill><patternFill patternType=\"gray125\"/></fill>"
         "<fill><patternFill patternType=\"solid\"><fgColor rgb=\"FFEDF2F7\"/></patternFill></fill>"
         "</fills>"
         "<borders count=\"2\">"
         "<border><left/><right/><top/><bottom/><diagonal/></border>"
         "<border>"
         "<left style=\"thin\"><color rgb=\"FF000000\"/></left>"
         "<right style=\"thin\"><color rgb=\"FF000000\"/></right>"
         "<top style=\"thin\"><color rgb=\"FF000000\"/></top>"
         "<bottom style=\"thin\"><color rgb=\"FF000000\"/></bottom>"
         "<diagonal/></border>"
         "</borders>"
         "<cellXfs count=\"21\">"
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\"/>"
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\" xfId=\"0\" applyAlignment=\"1\">"
         "<alignment wrapText=\"1\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment wrapText=\"1\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"0\" fontId=\"1\" fillId=\"2\" borderId=\"1\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\" wrapText=\"1\"/></xf>"
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"right\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"10\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"right\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"4\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"right\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"0\" fontId=\"1\" fillId=\"2\" borderId=\"1\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"10\" fontId=\"1\" fillId=\"2\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyFont=\"1\" applyFill=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"4\" fontId=\"1\" fillId=\"2\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyFont=\"1\" applyFill=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\"/></xf>"
         // 10..12: explicit text alignment (left / center / right) for data cells
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"left\" vertical=\"center\" wrapText=\"1\"/></xf>"
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\" wrapText=\"1\"/></xf>"
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"right\" vertical=\"center\" wrapText=\"1\"/></xf>"
         // 13..14: explicit text alignment (left / right) for styled header cells (center is 3)
         "<xf numFmtId=\"0\" fontId=\"1\" fillId=\"2\" borderId=\"1\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"left\" vertical=\"center\" wrapText=\"1\"/></xf>"
         "<xf numFmtId=\"0\" fontId=\"1\" fillId=\"2\" borderId=\"1\" xfId=\"0\" applyFont=\"1\" applyFill=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"right\" vertical=\"center\" wrapText=\"1\"/></xf>"
         // 15..17: numeric data cells centered (general / percent / comma)
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"10\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"4\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"center\" vertical=\"center\"/></xf>"
         // 18..20: numeric data cells left-aligned (general / percent / comma)
         "<xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"left\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"10\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"left\" vertical=\"center\"/></xf>"
         "<xf numFmtId=\"4\" fontId=\"0\" fillId=\"0\" borderId=\"1\" xfId=\"0\" applyNumberFormat=\"1\" applyBorder=\"1\" applyAlignment=\"1\">"
         "<alignment horizontal=\"left\" vertical=\"center\"/></xf>"
         "</cellXfs>"
         "</styleSheet>";
}

// Builds the <worksheet> XML for one table (shared by the single- and multi-sheet writers).
inline std::string buildWorksheetXml(const std::vector<std::vector<std::string>>& rows,
                                     const std::vector<std::vector<CellSpan>>* spans,
                                     const SheetLayout* layout,
                                     const XlsxOptions& opt = XlsxOptions{},
                                     const std::vector<std::vector<CellAlign>>* aligns = nullptr) {
  int maxCols = 0;
  for (const auto& row : rows) maxCols = std::max(maxCols, (int)row.size());

  auto spanAt = [&](size_t r, size_t c) -> CellSpan {
    if (!spans || r >= spans->size() || c >= (*spans)[r].size()) return {};
    return (*spans)[r][c];
  };
  auto isCovered = [&](size_t r, size_t c) { return spanAt(r, c).anchorRow >= 0; };

  const bool hasLayout = layout && layout->colWidth.size() >= (size_t)maxCols &&
                         layout->rowHeight.size() >= rows.size();
  SheetLayout computed;
  if (!hasLayout) computed = SheetLayout::autoFit(rows, spans, opt.visualStyle);
  const SheetLayout& eff = hasLayout ? *layout : computed;

  std::string sheet;
  sheet += "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
  sheet += "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">";
  sheet += "<dimension ref=\"A1:" + colName(std::max(0, maxCols - 1)) +
           std::to_string(std::max<size_t>(1, rows.size())) + "\"/>";
  if (maxCols > 0) {
    sheet += "<cols>";
    for (int c = 0; c < maxCols; ++c) {
      double w = std::clamp(eff.colWidth[(size_t)c], 4.0, 255.0);
      sheet += "<col min=\"" + std::to_string(c + 1) + "\" max=\"" + std::to_string(c + 1) +
               "\" width=\"" + fmtMetric(w) + "\" bestFit=\"1\" customWidth=\"1\"/>";
    }
    sheet += "</cols>";
  }
  sheet += "<sheetData>";
  for (size_t r = 0; r < rows.size(); ++r) {
    sheet += "<row r=\"" + std::to_string(r + 1) + "\"";
    if (r < eff.rowHeight.size()) {
      double h = std::clamp(eff.rowHeight[r], 12.0, 409.0);
      sheet += " ht=\"" + fmtMetric(h) + "\" customHeight=\"1\"";
    }
    sheet += ">";
    for (size_t c = 0; c < (size_t)maxCols; ++c) {
      CellAlign align = CellAlign::Default;
      if (aligns && r < aligns->size() && c < (*aligns)[r].size()) {
        align = (*aligns)[r][c];
      }
      const bool isHeader = (opt.visualStyle && r == 0);
      int baseSt = opt.visualStyle ? (isHeader ? 3 : 2) : 1;
      if (align != CellAlign::Default) {
        if (isHeader) {
          baseSt = (align == CellAlign::Left) ? 13 : (align == CellAlign::Right ? 14 : 3);
        } else {
          baseSt = (align == CellAlign::Left) ? 10 : (align == CellAlign::Center ? 11 : 12);
        }
      }
      const std::string ref = colName((int)c) + std::to_string(r + 1);
      if (isCovered(r, c) || c >= rows[r].size() || rows[r][c].empty()) {
        sheet += "<c r=\"" + ref + "\" s=\"" + std::to_string(baseSt) + "\"/>";
        continue;
      }
      if (opt.smartTypes) {
        const ParsedNumber pn = tryParseExcelNumber(rows[r][c]);
        if (pn.ok) {
          int baseNumSt = isHeader ? 7 : 4;
          if (!isHeader && align == CellAlign::Center) baseNumSt = 15;
          else if (!isHeader && align == CellAlign::Left) baseNumSt = 18;
          const int st = baseNumSt + (pn.isPercent ? 1 : (pn.hasCommaOrCurrency ? 2 : 0));
          char numBuf[64];
          std::snprintf(numBuf, sizeof(numBuf), "%.15g", pn.value);
          sheet += "<c r=\"" + ref + "\" s=\"" + std::to_string(st) + "\"><v>" + numBuf +
                   "</v></c>";
          continue;
        }
      }
      sheet += "<c r=\"" + ref + "\" s=\"" + std::to_string(baseSt) +
               "\" t=\"inlineStr\"><is><t xml:space=\"preserve\">";
      sheet += xmlEscape(rows[r][c]);
      sheet += "</t></is></c>";
    }
    sheet += "</row>";
  }
  sheet += "</sheetData>";
  if (spans) {
    std::string merges;
    int mergeCount = 0;
    for (size_t r = 0; r < spans->size(); ++r) {
      for (size_t c = 0; c < (*spans)[r].size(); ++c) {
        const CellSpan& s = (*spans)[r][c];
        if (s.anchorRow >= 0 || (s.rowspan == 1 && s.colspan == 1)) continue;
        int r2 = std::min((int)r + s.rowspan, (int)rows.size());
        int c2 = std::min((int)c + s.colspan, maxCols);
        if (r2 - (int)r < 2 && c2 - (int)c < 2) continue;
        merges += "<mergeCell ref=\"" + colName((int)c) + std::to_string(r + 1) + ":" +
                  colName(c2 - 1) + std::to_string(r2) + "\"/>";
        ++mergeCount;
      }
    }
    if (mergeCount > 0)
      sheet += "<mergeCells count=\"" + std::to_string(mergeCount) + "\">" + merges +
               "</mergeCells>";
  }
  sheet += "</worksheet>";
  return sheet;
}
// Serializes a complete ZIP package into a byte string (store method, zero dependencies).
inline std::string buildZipBytes(std::vector<ZipEntry>& entries) {
  std::string out;
  for (auto& e : entries) {
    e.crc = crc32(e.data.data(), e.data.size());
    e.offset = (uint32_t)out.size();
    put32(out, 0x04034b50);
    put16(out, 20);        // version needed
    put16(out, 0x0800);    // flags: UTF-8 names
    put16(out, 0);         // method: store
    put16(out, 0);         // mod time
    put16(out, 0x21);      // mod date (1980-01-01)
    put32(out, e.crc);
    put32(out, (uint32_t)e.data.size());
    put32(out, (uint32_t)e.data.size());
    put16(out, (uint16_t)e.name.size());
    put16(out, 0);
    out += e.name;
    out += e.data;
  }
  uint32_t centralStart = (uint32_t)out.size();
  for (const auto& e : entries) {
    put32(out, 0x02014b50);
    put16(out, 20);
    put16(out, 20);
    put16(out, 0x0800);
    put16(out, 0);
    put16(out, 0);
    put16(out, 0x21);
    put32(out, e.crc);
    put32(out, (uint32_t)e.data.size());
    put32(out, (uint32_t)e.data.size());
    put16(out, (uint16_t)e.name.size());
    put16(out, 0);
    put16(out, 0);
    put16(out, 0);
    put16(out, 0);
    put32(out, 0);
    put32(out, e.offset);
    out += e.name;
  }
  uint32_t centralSize = (uint32_t)out.size() - centralStart;
  put32(out, 0x06054b50);
  put16(out, 0);
  put16(out, 0);
  put16(out, (uint16_t)entries.size());
  put16(out, (uint16_t)entries.size());
  put32(out, centralSize);
  put32(out, centralStart);
  put16(out, 0);
  return out;
}

// Writes a complete ZIP package from the given entries.
inline void writeZipFile(const std::string& path, std::vector<ZipEntry>& entries) {
  std::string out = buildZipBytes(entries);
  std::wstring why;
  if (!writeFileBytes(path, out.data(), out.size(), &why))
    throw std::runtime_error("无法写入文件：" + path + "（" +
                             narrowUtf8(why.empty() ? L"未知原因" : why) + "）");
}

}  // namespace xlsx_detail

// Builds a single-sheet XLSX workbook in memory (used both by writeXlsx and by DOCX
// editable chart embedding).
inline std::string buildXlsxBytes(const std::vector<std::vector<std::string>>& rows,
                                  const std::string& sheetName = "Sheet1",
                                  const std::vector<std::vector<CellSpan>>* spans = nullptr,
                                  const SheetLayout* layout = nullptr,
                                  const XlsxOptions& opt = XlsxOptions{},
                                  const std::vector<std::vector<CellAlign>>* aligns = nullptr) {
  using namespace xlsx_detail;
  std::string sheet = buildWorksheetXml(rows, spans, layout, opt, aligns);

  std::string contentTypes =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
      "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
      "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
      "<Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>"
      "<Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>"
      "<Override PartName=\"/xl/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml\"/>"
      "</Types>";

  std::string rootRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
      "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>"
      "</Relationships>";

  std::string workbook =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
      "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">"
      "<sheets><sheet name=\"" + xmlEscape(sheetName) + "\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>";

  std::string workbookRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
      "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>"
      "<Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>"
      "</Relationships>";

  std::string styles = buildStylesXml();

  std::vector<ZipEntry> entries = {
      {"[Content_Types].xml", contentTypes},
      {"_rels/.rels", rootRels},
      {"xl/workbook.xml", workbook},
      {"xl/_rels/workbook.xml.rels", workbookRels},
      {"xl/styles.xml", styles},
      {"xl/worksheets/sheet1.xml", sheet},
  };

  return xlsx_detail::buildZipBytes(entries);
}

// rows[r][c] is the cell text. Missing/short rows are treated as empty. `spans`, when
// given, is the same shape as `rows` and marks merged ranges (covered cells are skipped).
inline void writeXlsx(const std::string& path, const std::vector<std::vector<std::string>>& rows,
                      const std::string& sheetName = "Sheet1",
                      const std::vector<std::vector<CellSpan>>* spans = nullptr,
                      const SheetLayout* layout = nullptr,
                      const XlsxOptions& opt = XlsxOptions{},
                      const std::vector<std::vector<CellAlign>>* aligns = nullptr) {
  std::string bytes = buildXlsxBytes(rows, sheetName, spans, layout, opt, aligns);
  std::wstring why;
  if (!writeFileBytes(path, bytes.data(), bytes.size(), &why))
    throw std::runtime_error("无法写入 xlsx：" + path + "（" +
                             narrowUtf8(why.empty() ? L"未知原因" : why) + "）");
}

inline void writeXlsxMultiSheet(const std::string& path, const std::vector<SheetSpec>& sheets,
                                const XlsxOptions& opt = XlsxOptions{}) {
  using namespace xlsx_detail;
  if (sheets.empty()) throw std::runtime_error("没有可写入的工作表");

  auto lower = [](std::wstring s) {
    for (wchar_t& c : s) c = (wchar_t)towlower(c);
    return s;
  };
  std::vector<std::wstring> usedNames;

  std::string contentTypes =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
      "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
      "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
      "<Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>"
      "<Override PartName=\"/xl/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml\"/>";
  std::string workbook =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
      "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"><sheets>";
  std::string workbookRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">";
  std::vector<ZipEntry> sheetEntries;

  for (size_t i = 0; i < sheets.size(); ++i) {
    const SheetSpec& spec = sheets[i];
    if (!spec.rows) throw std::runtime_error("工作表缺少数据");
    // Excel: max 31 UTF-16 chars, no : \ / ? * [ ], no leading/trailing apostrophe,
    // unique names, and "History" is reserved.
    std::wstring w = widenUtf8(spec.name);
    for (wchar_t& c : w) {
      if (c == L':' || c == L'\\' || c == L'/' || c == L'?' || c == L'*' || c == L'[' ||
          c == L']')
        c = L'_';
    }
    while (!w.empty() && (w.back() == L' ' || w.back() == L'\'')) w.pop_back();
    while (!w.empty() && (w.front() == L' ' || w.front() == L'\'')) w.erase(w.begin());
    if (w.size() > 31) w.resize(31);
    if (w.empty() || lower(w) == L"history") w = L"Sheet" + std::to_wstring(i + 1);

    std::wstring candidate = w;
    for (int suffix = 2;; ++suffix) {
      bool taken = false;
      for (const auto& n : usedNames)
        if (lower(n) == lower(candidate)) {
          taken = true;
          break;
        }
      if (!taken) break;
      const std::wstring tag = L" (" + std::to_wstring(suffix) + L")";
      candidate = w;
      if (candidate.size() + tag.size() > 31) candidate.resize(31 - tag.size());
      candidate += tag;
    }
    usedNames.push_back(candidate);
    const std::string name = narrowUtf8(candidate);

    const std::string target = "worksheets/sheet" + std::to_string(i + 1) + ".xml";
    const std::string rid = "rId" + std::to_string(i + 1);
    workbook += "<sheet name=\"" + xmlEscape(name) + "\" sheetId=\"" + std::to_string(i + 1) +
                "\" r:id=\"" + rid + "\"/>";
    workbookRels += "<Relationship Id=\"" + rid +
                    "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"" +
                    target + "\"/>";
    contentTypes += "<Override PartName=\"/xl/" + target +
                    "\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>";
    sheetEntries.push_back(
        {"xl/" + target, buildWorksheetXml(*spec.rows, spec.spans, spec.layout, opt, spec.aligns)});
  }

  workbook += "</sheets></workbook>";
  workbookRels += "<Relationship Id=\"rId" + std::to_string(sheets.size() + 1) +
                  "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/>"
                  "</Relationships>";
  contentTypes += "</Types>";

  const std::string rootRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
      "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>"
      "</Relationships>";
  const std::string styles = buildStylesXml();

  std::vector<ZipEntry> entries = {
      {"[Content_Types].xml", contentTypes},
      {"_rels/.rels", rootRels},
      {"xl/workbook.xml", workbook},
      {"xl/_rels/workbook.xml.rels", workbookRels},
      {"xl/styles.xml", styles},
  };
  for (auto& e : sheetEntries) entries.push_back(std::move(e));
  writeZipFile(path, entries);
}

}  // namespace tr
