#include "pdf_text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#pragma warning(push, 0)
#include <fpdf_edit.h>
#include <fpdf_text.h>
#include <fpdfview.h>
#pragma warning(pop)

#include "pdf_merge.h"  // parsePdfPageRange
#include "pdf_render.h"
#include "win_path.h"

namespace tr {
namespace {

struct Glyph {
  double y0;   // baseline, converted to top-down page coordinates (points)
  double yc;   // vertical center in top-down page coordinates (points)
  double x0;   // left
  double x1;   // right
  double fs;   // font size (points)
  std::string s;
};

using Line = std::vector<Glyph>;

std::string cpToUtf8(unsigned int cp) {
  std::string o;
  if (cp < 0x80) {
    o.push_back((char)cp);
  } else if (cp < 0x800) {
    o.push_back((char)(0xC0 | (cp >> 6)));
    o.push_back((char)(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    o.push_back((char)(0xE0 | (cp >> 12)));
    o.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    o.push_back((char)(0x80 | (cp & 0x3F)));
  } else {
    o.push_back((char)(0xF0 | (cp >> 18)));
    o.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
    o.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
    o.push_back((char)(0x80 | (cp & 0x3F)));
  }
  return o;
}

std::string trim(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && (unsigned char)s[b] <= ' ') ++b;
  while (e > b && (unsigned char)s[e - 1] <= ' ') --e;
  return s.substr(b, e - b);
}

bool isDateStr(const std::string& s) {
  const std::string t = trim(s);
  if (t.size() < 8 || t.size() > 10) return false;
  int digits = 0;
  for (size_t i = 0; i < t.size(); ++i) {
    const char c = t[i];
    if (i == 4 || i == 7) {
      if (c != '-') return false;
    } else if (c >= '0' && c <= '9') {
      ++digits;
    } else {
      return false;
    }
  }
  return digits >= 6;
}

bool isNoise(const std::string& s) {
  const std::string t = trim(s);
  if (t.empty()) return true;
  auto has = [&](const char* n) { return t.find(n) != std::string::npos; };
  if (has("打印时间") || has("本人核对") || has("说明：")) return true;
  if (has("页") && (has("共") || has("/"))) return true;
  return false;
}

bool startsField(const std::string& s) {
  static const char* kFields[] = {"附言", "备注", "户号", "账号", "对方", "摘要", "户名"};
  for (const char* f : kFields) {
    const size_t n = std::strlen(f);
    if (s.size() >= n && s.compare(0, n, f) == 0) return true;
  }
  return false;
}

struct Affine2D {
  double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
  Affine2D compose(const Affine2D& inner) const {
    // Applies `inner` first, then `this`.
    return {
        a * inner.a + c * inner.b,
        b * inner.a + d * inner.b,
        a * inner.c + c * inner.d,
        b * inner.c + d * inner.d,
        a * inner.e + c * inner.f + e,
        b * inner.e + d * inner.f + f,
    };
  }
  void apply(double x, double y, double* ox, double* oy) const {
    *ox = a * x + c * y + e;
    *oy = b * x + d * y + f;
  }
};

// Builds the exact affine transform from PDF page user-space to displayed top-down
// page points [0..pageW] x [0..pageH], automatically handling /Rotate (0/90/180/270)
// and non-zero /CropBox origins.
Affine2D buildPageToDisplay(FPDF_PAGE page, double pageW, double pageH) {
  const double scale = 16.0;
  const int devW = std::max(16, (int)std::lround(pageW * scale));
  const int devH = std::max(16, (int)std::lround(pageH * scale));
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  if (FPDF_PageToDevice(page, 0, 0, devW, devH, 0, 0.0, 0.0, &x0, &y0) &&
      FPDF_PageToDevice(page, 0, 0, devW, devH, 0, 100.0, 0.0, &x1, &y1) &&
      FPDF_PageToDevice(page, 0, 0, devW, devH, 0, 0.0, 100.0, &x2, &y2)) {
    const double invS = 1.0 / scale;
    const double ox = x0 * invS;
    const double oy = y0 * invS;
    return {(x1 - x0) * invS / 100.0, (y1 - y0) * invS / 100.0,
            (x2 - x0) * invS / 100.0, (y2 - y0) * invS / 100.0, ox, oy};
  }
  return {1.0, 0.0, 0.0, -1.0, 0.0, pageH};
}

std::vector<Glyph> loadPageGlyphs(FPDF_PAGE page, FPDF_TEXTPAGE tp, const Affine2D& ptd) {
  std::vector<Glyph> out;
  const int n = FPDFText_CountChars(tp);
  out.reserve((size_t)std::max(0, n));
  const int rot = FPDFPage_GetRotation(page) & 3;
  constexpr double kHalfPi = 1.5707963267948966;
  for (int i = 0; i < n; ++i) {
    const double fs = FPDFText_GetFontSize(tp, i);
    const float ang = FPDFText_GetCharAngle(tp, i);
    if (fs > 18.0) continue;  // large watermark / banner
    if (ang > -0.5f) {
      // Allow orthogonal text aligned with page /Rotate; still reject diagonal watermarks.
      const double normAng = std::fmod(std::fabs((double)ang), kHalfPi);
      const double distOrtho = std::min(normAng, kHalfPi - normAng);
      if (rot == 0 && std::fabs((double)ang) > 0.1) continue;
      if (rot != 0 && distOrtho > 0.12) continue;
    }
    const unsigned int u = FPDFText_GetUnicode(tp, i);
    if (u == 0 || u == 0xFFFE || u == 0xFFFF || u == '\r' || u == '\n' || u == '\t') continue;
    double l = 0, r = 0, b = 0, t = 0;
    if (!FPDFText_GetCharBox(tp, i, &l, &r, &b, &t)) continue;
    double dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
    ptd.apply(l, b, &dx0, &dy0);
    ptd.apply(r, t, &dx1, &dy1);
    Glyph g;
    g.x0 = std::min(dx0, dx1);
    g.x1 = std::max(dx0, dx1);
    g.y0 = std::max(dy0, dy1);  // displayed bottom baseline
    g.yc = 0.5 * (dy0 + dy1);
    g.fs = fs > 0.0 ? fs : 10.0;
    g.s = cpToUtf8(u);
    out.push_back(std::move(g));
  }
  return out;
}

std::vector<Line> clusterLines(std::vector<Glyph> glyphs, double tol) {
  std::sort(glyphs.begin(), glyphs.end(), [](const Glyph& a, const Glyph& b) {
    if (a.y0 != b.y0) return a.y0 < b.y0;
    return a.x0 < b.x0;
  });
  std::vector<Line> lines;
  Line cur;
  double lasty = 0;
  bool have = false;
  for (auto& g : glyphs) {
    if (have && g.y0 - lasty > tol) {
      lines.push_back(std::move(cur));
      cur.clear();
    }
    cur.push_back(std::move(g));
    lasty = cur.back().y0;
    have = true;
  }
  if (!cur.empty()) lines.push_back(std::move(cur));
  return lines;
}

std::string lineJoined(const Line& ln) {
  std::vector<const Glyph*> ps;
  ps.reserve(ln.size());
  for (const auto& g : ln) ps.push_back(&g);
  std::sort(ps.begin(), ps.end(), [](const Glyph* a, const Glyph* b) { return a->x0 < b->x0; });
  std::string s;
  for (const Glyph* g : ps) s += g->s;
  return s;
}

double lineY(const Line& ln) {
  if (ln.empty()) return 0.0;
  double sum = 0;
  for (const auto& g : ln) sum += g.y0;
  return sum / (double)ln.size();
}

// Splits a line into horizontal segments at gaps > gapT, returning per-segment text + left x.
struct Seg {
  std::string text;
  double x0;
  double x1;
};
std::vector<Seg> splitSegs(const Line& ln, double gapT) {
  std::vector<const Glyph*> ps;
  ps.reserve(ln.size());
  for (const auto& g : ln) ps.push_back(&g);
  std::sort(ps.begin(), ps.end(), [](const Glyph* a, const Glyph* b) { return a->x0 < b->x0; });
  std::vector<Seg> out;
  Seg cur;
  bool have = false;
  double lastx1 = 0;
  for (const Glyph* g : ps) {
    if (have && g->x0 - lastx1 > gapT) {
      out.push_back(cur);
      cur = Seg();
    }
    if (!have || cur.text.empty()) {
      cur.x0 = g->x0;
    }
    cur.text += g->s;
    cur.x1 = g->x1;
    lastx1 = g->x1;
    have = true;
  }
  if (have) out.push_back(cur);
  return out;
}

int columnOf(double cx, const std::vector<double>& bounds) {
  const int ncols = (int)bounds.size() - 1;
  int col = 0;
  while (col + 1 < ncols && cx > bounds[(size_t)(col + 1)]) ++col;
  return col;
}

std::vector<std::string> assignLine(const Line& ln, const std::vector<double>& bounds) {
  const int ncols = (int)bounds.size() - 1;
  std::vector<std::string> cells((size_t)ncols);
  std::vector<const Glyph*> ps;
  ps.reserve(ln.size());
  for (const auto& g : ln) ps.push_back(&g);
  std::sort(ps.begin(), ps.end(), [](const Glyph* a, const Glyph* b) { return a->x0 < b->x0; });
  for (const Glyph* g : ps) {
    const double cx = (g->x0 + g->x1) / 2.0;
    const int col = columnOf(cx, bounds);
    cells[(size_t)col] += g->s;
  }
  for (auto& c : cells) c = trim(c);
  return cells;
}

std::vector<std::string> assignSummary(const Line& ln, const std::vector<double>& bounds) {
  const int ncols = (int)bounds.size() - 1;
  std::vector<std::string> cells((size_t)ncols);
  for (const Seg& seg : splitSegs(ln, 8.0)) {
    const std::string txt = trim(seg.text);
    if (txt.empty()) continue;
    const int col = columnOf(seg.x0, bounds);
    if (!cells[(size_t)col].empty()) cells[(size_t)col] += " " + txt;
    else cells[(size_t)col] = txt;
  }
  return cells;
}

std::vector<double> dataBounds(const std::vector<Line>& lines) {
  std::vector<const Line*> dl;
  for (const auto& ln : lines) {
    const std::vector<Seg> segs = splitSegs(ln, 10.0);
    if (!segs.empty() && isDateStr(segs[0].text)) dl.push_back(&ln);
  }
  if (dl.empty()) return {};
  double lo = 1e18, hi = -1e18;
  for (const Line* ln : dl) {
    for (const auto& g : *ln) {
      lo = std::min(lo, g.x0);
      hi = std::max(hi, g.x1);
    }
  }
  if (!(hi > lo)) return {};
  const int N = (int)std::ceil(hi - lo) + 1;
  if (N <= 0 || N > 200000) return {};
  std::vector<char> occ((size_t)N, 0);
  for (const Line* ln : dl) {
    for (const auto& g : *ln) {
      int a = (int)(g.x0 - lo);
      int b = (int)(g.x1 - lo);
      if (a < 0) a = 0;
      if (b >= N) b = N - 1;
      for (int k = a; k <= b; ++k) occ[(size_t)k] = 1;
    }
  }
  std::vector<double> bounds;
  bounds.push_back(lo - 1.0);
  int k = 0;
  while (k < N) {
    if (!occ[(size_t)k]) {
      int j = k;
      while (j < N && !occ[(size_t)j]) ++j;
      if (j - k >= 6 && k > 0 && j < N) bounds.push_back(lo + (k + j) / 2.0);
      k = j;
    } else {
      ++k;
    }
  }
  bounds.push_back(hi + 1.0);
  return bounds;
}

std::string joinFrags(const std::vector<std::pair<double, std::string>>& frags) {
  if (frags.empty()) return std::string();
  std::vector<std::pair<double, std::string>> v = frags;
  std::sort(v.begin(), v.end(),
            [](const std::pair<double, std::string>& a, const std::pair<double, std::string>& b) {
              return a.first < b.first;
            });
  std::string out = v[0].second;
  for (size_t i = 1; i < v.size(); ++i) {
    if (startsField(v[i].second)) out += "\n" + v[i].second;
    else out += v[i].second;
  }
  return out;
}

void ensurePdfium() {
  static std::once_flag once;
  std::call_once(once, [] { FPDF_InitLibrary(); });
}

// ---------------------------------------------------------------------------
// General electronic-PDF table extraction (vector grid + wireless coordinate clustering)
// ---------------------------------------------------------------------------
struct VecSeg {
  double coord;  // y for horizontal, x for vertical (top-down page points)
  double a;      // start along perpendicular axis
  double b;      // end along perpendicular axis
};

void collectObjectSegments(FPDF_PAGEOBJECT obj, const Affine2D& parentCtm, const Affine2D& ptd,
                           std::vector<VecSeg>* hSegs, std::vector<VecSeg>* vSegs,
                           std::vector<VecSeg>* bandHSegs, int depth) {
  if (!obj || depth > 8) return;
  const int type = FPDFPageObj_GetType(obj);
  FS_MATRIX fm{1, 0, 0, 1, 0, 0};
  Affine2D local;
  if (FPDFPageObj_GetMatrix(obj, &fm)) {
    local = {fm.a, fm.b, fm.c, fm.d, fm.e, fm.f};
  }
  const Affine2D ctm = parentCtm.compose(local);

  if (type == FPDF_PAGEOBJ_FORM) {
    const int cnt = FPDFFormObj_CountObjects(obj);
    for (int i = 0; i < cnt; ++i) {
      collectObjectSegments(FPDFFormObj_GetObject(obj, (unsigned long)i), ctm, ptd, hSegs, vSegs,
                            bandHSegs, depth + 1);
    }
    return;
  }
  if (type != FPDF_PAGEOBJ_PATH) return;

  int fillMode = 0;
  FPDF_BOOL stroke = 0;
  if (!FPDFPath_GetDrawMode(obj, &fillMode, &stroke)) return;
  if (fillMode == 0 && !stroke) return;

  const int nSeg = FPDFPath_CountSegments(obj);
  if (nSeg < 2) return;

  auto addSegment = [&](double x1, double y1, double x2, double y2) {
    const double dx = std::fabs(x2 - x1);
    const double dy = std::fabs(y2 - y1);
    if (dy <= 1.5 && dx >= 8.0) {
      hSegs->push_back({0.5 * (y1 + y2), std::min(x1, x2), std::max(x1, x2)});
    } else if (dx <= 1.5 && dy >= 8.0) {
      vSegs->push_back({0.5 * (x1 + x2), std::min(y1, y2), std::max(y1, y2)});
    }
  };

  double minX = 1e18, maxX = -1e18, minY = 1e18, maxY = -1e18;
  bool havePt = false;
  double curX = 0, curY = 0, startX = 0, startY = 0;
  bool haveCur = false;

  for (int i = 0; i < nSeg; ++i) {
    FPDF_PATHSEGMENT seg = FPDFPath_GetPathSegment(obj, i);
    if (!seg) continue;
    float fx = 0, fy = 0;
    if (!FPDFPathSegment_GetPoint(seg, &fx, &fy)) continue;
    double tx = 0, ty = 0;
    ctm.apply((double)fx, (double)fy, &tx, &ty);
    double px = 0, py = 0;
    ptd.apply(tx, ty, &px, &py);
    minX = std::min(minX, px);
    maxX = std::max(maxX, px);
    minY = std::min(minY, py);
    maxY = std::max(maxY, py);
    havePt = true;

    const int segType = FPDFPathSegment_GetType(seg);
    if (segType == FPDF_SEGMENT_MOVETO) {
      curX = startX = px;
      curY = startY = py;
      haveCur = true;
    } else if (segType == FPDF_SEGMENT_LINETO) {
      if (haveCur && stroke) addSegment(curX, curY, px, py);
      curX = px;
      curY = py;
      haveCur = true;
    } else {
      curX = px;
      curY = py;
      haveCur = true;
    }
    if (FPDFPathSegment_GetClose(seg) && haveCur) {
      if (stroke) addSegment(curX, curY, startX, startY);
      curX = startX;
      curY = startY;
    }
  }

  // Thin filled rectangles are the most common PDF representation of table rules.
  if (fillMode != 0 && havePt) {
    const double bw = maxX - minX;
    const double bh = maxY - minY;
    if (bh <= 3.5 && bw >= 10.0) {
      hSegs->push_back({0.5 * (minY + maxY), minX, maxX});
    } else if (bw <= 3.5 && bh >= 10.0) {
      vSegs->push_back({0.5 * (minX + maxX), minY, maxY});
    } else if (bandHSegs && bw >= 80.0 && bh >= 10.0 && bh <= 48.0) {
      // Shaded row / header background band (zebra-striped or modern borderless tables).
      unsigned int fr = 255, fg = 255, fb = 255, fa = 0;
      if (FPDFPageObj_GetFillColor(obj, &fr, &fg, &fb, &fa) && fa > 30 &&
          !(fr > 246 && fg > 246 && fb > 246)) {
        bandHSegs->push_back({minY, minX, maxX});
        bandHSegs->push_back({maxY, minX, maxX});
      }
    }
  }
}

std::vector<double> clusterAxisCoords(const std::vector<VecSeg>& segs, double tol,
                                      double minTotalSpan) {
  if (segs.empty()) return {};
  std::vector<size_t> idx(segs.size());
  for (size_t i = 0; i < segs.size(); ++i) idx[i] = i;
  std::sort(idx.begin(), idx.end(),
            [&](size_t a, size_t b) { return segs[a].coord < segs[b].coord; });

  std::vector<double> out;
  size_t i = 0;
  while (i < idx.size()) {
    size_t j = i + 1;
    double wSum = 0.0, cSum = 0.0;
    std::vector<std::pair<double, double>> spans;
    while (j < idx.size() && segs[idx[j]].coord - segs[idx[i]].coord <= tol) ++j;
    for (size_t k = i; k < j; ++k) {
      const VecSeg& s = segs[idx[k]];
      const double len = std::max(0.0, s.b - s.a);
      wSum += len;
      cSum += s.coord * len;
      spans.push_back({s.a, s.b});
    }
    std::sort(spans.begin(), spans.end());
    double covered = 0.0;
    double curA = spans[0].first, curB = spans[0].second;
    for (size_t k = 1; k < spans.size(); ++k) {
      if (spans[k].first <= curB + 2.0) {
        curB = std::max(curB, spans[k].second);
      } else {
        covered += std::max(0.0, curB - curA);
        curA = spans[k].first;
        curB = spans[k].second;
      }
    }
    covered += std::max(0.0, curB - curA);
    if (covered >= minTotalSpan && wSum > 0.0) out.push_back(cSum / wSum);
    i = j;
  }
  return out;
}

double segmentCoverageAt(const std::vector<VecSeg>& segs, double coord, double a, double b,
                         double coordTol) {
  if (!(b > a)) return 0.0;
  std::vector<std::pair<double, double>> ivs;
  for (const auto& s : segs) {
    if (std::fabs(s.coord - coord) > coordTol) continue;
    const double lo = std::max(a, s.a);
    const double hi = std::min(b, s.b);
    if (hi > lo) ivs.push_back({lo, hi});
  }
  if (ivs.empty()) return 0.0;
  std::sort(ivs.begin(), ivs.end());
  double cov = 0.0;
  double curA = ivs[0].first, curB = ivs[0].second;
  for (size_t i = 1; i < ivs.size(); ++i) {
    if (ivs[i].first <= curB + 1.5) {
      curB = std::max(curB, ivs[i].second);
    } else {
      cov += (curB - curA);
      curA = ivs[i].first;
      curB = ivs[i].second;
    }
  }
  cov += (curB - curA);
  return cov / (b - a);
}

std::string assembleCellGlyphs(const std::vector<const Glyph*>& cellGlyphs) {
  if (cellGlyphs.empty()) return {};
  std::vector<Glyph> copy;
  copy.reserve(cellGlyphs.size());
  for (const Glyph* g : cellGlyphs) copy.push_back(*g);
  std::vector<Line> lines = clusterLines(std::move(copy), 3.0);
  std::string out;
  for (size_t li = 0; li < lines.size(); ++li) {
    auto& ln = lines[li];
    std::sort(ln.begin(), ln.end(), [](const Glyph& a, const Glyph& b) { return a.x0 < b.x0; });
    std::string rowText;
    for (size_t k = 0; k < ln.size(); ++k) {
      if (k > 0) {
        const double gap = ln[k].x0 - ln[k - 1].x1;
        // Real spaces are already present as ' ' glyphs in PDF text streams; only synthesize a
        // space on wide inter-token jumps (tight char boxes on '1'/'.' have ~0.25*fs side bearings).
        const double spThresh = std::max(3.5, ln[k].fs * 0.48);
        if (gap > spThresh && !rowText.empty() && rowText.back() != ' ' &&
            !ln[k].s.empty() && ln[k].s[0] != ' ') {
          rowText.push_back(' ');
        }
      }
      rowText += ln[k].s;
    }
    rowText = trim(rowText);
    if (rowText.empty()) continue;
    if (!out.empty()) out.push_back('\n');
    out += rowText;
  }
  return out;
}

bool extractVectorGridComponent(const std::vector<VecSeg>& hSegs, const std::vector<VecSeg>& vSegs,
                                double pageW, double pageH, const std::vector<Glyph>& glyphs,
                                int pageNum1Based, PdfTextTable* out, PdfNormRect* outBox) {
  if (hSegs.size() < 3 || vSegs.size() < 3) return false;

  double minX = 1e18, maxX = -1e18, minY = 1e18, maxY = -1e18;
  for (const auto& s : hSegs) {
    minX = std::min(minX, s.a);
    maxX = std::max(maxX, s.b);
    minY = std::min(minY, s.coord);
    maxY = std::max(maxY, s.coord);
  }
  for (const auto& s : vSegs) {
    minX = std::min(minX, s.coord);
    maxX = std::max(maxX, s.coord);
    minY = std::min(minY, s.a);
    maxY = std::max(maxY, s.b);
  }
  const double spanW = maxX - minX;
  const double spanH = maxY - minY;
  if (spanW < 60.0 || spanH < 24.0) return false;

  const std::vector<double> xs = clusterAxisCoords(vSegs, 2.5, std::max(16.0, spanH * 0.18));
  const std::vector<double> ys = clusterAxisCoords(hSegs, 2.5, std::max(24.0, spanW * 0.18));
  if (xs.size() < 3 || ys.size() < 3) return false;

  const int R = (int)ys.size() - 1;
  const int C = (int)xs.size() - 1;
  if (R < 2 || C < 2 || R > 500 || C > 80) return false;

  // Disjoint-set union to reconstruct merged cells from missing internal vector edges.
  std::vector<int> parent((size_t)(R * C));
  for (int i = 0; i < R * C; ++i) parent[(size_t)i] = i;
  auto find = [&](int x) {
    while (parent[(size_t)x] != x) {
      parent[(size_t)x] = parent[(size_t)parent[(size_t)x]];
      x = parent[(size_t)x];
    }
    return x;
  };
  auto unite = [&](int a, int b) {
    a = find(a);
    b = find(b);
    if (a != b) parent[(size_t)b] = a;
  };

  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      if (c + 1 < C) {
        const double cov = segmentCoverageAt(vSegs, xs[(size_t)(c + 1)], ys[(size_t)r],
                                             ys[(size_t)(r + 1)], 2.5);
        if (cov < 0.45) unite(r * C + c, r * C + (c + 1));
      }
      if (r + 1 < R) {
        const double cov = segmentCoverageAt(hSegs, ys[(size_t)(r + 1)], xs[(size_t)c],
                                             xs[(size_t)(c + 1)], 2.5);
        if (cov < 0.45) unite(r * C + c, (r + 1) * C + c);
      }
    }
  }

  struct Region {
    int r0 = 1000000000, c0 = 1000000000, r1 = -1, c1 = -1, count = 0;
  };
  std::vector<Region> regs((size_t)(R * C));
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      Region& rg = regs[(size_t)find(r * C + c)];
      rg.r0 = std::min(rg.r0, r);
      rg.c0 = std::min(rg.c0, c);
      rg.r1 = std::max(rg.r1, r);
      rg.c1 = std::max(rg.c1, c);
      ++rg.count;
    }
  }

  // Validate rectangularity; if non-rectangular merges appear, fall back to atomic cells.
  bool rectOk = true;
  for (int i = 0; i < R * C; ++i) {
    const Region& rg = regs[(size_t)i];
    if (rg.count == 0) continue;
    if ((rg.r1 - rg.r0 + 1) * (rg.c1 - rg.c0 + 1) != rg.count) {
      rectOk = false;
      break;
    }
  }

  std::vector<std::vector<const Glyph*>> buckets((size_t)(R * C));
  int assignedGlyphs = 0;
  for (const auto& g : glyphs) {
    const double cx = 0.5 * (g.x0 + g.x1);
    const double cy = g.yc;
    if (cx < xs.front() - 2.0 || cx > xs.back() + 2.0 ||
        cy < ys.front() - 2.0 || cy > ys.back() + 2.0)
      continue;
    int c = (int)(std::upper_bound(xs.begin(), xs.end(), cx) - xs.begin()) - 1;
    int r = (int)(std::upper_bound(ys.begin(), ys.end(), cy) - ys.begin()) - 1;
    c = std::clamp(c, 0, C - 1);
    r = std::clamp(r, 0, R - 1);
    const int owner = rectOk ? find(r * C + c) : (r * C + c);
    buckets[(size_t)owner].push_back(&g);
    ++assignedGlyphs;
  }
  if (assignedGlyphs < 4) return false;

  PdfTextTable tbl;
  tbl.grid.assign((size_t)R, std::vector<std::string>((size_t)C));
  tbl.spans.assign((size_t)R, std::vector<CellSpan>((size_t)C));
  int nonEmptyCells = 0;
  int nonEmptyRows = 0;
  std::vector<char> rowHas((size_t)R, 0);

  if (rectOk) {
    for (int i = 0; i < R * C; ++i) {
      const Region& rg = regs[(size_t)i];
      if (rg.count == 0) continue;
      const std::string txt = assembleCellGlyphs(buckets[(size_t)i]);
      tbl.grid[(size_t)rg.r0][(size_t)rg.c0] = txt;
      if (!txt.empty()) {
        ++nonEmptyCells;
        rowHas[(size_t)rg.r0] = 1;
      }
      CellSpan& anchor = tbl.spans[(size_t)rg.r0][(size_t)rg.c0];
      anchor.rowspan = rg.r1 - rg.r0 + 1;
      anchor.colspan = rg.c1 - rg.c0 + 1;
      for (int rr = rg.r0; rr <= rg.r1; ++rr) {
        for (int cc = rg.c0; cc <= rg.c1; ++cc) {
          if (rr == rg.r0 && cc == rg.c0) continue;
          tbl.spans[(size_t)rr][(size_t)cc].anchorRow = rg.r0;
          tbl.spans[(size_t)rr][(size_t)cc].anchorCol = rg.c0;
        }
      }
    }
  } else {
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        const std::string txt = assembleCellGlyphs(buckets[(size_t)(r * C + c)]);
        tbl.grid[(size_t)r][(size_t)c] = txt;
        if (!txt.empty()) {
          ++nonEmptyCells;
          rowHas[(size_t)r] = 1;
        }
      }
    }
  }
  for (char f : rowHas)
    if (f) ++nonEmptyRows;
  if (nonEmptyCells < 4 || nonEmptyRows < 2) return false;

  tbl.colPx.resize((size_t)C);
  for (int c = 0; c < C; ++c) tbl.colPx[(size_t)c] = std::max(12.0, xs[(size_t)(c + 1)] - xs[(size_t)c]);
  tbl.rowPx.resize((size_t)R);
  for (int r = 0; r < R; ++r) tbl.rowPx[(size_t)r] = std::max(10.0, ys[(size_t)(r + 1)] - ys[(size_t)r]);
  tbl.pageStart = pageNum1Based;
  tbl.pageEnd = pageNum1Based;
  if (out) *out = std::move(tbl);
  if (outBox && pageW > 0.0 && pageH > 0.0) {
    outBox->x0 = std::clamp(xs.front() / pageW, 0.0, 1.0);
    outBox->y0 = std::clamp(ys.front() / pageH, 0.0, 1.0);
    outBox->x1 = std::clamp(xs.back() / pageW, 0.0, 1.0);
    outBox->y1 = std::clamp(ys.back() / pageH, 0.0, 1.0);
  }
  return true;
}

// Extracts all independent wired vector tables on a page by clustering intersecting
// horizontal/vertical segments into connected components (filtering out isolated page
// header/footer rules, underlines, and chart axes, and preventing prose between two
// tables from being swallowed into a single merged bounding box).
void extractVectorGridTables(FPDF_PAGE page, double pageW, double pageH,
                             const Affine2D& ptd,
                             const std::vector<Glyph>& glyphs, int pageNum1Based,
                             std::vector<PdfTextTable>* outTables,
                             std::vector<PdfNormRect>* outBoxes,
                             std::vector<VecSeg>* outAllHSegs = nullptr,
                             std::vector<VecSeg>* outBandHSegs = nullptr) {
  std::vector<VecSeg> hSegs, vSegs, bandHSegs;
  const int objCount = FPDFPage_CountObjects(page);
  const Affine2D ident;
  for (int i = 0; i < objCount; ++i) {
    collectObjectSegments(FPDFPage_GetObject(page, i), ident, ptd, &hSegs, &vSegs, &bandHSegs, 0);
  }
  if (outAllHSegs) *outAllHSegs = hSegs;
  if (outBandHSegs) *outBandHSegs = bandHSegs;
  if (hSegs.size() < 3 || vSegs.size() < 3) return;

  auto crosses = [](const VecSeg& h, const VecSeg& v) {
    return v.coord >= h.a - 4.0 && v.coord <= h.b + 4.0 &&
           h.coord >= v.a - 4.0 && h.coord <= v.b + 4.0;
  };

  // Filter out isolated lines (header/footer rules, underlines, standalone axes).
  std::vector<VecSeg> kh, kv;
  for (const auto& h : hSegs) {
    int cnt = 0;
    for (const auto& v : vSegs) {
      if (crosses(h, v) && ++cnt >= 2) break;
    }
    if (cnt >= 2) kh.push_back(h);
  }
  for (const auto& v : vSegs) {
    int cnt = 0;
    for (const auto& h : kh) {
      if (crosses(h, v) && ++cnt >= 2) break;
    }
    if (cnt >= 2) kv.push_back(v);
  }
  if (kh.size() < 3 || kv.size() < 3) return;

  // Connected components over [0..kh.size()-1] (H) and [kh.size()..kh.size()+kv.size()-1] (V).
  const size_t nH = kh.size();
  const size_t nV = kv.size();
  std::vector<size_t> par(nH + nV);
  for (size_t i = 0; i < par.size(); ++i) par[i] = i;
  auto findP = [&](size_t x) {
    while (par[x] != x) {
      par[x] = par[par[x]];
      x = par[x];
    }
    return x;
  };
  auto uniteP = [&](size_t a, size_t b) {
    a = findP(a);
    b = findP(b);
    if (a != b) par[b] = a;
  };
  for (size_t i = 0; i < nH; ++i) {
    for (size_t j = 0; j < nV; ++j) {
      if (crosses(kh[i], kv[j])) uniteP(i, nH + j);
    }
  }

  struct Comp {
    std::vector<VecSeg> hs;
    std::vector<VecSeg> vs;
    double minY = 1e18;
    double minX = 1e18;
  };
  std::vector<size_t> rootToIdx(nH + nV, (size_t)-1);
  std::vector<Comp> comps;
  for (size_t i = 0; i < nH; ++i) {
    const size_t rt = findP(i);
    if (rootToIdx[rt] == (size_t)-1) {
      rootToIdx[rt] = comps.size();
      comps.emplace_back();
    }
    Comp& cp = comps[rootToIdx[rt]];
    cp.hs.push_back(kh[i]);
    cp.minY = std::min(cp.minY, kh[i].coord);
    cp.minX = std::min(cp.minX, kh[i].a);
  }
  for (size_t j = 0; j < nV; ++j) {
    const size_t rt = findP(nH + j);
    if (rootToIdx[rt] == (size_t)-1) {
      rootToIdx[rt] = comps.size();
      comps.emplace_back();
    }
    Comp& cp = comps[rootToIdx[rt]];
    cp.vs.push_back(kv[j]);
    cp.minY = std::min(cp.minY, kv[j].a);
    cp.minX = std::min(cp.minX, kv[j].coord);
  }

  std::sort(comps.begin(), comps.end(), [](const Comp& a, const Comp& b) {
    if (std::fabs(a.minY - b.minY) > 10.0) return a.minY < b.minY;
    return a.minX < b.minX;
  });

  for (const auto& cp : comps) {
    PdfTextTable tbl;
    PdfNormRect box;
    if (extractVectorGridComponent(cp.hs, cp.vs, pageW, pageH, glyphs, pageNum1Based, &tbl, &box)) {
      if (outTables) outTables->push_back(std::move(tbl));
      if (outBoxes) outBoxes->push_back(box);
    }
  }
}

bool isGenericPageFooter(const std::string& s) {
  const std::string t = trim(s);
  if (t.empty() || t.size() > 32) return false;
  if (t.find("Page ") == 0 || t.find("page ") == 0) return true;
  if (t.find("第") != std::string::npos && t.find("页") != std::string::npos) return true;
  bool onlyPageChars = true;
  bool hasDigit = false;
  for (char c : t) {
    if (c >= '0' && c <= '9') hasDigit = true;
    else if (c != '/' && c != '-' && c != ' ') onlyPageChars = false;
  }
  return hasDigit && onlyPageChars && (t.find('/') != std::string::npos || t.find('-') != std::string::npos);
}

bool hasProsePunctuation(const std::string& s) {
  return s.find("。") != std::string::npos || s.find("！") != std::string::npos ||
         s.find("？") != std::string::npos || s.find("；") != std::string::npos ||
         s.find(". ") != std::string::npos;
}

bool isListMarker(const std::string& s) {
  const std::string t = trim(s);
  if (t.empty() || t.size() > 10) return false;
  if (t == "-" || t == "*" || t == "•" || t == "·" || t == "●" || t == "▪") return true;
  // Numbered markers like "1.", "2)", "(1)", "1.1", "一、"
  if (t.find("、") != std::string::npos && t.size() <= 9) return true;
  bool allMarker = true;
  bool hasDigit = false;
  for (char c : t) {
    if (c >= '0' && c <= '9') hasDigit = true;
    else if (c != '.' && c != ')' && c != '(' && c != '-') allMarker = false;
  }
  return hasDigit && allMarker;
}

bool isProseOrBulletLine(const std::vector<Seg>& segs) {
  if (segs.size() < 2) return true;
  // Bullet/numbered list item: short marker + long prose body
  if (segs.size() == 2 && isListMarker(segs[0].text) &&
      (segs[1].text.size() > 36 || hasProsePunctuation(segs[1].text))) {
    return true;
  }
  // Any segment that is clearly a long narrative sentence
  int sentencePunct = 0;
  for (const auto& sg : segs) {
    if (sg.text.size() > 84 &&
        (hasProsePunctuation(sg.text) || sg.text.find("，") != std::string::npos ||
         sg.text.find(", ") != std::string::npos)) {
      return true;
    }
    if (hasProsePunctuation(sg.text)) ++sentencePunct;
  }
  if (sentencePunct >= 2) return true;
  return false;
}

// Extracts three-line tables (top/header/bottom horizontal rules, no vertical lines) and
// shaded/zebra-striped borderless tables using aligned horizontal rules / row bands.
void extractHorizontalRuleTables(const std::vector<VecSeg>& rawHSegs,
                                 const std::vector<VecSeg>& bandHSegs, double pageW, double pageH,
                                 const std::vector<Glyph>& glyphs, int pageNum1Based,
                                 const std::vector<PdfNormRect>& excludeBoxes,
                                 std::vector<PdfTextTable>* outTables,
                                 std::vector<PdfNormRect>* outBoxes) {
  std::vector<VecSeg> cand;
  auto addIfOutside = [&](const std::vector<VecSeg>& src) {
    for (const auto& s : src) {
      if (s.b - s.a < 80.0) continue;
      const double nx = 0.5 * (s.a + s.b) / std::max(1.0, pageW);
      const double ny = s.coord / std::max(1.0, pageH);
      // Skip page header / footer rules near the extreme top/bottom edges.
      if (ny < 0.06 || ny > 0.94) continue;
      bool covered = false;
      for (const auto& eb : excludeBoxes) {
        if (nx >= eb.x0 - 0.01 && nx <= eb.x1 + 0.01 &&
            ny >= eb.y0 - 0.01 && ny <= eb.y1 + 0.01) {
          covered = true;
          break;
        }
      }
      if (!covered) cand.push_back(s);
    }
  };
  addIfOutside(rawHSegs);
  addIfOutside(bandHSegs);
  if (cand.size() < 3) return;

  // Merge collinear / overlapping horizontal rules at the same Y.
  std::sort(cand.begin(), cand.end(), [](const VecSeg& a, const VecSeg& b) {
    if (std::fabs(a.coord - b.coord) > 2.5) return a.coord < b.coord;
    return a.a < b.a;
  });
  std::vector<VecSeg> merged;
  for (const auto& s : cand) {
    if (!merged.empty() && std::fabs(merged.back().coord - s.coord) <= 2.5 &&
        s.a <= merged.back().b + 10.0) {
      merged.back().a = std::min(merged.back().a, s.a);
      merged.back().b = std::max(merged.back().b, s.b);
      merged.back().coord = 0.5 * (merged.back().coord + s.coord);
    } else {
      merged.push_back(s);
    }
  }

  // Group vertically stacked horizontal rules that share matching [a, b] extents.
  std::vector<char> used(merged.size(), 0);
  for (size_t i = 0; i < merged.size(); ++i) {
    if (used[i]) continue;
    std::vector<VecSeg> grp;
    grp.push_back(merged[i]);
    used[i] = 1;
    double refA = merged[i].a;
    double refB = merged[i].b;
    double lastY = merged[i].coord;
    for (size_t j = i + 1; j < merged.size(); ++j) {
      if (used[j]) continue;
      if (merged[j].coord - lastY > 240.0) break;
      if (std::fabs(merged[j].a - refA) <= 18.0 && std::fabs(merged[j].b - refB) <= 18.0) {
        grp.push_back(merged[j]);
        used[j] = 1;
        refA = std::min(refA, merged[j].a);
        refB = std::max(refB, merged[j].b);
        lastY = merged[j].coord;
      }
    }
    if (grp.size() < 3) continue;
    const double topY = grp.front().coord;
    const double botY = grp.back().coord;
    if (botY - topY < 30.0) continue;

    // Collect glyphs strictly inside the horizontal-rule table envelope.
    std::vector<Glyph> boxGlyphs;
    for (const auto& g : glyphs) {
      const double cx = 0.5 * (g.x0 + g.x1);
      if (cx >= refA - 4.0 && cx <= refB + 4.0 && g.yc >= topY - 2.0 && g.yc <= botY + 2.0) {
        boxGlyphs.push_back(g);
      }
    }
    if (boxGlyphs.size() < 8) continue;

    std::vector<Line> lines = clusterLines(boxGlyphs, 3.0);
    if (lines.size() < 2) continue;

    // Column X-projection within the rule envelope.
    const double lo = refA - 2.0;
    const double hi = refB + 2.0;
    const int N = (int)std::ceil(hi - lo) + 1;
    if (N <= 20 || N > 200000) continue;
    std::vector<char> occ((size_t)N, 0);
    for (const auto& g : boxGlyphs) {
      int a = std::clamp((int)(g.x0 - lo), 0, N - 1);
      int b = std::clamp((int)(g.x1 - lo), 0, N - 1);
      for (int k = a; k <= b; ++k) occ[(size_t)k] = 1;
    }
    std::vector<double> bounds;
    bounds.push_back(lo - 1.0);
    int k = 0;
    while (k < N) {
      if (!occ[(size_t)k]) {
        int j = k;
        while (j < N && !occ[(size_t)j]) ++j;
        if (j - k >= 8 && k > 0 && j < N) bounds.push_back(lo + (k + j) / 2.0);
        k = j;
      } else {
        ++k;
      }
    }
    bounds.push_back(hi + 1.0);
    const int ncols = (int)bounds.size() - 1;
    if (ncols < 2 || ncols > 25) continue;

    // Build rows: if rules separate individual rows (>= lines.size()), bucket glyphs by rule
    // bands (preserves multi-line cells); otherwise (classic 3-line table) use text lines.
    PdfTextTable tbl;
    tbl.colPx.assign((size_t)ncols, 60.0);
    for (int c = 0; c < ncols; ++c) {
      const double w = bounds[(size_t)(c + 1)] - bounds[(size_t)c];
      if (w > 1.0 && w < 2000.0) tbl.colPx[(size_t)c] = w;
    }
    int totalFilled = 0;
    if (grp.size() >= lines.size() && grp.size() >= 4) {
      for (size_t ri = 0; ri + 1 < grp.size(); ++ri) {
        const double y0 = grp[ri].coord;
        const double y1 = grp[ri + 1].coord;
        if (y1 - y0 < 6.0) continue;
        std::vector<std::vector<const Glyph*>> colGlyphs((size_t)ncols);
        for (const auto& g : boxGlyphs) {
          if (g.yc >= y0 - 1.0 && g.yc <= y1 + 1.0) {
            const int c = columnOf(0.5 * (g.x0 + g.x1), bounds);
            colGlyphs[(size_t)c].push_back(&g);
          }
        }
        std::vector<std::string> row((size_t)ncols);
        int nonEmpty = 0;
        for (int c = 0; c < ncols; ++c) {
          row[(size_t)c] = assembleCellGlyphs(colGlyphs[(size_t)c]);
          if (!row[(size_t)c].empty()) ++nonEmpty;
        }
        if (nonEmpty > 0) {
          totalFilled += nonEmpty;
          tbl.grid.push_back(std::move(row));
        }
      }
    } else {
      for (const auto& ln : lines) {
        std::vector<std::string> row = assignLine(ln, bounds);
        int nonEmpty = 0;
        for (const auto& cell : row)
          if (!cell.empty()) ++nonEmpty;
        if (nonEmpty >= 2) {
          totalFilled += nonEmpty;
          tbl.grid.push_back(std::move(row));
        }
      }
    }
    if (tbl.grid.size() < 2) continue;
    const double fillRatio = (double)totalFilled / (double)(tbl.grid.size() * (size_t)ncols);
    if (fillRatio < 0.45) continue;
    tbl.pageStart = pageNum1Based;
    tbl.pageEnd = pageNum1Based;
    if (outTables) outTables->push_back(std::move(tbl));
    if (outBoxes && pageW > 0.0 && pageH > 0.0) {
      outBoxes->push_back({std::clamp(refA / pageW, 0.0, 1.0),
                           std::clamp(topY / pageH, 0.0, 1.0),
                           std::clamp(refB / pageW, 0.0, 1.0),
                           std::clamp(botY / pageH, 0.0, 1.0)});
    }
  }
}

bool extractWirelessTextTable(const std::vector<Glyph>& glyphs, double pageW, double pageH,
                              int pageNum1Based, const std::vector<PdfNormRect>& excludeBoxes,
                              PdfTextTable* out, PdfNormRect* outBox) {
  if (glyphs.size() < 12) return false;
  std::vector<Glyph> filtered;
  filtered.reserve(glyphs.size());
  for (const auto& g : glyphs) {
    const double nx = 0.5 * (g.x0 + g.x1) / std::max(1.0, pageW);
    const double ny = g.yc / std::max(1.0, pageH);
    bool inEx = false;
    for (const auto& eb : excludeBoxes) {
      if (nx >= eb.x0 - 0.005 && nx <= eb.x1 + 0.005 &&
          ny >= eb.y0 - 0.005 && ny <= eb.y1 + 0.005) {
        inEx = true;
        break;
      }
    }
    if (!inEx) filtered.push_back(g);
  }
  if (filtered.size() < 12) return false;

  std::vector<Line> lines = clusterLines(std::move(filtered), 3.0);
  if (lines.size() < 3) return false;

  std::vector<double> ys(lines.size(), 0.0);
  for (size_t i = 0; i < lines.size(); ++i) ys[i] = lineY(lines[i]);
  std::vector<double> dys;
  for (size_t i = 1; i < ys.size(); ++i) {
    double d = ys[i] - ys[i - 1];
    if (d > 4.0 && d < 60.0) dys.push_back(d);
  }
  double medDy = 14.0;
  if (!dys.empty()) {
    std::sort(dys.begin(), dys.end());
    medDy = std::clamp(dys[dys.size() / 2], 8.0, 26.0);
  }
  const double maxRowGap = std::max(32.0, medDy * 2.8);

  // Group contiguous multi-column candidate lines so scattered headers/bullets/footers
  // across a prose page are never stitched into a fake table.
  std::vector<std::vector<size_t>> runs;
  std::vector<size_t> curRun;
  for (size_t i = 0; i < lines.size(); ++i) {
    const std::string joined = lineJoined(lines[i]);
    if (isGenericPageFooter(joined) || isNoise(joined)) {
      if (!curRun.empty()) {
        runs.push_back(std::move(curRun));
        curRun.clear();
      }
      continue;
    }
    const std::vector<Seg> segs = splitSegs(lines[i], 12.0);
    const bool isCand = (segs.size() >= 2 && !isProseOrBulletLine(segs));
    if (!isCand) {
      // A full-width prose line breaks the contiguous table run.
      double lMin = 1e18, lMax = -1e18;
      for (const auto& g : lines[i]) {
        lMin = std::min(lMin, g.x0);
        lMax = std::max(lMax, g.x1);
      }
      if (!curRun.empty() && ((lMax - lMin) > pageW * 0.42 || hasProsePunctuation(joined))) {
        runs.push_back(std::move(curRun));
        curRun.clear();
      }
      continue;
    }
    if (!curRun.empty() && ys[i] - ys[curRun.back()] > maxRowGap) {
      runs.push_back(std::move(curRun));
      curRun.clear();
    }
    curRun.push_back(i);
  }
  if (!curRun.empty()) runs.push_back(std::move(curRun));

  // Evaluate runs from largest to smallest and return the strongest valid wireless table.
  std::sort(runs.begin(), runs.end(),
            [](const std::vector<size_t>& a, const std::vector<size_t>& b) {
              return a.size() > b.size();
            });

  for (const auto& tabLineIdx : runs) {
    if (tabLineIdx.size() < 3) continue;

    double lo = 1e18, hi = -1e18, yMin = 1e18, yMax = -1e18;
    for (size_t idx : tabLineIdx) {
      for (const auto& g : lines[idx]) {
        lo = std::min(lo, g.x0);
        hi = std::max(hi, g.x1);
        yMin = std::min(yMin, g.y0 - g.fs);
        yMax = std::max(yMax, g.y0 + 2.0);
      }
    }
    if (!(hi > lo + 60.0)) continue;
    const int N = (int)std::ceil(hi - lo) + 1;
    if (N <= 0 || N > 200000) continue;

    std::vector<char> occ((size_t)N, 0);
    for (size_t idx : tabLineIdx) {
      for (const auto& g : lines[idx]) {
        int a = std::clamp((int)(g.x0 - lo), 0, N - 1);
        int b = std::clamp((int)(g.x1 - lo), 0, N - 1);
        for (int k = a; k <= b; ++k) occ[(size_t)k] = 1;
      }
    }

    std::vector<double> bounds;
    bounds.push_back(lo - 1.0);
    int k = 0;
    while (k < N) {
      if (!occ[(size_t)k]) {
        int j = k;
        while (j < N && !occ[(size_t)j]) ++j;
        if (j - k >= 10 && k > 0 && j < N) bounds.push_back(lo + (k + j) / 2.0);
        k = j;
      } else {
        ++k;
      }
    }
    bounds.push_back(hi + 1.0);
    const int ncols = (int)bounds.size() - 1;
    if (ncols < 2 || ncols > 25) continue;

    PdfTextTable tbl;
    tbl.colPx.assign((size_t)ncols, 60.0);
    for (int c = 0; c < ncols; ++c) {
      const double w = bounds[(size_t)(c + 1)] - bounds[(size_t)c];
      if (w > 1.0 && w < 2000.0) tbl.colPx[(size_t)c] = w;
    }
    int totalFilled = 0;
    int proseLikeRows = 0;
    size_t col1LenSum = 0;
    for (size_t idx : tabLineIdx) {
      std::vector<std::string> row = assignLine(lines[idx], bounds);
      int nonEmpty = 0;
      bool rowProse = false;
      for (const auto& cell : row) {
        if (!cell.empty()) {
          ++nonEmpty;
          if (cell.size() > 65 &&
              (hasProsePunctuation(cell) || cell.find("，") != std::string::npos)) {
            rowProse = true;
          }
        }
      }
      if (nonEmpty >= 2) {
        totalFilled += nonEmpty;
        if (rowProse) ++proseLikeRows;
        if (ncols == 2) col1LenSum += row[1].size();
        tbl.grid.push_back(std::move(row));
      }
    }
    if (tbl.grid.size() < 3) continue;
    const double fillRatio = (double)totalFilled / (double)(tbl.grid.size() * (size_t)ncols);
    if (fillRatio < 0.55) continue;
    if (ncols == 2) {
      if (proseLikeRows * 5 > (int)tbl.grid.size() * 2) continue;
      if (col1LenSum / tbl.grid.size() > 75) continue;
    }
    tbl.pageStart = pageNum1Based;
    tbl.pageEnd = pageNum1Based;
    if (out) *out = std::move(tbl);
    if (outBox && pageW > 0.0 && pageH > 0.0) {
      outBox->x0 = std::clamp(lo / pageW, 0.0, 1.0);
      outBox->y0 = std::clamp(yMin / pageH, 0.0, 1.0);
      outBox->x1 = std::clamp(hi / pageW, 0.0, 1.0);
      outBox->y1 = std::clamp(yMax / pageH, 0.0, 1.0);
    }
    return true;
  }
  return false;
}

}  // namespace

bool extractPdfTextTables(const std::string& utf8Path, const std::string& password,
                          const std::string& pageRange, std::vector<PdfTextTable>* out,
                          std::wstring* why) {
  if (!out) return false;
  out->clear();
  auto fail = [&](const wchar_t* msg) {
    if (why) *why = msg;
    return false;
  };

  std::string bytes;
  std::wstring ioWhy;
  if (!readFileBytes(utf8Path, bytes, &ioWhy)) return fail(ioWhy.c_str());
  if (bytes.empty()) return fail(L"PDF 文件为空");

  std::lock_guard<std::mutex> pdfLock(pdfiumMutex());
  ensurePdfium();
  FPDF_DOCUMENT doc = FPDF_LoadMemDocument(bytes.data(), (int)bytes.size(),
                                           password.empty() ? nullptr : password.c_str());
  if (!doc) return fail(L"PDFium 无法打开文档");

  struct DocGuard {
    FPDF_DOCUMENT d;
    ~DocGuard() { FPDF_CloseDocument(d); }
  } dg{doc};

  const int pageCount = FPDF_GetPageCount(doc);
  std::vector<int> pages;
  std::string rangeErr;
  if (!parsePdfPageRange(pageRange, pageCount, &pages, &rangeErr)) return fail(L"PDF 页码范围无效");

  std::vector<std::vector<std::string>> rows;
  std::vector<double> colPx;
  bool headerAdded = false;
  int firstPage = 0, lastPage = 0;

  // General tables reconstructed from vector grids or wireless coordinate clustering
  // on non-bank-statement electronic PDFs.
  std::vector<PdfTextTable> generalTables;

  for (int p : pages) {
    FPDF_PAGE page = FPDF_LoadPage(doc, p);
    if (!page) continue;
    struct PageGuard {
      FPDF_PAGE pg;
      ~PageGuard() { FPDF_ClosePage(pg); }
    } pgGuard{page};

    FPDF_TEXTPAGE tp = FPDFText_LoadPage(page);
    if (!tp) continue;
    const double W = std::max(1.0, (double)FPDF_GetPageWidthF(page));
    const double H = (double)FPDF_GetPageHeightF(page);
    const Affine2D ptd = buildPageToDisplay(page, W, H);
    std::vector<Glyph> glyphs = loadPageGlyphs(page, tp, ptd);
    FPDFText_ClosePage(tp);
    if (glyphs.empty()) continue;

    std::vector<Line> lines = clusterLines(glyphs, 3.0);
    int hi = -1;
    for (int i = 0; i < (int)lines.size(); ++i) {
      const std::string j = lineJoined(lines[(size_t)i]);
      if ((j.find("记账日期") != std::string::npos || j.find("交易日期") != std::string::npos) &&
          j.find("余额") != std::string::npos) {
        hi = i;
        break;
      }
    }
    if (hi < 0) {
      // Non-bank-statement electronic PDF: try vector-grid extraction first, then
      // general wireless column-gutter projection.
      std::vector<PdfTextTable> pageTables;
      std::vector<PdfNormRect> wiredBoxes;
      std::vector<VecSeg> allHSegs, bandHSegs;
      extractVectorGridTables(page, W, H, ptd, glyphs, p + 1, &pageTables, &wiredBoxes, &allHSegs,
                              &bandHSegs);
      extractHorizontalRuleTables(allHSegs, bandHSegs, W, H, glyphs, p + 1, wiredBoxes,
                                  &pageTables, &wiredBoxes);
      if (pageTables.empty()) {
        PdfTextTable wirelessTbl;
        PdfNormRect wBox;
        if (extractWirelessTextTable(glyphs, W, H, p + 1, wiredBoxes, &wirelessTbl, &wBox)) {
          pageTables.push_back(std::move(wirelessTbl));
        }
      }
      for (auto& genTbl : pageTables) {
        // Stitch consecutive compatible single-table pages with identical column count.
        bool stitched = false;
        if (pageTables.size() == 1 && !generalTables.empty()) {
          PdfTextTable& prev = generalTables.back();
          if (prev.pageEnd == p && !prev.grid.empty() && !genTbl.grid.empty() &&
              prev.grid[0].size() == genTbl.grid[0].size() && prev.spans.empty() &&
              genTbl.spans.empty()) {
            const bool sameHeader = (prev.grid[0] == genTbl.grid[0]);
            auto looksLikeTextHeader = [](const std::vector<std::string>& row) -> bool {
              int nonEmpty = 0, textLike = 0;
              for (const auto& s : row) {
                if (s.empty()) continue;
                ++nonEmpty;
                bool hasDigit = false;
                for (unsigned char ch : s) {
                  if (std::isdigit(ch)) {
                    hasDigit = true;
                    break;
                  }
                }
                if (!hasDigit && s.size() <= 48) ++textLike;
              }
              return nonEmpty >= 2 && textLike * 2 >= nonEmpty;
            };
            bool distinctNewHeader = false;
            if (!sameHeader && looksLikeTextHeader(prev.grid[0]) &&
                looksLikeTextHeader(genTbl.grid[0])) {
              size_t matches = 0;
              for (size_t c = 0; c < prev.grid[0].size(); ++c) {
                if (!prev.grid[0][c].empty() && prev.grid[0][c] == genTbl.grid[0][c]) ++matches;
              }
              if (matches * 4 < prev.grid[0].size()) distinctNewHeader = true;
            }
            if (!distinctNewHeader) {
              const size_t startRow = sameHeader ? 1 : 0;
              for (size_t r = startRow; r < genTbl.grid.size(); ++r) {
                prev.grid.push_back(std::move(genTbl.grid[r]));
              }
              prev.pageEnd = genTbl.pageEnd;
              stitched = true;
            }
          }
        }
        if (!stitched) generalTables.push_back(std::move(genTbl));
      }
      continue;
    }

    std::vector<Line> below(lines.begin() + hi + 1, lines.end());
    const std::vector<Seg> hs = splitSegs(lines[(size_t)hi], 10.0);
    const int hdrCols = (int)hs.size();
    std::vector<double> bounds = dataBounds(below);
    int ncols = (int)bounds.size() - 1;
    if (hdrCols < 2 || ncols != hdrCols) {
      // Data projection can merge physically-abutting columns (e.g. a right-aligned
      // balance column touching a left-aligned summary column). When its column count
      // disagrees with the header's segment count, rebuild boundaries from the header
      // segment centres instead.
      std::vector<double> centers;
      centers.reserve(hs.size());
      for (const Seg& s : hs) centers.push_back((s.x0 + s.x1) / 2.0);
      std::sort(centers.begin(), centers.end());
      if ((int)centers.size() < 2) continue;
      bounds.clear();
      bounds.push_back(-1e9);
      for (size_t i = 0; i + 1 < centers.size(); ++i)
        bounds.push_back((centers[i] + centers[i + 1]) / 2.0);
      bounds.push_back(1e9);
      ncols = (int)bounds.size() - 1;
    }

    if (!headerAdded) {
      rows.push_back(assignLine(lines[(size_t)hi], bounds));
      headerAdded = true;
      firstPage = p + 1;
      // Column widths from the detected boundaries (clamped positive).
      colPx.assign((size_t)ncols, 60.0);
      for (int c = 0; c < ncols; ++c) {
        const double w = bounds[(size_t)(c + 1)] - bounds[(size_t)c];
        if (w > 1.0 && w < 2000.0) colPx[(size_t)c] = w;
      }
    }
    lastPage = p + 1;

    // Row anchors: lines whose first cell is a date.
    std::vector<int> anchorLineIdx;
    std::vector<double> anchorY;
    for (int i = hi + 1; i < (int)lines.size(); ++i) {
      const std::vector<std::string> cells = assignLine(lines[(size_t)i], bounds);
      if (!cells.empty() && isDateStr(cells[0])) {
        anchorLineIdx.push_back(i);
        anchorY.push_back(lineY(lines[(size_t)i]));
      }
    }

    std::vector<std::vector<std::vector<std::pair<double, std::string>>>> rm(
        anchorY.size(), std::vector<std::vector<std::pair<double, std::string>>>(  // NOLINT
                          (size_t)ncols));
    std::vector<std::vector<std::string>> extras;

    for (int i = hi + 1; i < (int)lines.size(); ++i) {
      const std::string j = lineJoined(lines[(size_t)i]);
      if (isNoise(j)) continue;
      const std::vector<std::string> cells = assignLine(lines[(size_t)i], bounds);
      if (!cells.empty() && isDateStr(cells[0])) continue;  // anchor line, added below
      if (j.find("合计") != std::string::npos) {
        extras.push_back(assignSummary(lines[(size_t)i], bounds));
        continue;
      }
      if (anchorY.empty()) continue;
      const double ly = lineY(lines[(size_t)i]);
      size_t best = 0;
      double bestd = 1e18;
      for (size_t a = 0; a < anchorY.size(); ++a) {
        const double d = std::fabs(anchorY[a] - ly);
        if (d < bestd) {
          bestd = d;
          best = a;
        }
      }
      for (int c = 0; c < ncols; ++c) {
        if (!cells[(size_t)c].empty()) rm[best][(size_t)c].push_back({ly, cells[(size_t)c]});
      }
    }

    for (size_t a = 0; a < anchorLineIdx.size(); ++a) {
      const std::vector<std::string> cells = assignLine(lines[(size_t)anchorLineIdx[a]], bounds);
      for (int c = 0; c < ncols; ++c) {
        if (!cells[(size_t)c].empty())
          rm[a][(size_t)c].push_back({anchorY[a], cells[(size_t)c]});
      }
    }

    for (size_t a = 0; a < anchorLineIdx.size(); ++a) {
      std::vector<std::string> row((size_t)ncols);
      for (int c = 0; c < ncols; ++c) row[(size_t)c] = joinFrags(rm[a][(size_t)c]);
      rows.push_back(std::move(row));
    }
    for (auto& e : extras) rows.push_back(std::move(e));
  }

  if (!rows.empty()) {
    PdfTextTable t;
    t.grid = std::move(rows);
    t.colPx = std::move(colPx);
    t.pageStart = firstPage;
    t.pageEnd = lastPage;
    out->push_back(std::move(t));
    return true;
  }

  if (!generalTables.empty()) {
    *out = std::move(generalTables);
    return true;
  }

  return fail(L"PDF 无可用文本层表格");
}

std::vector<PdfPageLayoutInfo> inspectPdfPagesLayout(const std::string& utf8Path,
                                                     const std::string& password,
                                                     const std::vector<int>& pages0Based) {
  std::vector<PdfPageLayoutInfo> results(pages0Based.size());
  if (pages0Based.empty()) return results;

  std::string bytes;
  std::wstring ioWhy;
  if (!readFileBytes(utf8Path, bytes, &ioWhy) || bytes.empty()) return results;

  std::lock_guard<std::mutex> pdfLock(pdfiumMutex());
  ensurePdfium();
  FPDF_DOCUMENT doc = FPDF_LoadMemDocument(bytes.data(), (int)bytes.size(),
                                           password.empty() ? nullptr : password.c_str());
  if (!doc) return results;
  struct DocGuard {
    FPDF_DOCUMENT d;
    ~DocGuard() { FPDF_CloseDocument(d); }
  } dg{doc};

  for (size_t pi = 0; pi < pages0Based.size(); ++pi) {
    FPDF_PAGE page = FPDF_LoadPage(doc, pages0Based[pi]);
    if (!page) continue;
    struct PageGuard {
      FPDF_PAGE pg;
      ~PageGuard() { FPDF_ClosePage(pg); }
    } pgGuard{page};

    FPDF_TEXTPAGE tp = FPDFText_LoadPage(page);
    if (!tp) continue;
    const double W = std::max(1.0, (double)FPDF_GetPageWidthF(page));
    const double H = std::max(1.0, (double)FPDF_GetPageHeightF(page));
    const Affine2D ptd = buildPageToDisplay(page, W, H);
    std::vector<Glyph> glyphs = loadPageGlyphs(page, tp, ptd);
    FPDFText_ClosePage(tp);
    if (glyphs.size() < 20) continue;

    PdfPageLayoutInfo& info = results[pi];
    info.hasTextLayer = true;

    std::vector<Line> lines = clusterLines(glyphs, 3.0);
    // Bank statement pages keep full-page handling untouched.
    bool isBankStmt = false;
    for (const auto& ln : lines) {
      const std::string j = lineJoined(ln);
      if ((j.find("记账日期") != std::string::npos || j.find("交易日期") != std::string::npos) &&
          j.find("余额") != std::string::npos) {
        isBankStmt = true;
        break;
      }
    }
    if (isBankStmt) {
      info.tableBoxes.push_back({0.0, 0.0, 1.0, 1.0});
      continue;
    }

    std::vector<VecSeg> allHSegs, bandHSegs;
    extractVectorGridTables(page, W, H, ptd, glyphs, pages0Based[pi] + 1, nullptr,
                            &info.tableBoxes, &allHSegs, &bandHSegs);
    extractHorizontalRuleTables(allHSegs, bandHSegs, W, H, glyphs, pages0Based[pi] + 1,
                                info.tableBoxes, nullptr, &info.tableBoxes);
    PdfNormRect wirelessBox;
    if (extractWirelessTextTable(glyphs, W, H, pages0Based[pi] + 1, info.tableBoxes, nullptr,
                                 &wirelessBox)) {
      info.tableBoxes.push_back(wirelessBox);
    }

    // Count meaningful text lines outside all detected table bounding boxes.
    for (const auto& ln : lines) {
      const std::string j = trim(lineJoined(ln));
      if (j.empty() || isGenericPageFooter(j) || isNoise(j)) continue;
      const double ny = lineY(ln) / H;
      bool inTbl = false;
      for (const auto& tb : info.tableBoxes) {
        if (ny >= tb.y0 - 0.008 && ny <= tb.y1 + 0.008) {
          inTbl = true;
          break;
        }
      }
      if (!inTbl) ++info.nonTableTextLines;
    }
  }
  return results;
}

}  // namespace tr
