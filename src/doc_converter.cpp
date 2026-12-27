#include "doc_converter.h"

#include <opencv2/core.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#pragma warning(push, 0)
#include <fpdf_edit.h>
#include <fpdf_text.h>
#include <fpdfview.h>
#pragma warning(pop)

#include "dl_models.h"
#include "image_decode.h"
#include "image_editor.h"
#include "mineru_vlm.h"
#include "models.h"
#include "pdf_merge.h"
#include "pdf_render.h"
#include "pdf_text.h"
#include "pipeline.h"
#include "preprocess.h"
#include "win_path.h"

namespace tr {
namespace {

struct RectD {
  double x0 = 0.0;
  double y0 = 0.0;
  double x1 = 0.0;
  double y1 = 0.0;

  double w() const { return std::max(0.0, x1 - x0); }
  double h() const { return std::max(0.0, y1 - y0); }
  double cx() const { return 0.5 * (x0 + x1); }
  double cy() const { return 0.5 * (y0 + y1); }
  double area() const { return w() * h(); }
};

struct Affine2D {
  double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
  Affine2D compose(const Affine2D& inner) const {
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
  RectD applyRect(double l, double bt, double r, double tp) const {
    double xs[4], ys[4];
    apply(l, bt, &xs[0], &ys[0]);
    apply(r, bt, &xs[1], &ys[1]);
    apply(l, tp, &xs[2], &ys[2]);
    apply(r, tp, &xs[3], &ys[3]);
    return {std::min({xs[0], xs[1], xs[2], xs[3]}),
            std::min({ys[0], ys[1], ys[2], ys[3]}),
            std::max({xs[0], xs[1], xs[2], xs[3]}),
            std::max({ys[0], ys[1], ys[2], ys[3]})};
  }
};

Affine2D buildPageToDisplay(FPDF_PAGE page, double pageW, double pageH) {
  const double scale = 16.0;
  const int devW = std::max(16, static_cast<int>(std::lround(pageW * scale)));
  const int devH = std::max(16, static_cast<int>(std::lround(pageH * scale)));
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  if (FPDF_PageToDevice(page, 0, 0, devW, devH, 0, 0.0, 0.0, &x0, &y0) &&
      FPDF_PageToDevice(page, 0, 0, devW, devH, 0, 100.0, 0.0, &x1, &y1) &&
      FPDF_PageToDevice(page, 0, 0, devW, devH, 0, 0.0, 100.0, &x2, &y2)) {
    const double invS = 1.0 / scale;
    return {(x1 - x0) * invS / 100.0, (y1 - y0) * invS / 100.0,
            (x2 - x0) * invS / 100.0, (y2 - y0) * invS / 100.0,
            x0 * invS, y0 * invS};
  }
  return {1.0, 0.0, 0.0, -1.0, 0.0, pageH};
}

bool rectsOverlap(const RectD& a, const RectD& b, double pad = 0.0) {
  return !(a.x1 + pad < b.x0 || b.x1 + pad < a.x0 || a.y1 + pad < b.y0 || b.y1 + pad < a.y0);
}

double rectOverlapRatio(const RectD& inner, const RectD& outer) {
  const double ix0 = std::max(inner.x0, outer.x0);
  const double iy0 = std::max(inner.y0, outer.y0);
  const double ix1 = std::min(inner.x1, outer.x1);
  const double iy1 = std::min(inner.y1, outer.y1);
  if (ix1 <= ix0 || iy1 <= iy0) return 0.0;
  const double ia = (ix1 - ix0) * (iy1 - iy0);
  const double a = inner.area();
  return a > 1e-6 ? (ia / a) : 0.0;
}

RectD rectUnion(const RectD& a, const RectD& b) {
  return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
}

std::string trimUtf8(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && static_cast<unsigned char>(s[b]) <= ' ') ++b;
  while (e > b && static_cast<unsigned char>(s[e - 1]) <= ' ') --e;
  return s.substr(b, e - b);
}

size_t countCodepoints(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80 && c > ' ') ++n;
  }
  return n;
}

std::string cpToUtf8Doc(unsigned int cp) {
  std::string o;
  if (cp < 0x80) {
    o.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    o.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    o.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    o.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    o.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return o;
}

std::string rgbToHex(unsigned int r, unsigned int g, unsigned int b) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%02X%02X%02X", r & 0xFFu, g & 0xFFu, b & 0xFFu);
  return std::string(buf);
}

bool parseNumericLabel(const std::string& raw, double& outVal, bool* isPercent = nullptr) {
  std::string s = trimUtf8(raw);
  if (s.empty()) return false;
  bool pct = false;
  if (!s.empty() && s.back() == '%') {
    pct = true;
    s.pop_back();
    s = trimUtf8(s);
  }
  if (s.size() >= 2 && static_cast<unsigned char>(s[0]) == 0xC2 &&
      static_cast<unsigned char>(s[1]) == 0xA5) {
    s = s.substr(2);
  } else if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF &&
             static_cast<unsigned char>(s[1]) == 0xBF &&
             static_cast<unsigned char>(s[2]) == 0xA5) {
    s = s.substr(3);
  } else if (!s.empty() && (s[0] == '$' || s[0] == '+')) {
    s = s.substr(1);
  }
  std::string clean;
  clean.reserve(s.size());
  bool hasDigit = false;
  for (char c : s) {
    if (c == ',' || c == ' ') continue;
    if ((c >= '0' && c <= '9') || c == '.' || c == '-') {
      if (c >= '0' && c <= '9') hasDigit = true;
      clean.push_back(c);
    } else {
      return false;
    }
  }
  if (!hasDigit) return false;
  char* endPtr = nullptr;
  const double v = std::strtod(clean.c_str(), &endPtr);
  if (!endPtr || *endPtr != '\0' || !std::isfinite(v)) return false;
  outVal = v;
  if (isPercent) *isPercent = pct;
  return true;
}

bool extractPercentFromText(const std::string& raw, double& outPct, std::string& outLabel) {
  const size_t p = raw.find('%');
  if (p == std::string::npos || p == 0) return false;
  size_t start = p;
  while (start > 0 &&
         ((raw[start - 1] >= '0' && raw[start - 1] <= '9') || raw[start - 1] == '.')) {
    --start;
  }
  if (start == p) return false;
  const std::string numStr = raw.substr(start, p - start);
  char* endPtr = nullptr;
  const double v = std::strtod(numStr.c_str(), &endPtr);
  if (!endPtr || *endPtr != '\0' || !std::isfinite(v) || v <= 0.0 || v > 100.0) return false;
  outPct = v;
  std::string left = trimUtf8(raw.substr(0, start));
  std::string right = trimUtf8(raw.substr(p + 1));
  auto stripPunct = [](std::string t) {
    while (!t.empty() && (t.back() == '(' || t.back() == ':' || t.back() == '-' || t.back() == ' '))
      t.pop_back();
    while (!t.empty() &&
           (t.front() == ')' || t.front() == ':' || t.front() == '-' || t.front() == ' '))
      t.erase(t.begin());
    return trimUtf8(t);
  };
  left = stripPunct(left);
  right = stripPunct(right);
  outLabel = !left.empty() ? left : right;
  return true;
}

struct TextLine {
  RectD box;
  double fontSize = 10.5;
  bool bold = false;
  std::string text;
  std::vector<DocRun> runs;
};

struct VectorBar {
  RectD box;
  unsigned int r = 68;
  unsigned int g = 114;
  unsigned int b = 196;
};

struct PageBlockItem {
  double sortY = 0.0;
  double sortX = 0.0;
  RectD box;
  DocBlock block;
  int readingOrder = -1;
};

bool encodeMatToPng(const cv::Mat& bgr, std::vector<uint8_t>& out) {
  if (bgr.empty()) return false;
  return cv::imencode(".png", bgr, out);
}

// ---------------------------------------------------------------------------
// Chart Data Extraction (Vector + CV + Text Labels -> Editable Word Chart)
// ---------------------------------------------------------------------------

DocChart tryExtractEditableChart(const RectD& region, const std::vector<TextLine>& labels,
                                 const std::vector<VectorBar>& vecBars, const cv::Mat& cropBgr,
                                 double widthIn, double heightIn, bool hasCartesianAxisLines) {
  DocChart chart;
  chart.widthIn = widthIn;
  chart.heightIn = heightIn;
  encodeMatToPng(cropBgr, chart.fallbackPng);

  if (region.w() < 40.0 || region.h() < 40.0) return chart;

  // 1) Collect candidate bars: prefer exact PDF vector bars; otherwise detect colored bars via CV
  std::vector<VectorBar> rawBars = vecBars;
  if (rawBars.size() < 2 && !cropBgr.empty() && cropBgr.cols >= 80 && cropBgr.rows >= 60) {
    cv::Mat hsv;
    cv::cvtColor(cropBgr, hsv, cv::COLOR_BGR2HSV);
    cv::Mat satMask;
    cv::inRange(hsv, cv::Scalar(0, 55, 45), cv::Scalar(180, 255, 245), satMask);
    cv::Mat kOpen = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(satMask, satMask, cv::MORPH_OPEN, kOpen);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(satMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double sx = region.w() / static_cast<double>(cropBgr.cols);
    const double sy = region.h() / static_cast<double>(cropBgr.rows);
    for (const auto& cnt : contours) {
      const cv::Rect rc = cv::boundingRect(cnt);
      if (rc.width < 6 || rc.height < 6) continue;
      if (rc.width > cropBgr.cols * 0.65 && rc.height > cropBgr.rows * 0.65) continue;
      const double area = cv::contourArea(cnt);
      const double fillRatio =
          area / std::max(1.0, static_cast<double>(rc.width) * static_cast<double>(rc.height));
      if (fillRatio < 0.72) continue;
      const cv::Scalar meanBgr = cv::mean(cropBgr(rc), satMask(rc));
      VectorBar vb;
      vb.box = {region.x0 + rc.x * sx, region.y0 + rc.y * sy,
                region.x0 + (rc.x + rc.width) * sx, region.y0 + (rc.y + rc.height) * sy};
      vb.b = static_cast<unsigned int>(std::clamp(std::round(meanBgr[0]), 0.0, 255.0));
      vb.g = static_cast<unsigned int>(std::clamp(std::round(meanBgr[1]), 0.0, 255.0));
      vb.r = static_cast<unsigned int>(std::clamp(std::round(meanBgr[2]), 0.0, 255.0));
      rawBars.push_back(vb);
    }
  }

  // Separate small square legend swatches from actual data bars, and capture legend series names.
  struct LegendSwatch {
    unsigned int r = 0, g = 0, b = 0;
    std::string name;
    RectD box;
  };
  std::vector<LegendSwatch> legendEntries;
  std::vector<VectorBar> bars;
  const double maxSwatchW = std::max(16.0, region.w() * 0.052);
  const double maxSwatchH = std::max(16.0, region.h() * 0.068);

  for (const auto& vb : rawBars) {
    const double bw = vb.box.w();
    const double bh = vb.box.h();
    const double aspect = (bh > 1e-6) ? (bw / bh) : 99.0;
    const bool smallSquare =
        (bw <= maxSwatchW && bh <= maxSwatchH && aspect >= 0.45 && aspect <= 2.4);
    const bool lineSwatch = (bw >= 7.0 && bw <= 28.0 && bh <= 4.5);
    if (smallSquare || lineSwatch) {
      std::string legName;
      double bestDx = 1e9;
      for (const auto& tl : labels) {
        if (tl.text.find('%') != std::string::npos) continue;
        const double dx = tl.box.x0 - vb.box.x1;
        const double dy = std::fabs(tl.box.cy() - vb.box.cy());
        if (dx >= -4.0 && dx <= std::max(28.0, region.w() * 0.08) &&
            dy <= std::max(8.0, bh * 1.1) && dx < bestDx) {
          bestDx = dx;
          legName = tl.text;
        }
      }
      if (!legName.empty()) {
        legendEntries.push_back({vb.r, vb.g, vb.b, legName, vb.box});
      }
      // Small square swatches are never data bars.
      continue;
    }
    bars.push_back(vb);
  }

  auto resolveSeriesName = [&](unsigned int cr, unsigned int cg, unsigned int cb, size_t fallbackIdx) {
    int bestDist2 = 52 * 52;
    std::string matched;
    for (const auto& le : legendEntries) {
      const int dr = static_cast<int>(cr) - static_cast<int>(le.r);
      const int dg = static_cast<int>(cg) - static_cast<int>(le.g);
      const int db = static_cast<int>(cb) - static_cast<int>(le.b);
      const int d2 = dr * dr + dg * dg + db * db;
      if (d2 < bestDist2) {
        bestDist2 = d2;
        matched = le.name;
      }
    }
    return matched.empty() ? ("系列" + std::to_string(fallbackIdx + 1)) : matched;
  };

  auto isLegendLabel = [&](const TextLine& tl) {
    for (const auto& le : legendEntries) {
      if (tl.text == le.name && std::fabs(tl.box.cy() - le.box.cy()) <= std::max(10.0, le.box.h() * 1.2) &&
          tl.box.x0 >= le.box.x0 - 4.0 && tl.box.x0 <= le.box.x1 + std::max(32.0, region.w() * 0.10)) {
        return true;
      }
    }
    return false;
  };

  // Find chart title: wide/centered non-numeric text near the top of the region
  std::string detectedTitle;
  double titleBottomY = region.y0;
  for (const auto& tl : labels) {
    if (tl.box.y0 > region.y0 + region.h() * 0.22) continue;
    if (isLegendLabel(tl)) continue;
    double dummy = 0.0;
    if (parseNumericLabel(tl.text, dummy)) continue;
    if (std::fabs(tl.box.cx() - region.cx()) < region.w() * 0.30 && tl.text.size() >= 2) {
      if (detectedTitle.empty() || tl.fontSize > 11.0) {
        detectedTitle = tl.text;
        titleBottomY = std::max(titleBottomY, tl.box.y1);
      }
    }
  }

  // Check if the region clearly carries a Cartesian Y-axis numeric scale on the left
  // (prevents percentage line/bar charts from being misclassified as Pie charts).
  bool hasLeftMonotonicYAxis = false;
  {
    struct ProbeTick {
      double y = 0.0;
      double v = 0.0;
    };
    std::vector<ProbeTick> leftTicks;
    for (const auto& tl : labels) {
      if (tl.box.x1 <= region.x0 + region.w() * 0.24 && tl.box.cy() > titleBottomY) {
        double v = 0.0;
        if (parseNumericLabel(tl.text, v)) leftTicks.push_back({tl.box.cy(), v});
      }
    }
    std::sort(leftTicks.begin(), leftTicks.end(),
              [](const ProbeTick& a, const ProbeTick& b) { return a.y < b.y; });
    if (leftTicks.size() >= 2 &&
        (leftTicks.back().y - leftTicks.front().y) > region.h() * 0.22 &&
        leftTicks.front().v > leftTicks.back().v) {
      hasLeftMonotonicYAxis = true;
    }
  }

  // 2) Try VERTICAL COLUMN CHART (bars sharing a common bottom baseline y1)
  if (bars.size() >= 2) {
    double bestBaseY = 0.0;
    std::vector<VectorBar> bestBars;
    const double baseTol = std::max(3.0, region.h() * 0.035);
    for (const auto& ref : bars) {
      if (ref.box.w() > region.w() * 0.45) continue;
      if (ref.box.h() < region.h() * 0.05) continue;
      std::vector<VectorBar> group;
      double maxH = 0.0;
      for (const auto& b : bars) {
        if (b.box.w() > region.w() * 0.45) continue;
        if (std::fabs(b.box.y1 - ref.box.y1) <= baseTol && b.box.h() >= region.h() * 0.03) {
          group.push_back(b);
          maxH = std::max(maxH, b.box.h());
        }
      }
      if (maxH >= region.h() * 0.08 && group.size() > bestBars.size()) {
        bestBars = std::move(group);
        bestBaseY = ref.box.y1;
      }
    }

    if (bestBars.size() >= 2) {
      std::sort(bestBars.begin(), bestBars.end(),
                [](const VectorBar& a, const VectorBar& b) { return a.box.cx() < b.box.cx(); });

      const double plotX0 = bestBars.front().box.x0;
      const double plotX1 = bestBars.back().box.x1;

      struct AxisTick {
        double pos = 0.0;
        double val = 0.0;
      };
      std::vector<AxisTick> yTicks;
      for (const auto& tl : labels) {
        if (tl.box.x1 <= plotX0 + region.w() * 0.04 && tl.box.cy() >= titleBottomY - 2.0 &&
            tl.box.cy() <= bestBaseY + region.h() * 0.06) {
          double v = 0.0;
          if (parseNumericLabel(tl.text, v)) yTicks.push_back({tl.box.cy(), v});
        }
      }
      std::sort(yTicks.begin(), yTicks.end(),
                [](const AxisTick& a, const AxisTick& b) { return a.pos < b.pos; });

      bool hasYScale = false;
      double scaleSlope = 0.0;
      double scaleBaseVal = 0.0;
      if (yTicks.size() >= 2 && std::fabs(yTicks.back().pos - yTicks.front().pos) > 10.0) {
        const double dy = yTicks.back().pos - yTicks.front().pos;
        const double dv = yTicks.front().val - yTicks.back().val;
        if (dv > 0.0) {
          scaleSlope = dv / dy;
          scaleBaseVal = yTicks.back().val + (yTicks.back().pos - bestBaseY) * scaleSlope;
          hasYScale = true;
        }
      }

      struct ColorCluster {
        unsigned int r = 0, g = 0, b = 0;
        std::vector<VectorBar> items;
      };
      std::vector<ColorCluster> colorClusters;
      for (const auto& vb : bestBars) {
        bool matched = false;
        for (auto& cc : colorClusters) {
          const int dr = static_cast<int>(vb.r) - static_cast<int>(cc.r);
          const int dg = static_cast<int>(vb.g) - static_cast<int>(cc.g);
          const int db = static_cast<int>(vb.b) - static_cast<int>(cc.b);
          if (dr * dr + dg * dg + db * db < 38 * 38) {
            cc.items.push_back(vb);
            matched = true;
            break;
          }
        }
        if (!matched && colorClusters.size() < 6) {
          colorClusters.push_back({vb.r, vb.g, vb.b, {vb}});
        }
      }

      std::vector<TextLine> xLabels;
      for (const auto& tl : labels) {
        if (isLegendLabel(tl)) continue;
        if (tl.box.y0 >= bestBaseY - 2.0 && tl.box.y0 <= bestBaseY + region.h() * 0.22 &&
            tl.box.cx() >= plotX0 - region.w() * 0.12 && tl.box.cx() <= plotX1 + region.w() * 0.12) {
          xLabels.push_back(tl);
        }
      }
      std::sort(xLabels.begin(), xLabels.end(),
                [](const TextLine& a, const TextLine& b) { return a.box.cx() < b.box.cx(); });
      // If multiple rows of text sit below bestBaseY (e.g. X ticks + X-axis title), keep the top row closest to bestBaseY
      if (xLabels.size() > 2) {
        double minY0 = 1e18;
        for (const auto& xl : xLabels) minY0 = std::min(minY0, xl.box.y0);
        std::vector<TextLine> topRow;
        for (const auto& xl : xLabels) {
          if (xl.box.y0 <= minY0 + std::max(8.0, xl.fontSize * 0.9)) topRow.push_back(xl);
        }
        if (topRow.size() >= 2) xLabels = std::move(topRow);
      }

      auto findDirectBarValue = [&](const VectorBar& vb, double& outVal) -> bool {
        double bestD = 1e9;
        bool found = false;
        for (const auto& tl : labels) {
          if (isLegendLabel(tl)) continue;
          if (tl.box.cy() > vb.box.y0 + vb.box.h() * 0.35) continue;
          if (tl.box.y1 < vb.box.y0 - region.h() * 0.14) continue;
          if (std::fabs(tl.box.cx() - vb.box.cx()) > std::max(vb.box.w() * 1.15, 14.0)) continue;
          double v = 0.0;
          if (parseNumericLabel(tl.text, v)) {
            const double d = std::fabs(tl.box.cx() - vb.box.cx()) + std::fabs(vb.box.y0 - tl.box.y1);
            if (d < bestD) {
              bestD = d;
              outVal = v;
              found = true;
            }
          }
        }
        return found;
      };

      size_t nCats = 0;
      for (const auto& cc : colorClusters) nCats = std::max(nCats, cc.items.size());
      if (nCats >= 2 && (hasYScale || !labels.empty())) {
        int resolvedCount = 0;
        int totalBars = 0;
        chart.type = ChartType::Bar;
        chart.title = detectedTitle;
        chart.categories.clear();
        chart.series.clear();

        std::vector<double> catX;
        if (xLabels.size() == nCats) {
          for (const auto& xl : xLabels) {
            chart.categories.push_back(xl.text);
            catX.push_back(xl.box.cx());
          }
        } else {
          const auto& primary = *std::max_element(
              colorClusters.begin(), colorClusters.end(),
              [](const ColorCluster& a, const ColorCluster& b) { return a.items.size() < b.items.size(); });
          for (size_t i = 0; i < primary.items.size(); ++i) {
            const double cx = primary.items[i].box.cx();
            catX.push_back(cx);
            std::string lbl;
            double bestD = 1e9;
            for (const auto& xl : xLabels) {
              const double d = std::fabs(xl.box.cx() - cx);
              if (d < bestD &&
                  d < std::max(28.0, (plotX1 - plotX0) / std::max(1.0, static_cast<double>(nCats)) * 0.75)) {
                bestD = d;
                lbl = xl.text;
              }
            }
            chart.categories.push_back(lbl.empty() ? ("项目" + std::to_string(i + 1)) : lbl);
          }
        }

        for (size_t s = 0; s < colorClusters.size(); ++s) {
          const auto& cc = colorClusters[s];
          if (cc.items.empty()) continue;
          ChartSeries ser;
          ser.name = resolveSeriesName(cc.r, cc.g, cc.b, s);
          ser.hexColor = rgbToHex(cc.r, cc.g, cc.b);
          ser.values.assign(catX.size(), 0.0);

          for (const auto& vb : cc.items) {
            size_t bestIdx = 0;
            double bestD = 1e9;
            for (size_t i = 0; i < catX.size(); ++i) {
              const double d = std::fabs(vb.box.cx() - catX[i]);
              if (d < bestD) {
                bestD = d;
                bestIdx = i;
              }
            }
            ++totalBars;
            double val = 0.0;
            if (findDirectBarValue(vb, val)) {
              ser.values[bestIdx] = val;
              ++resolvedCount;
            } else if (hasYScale) {
              val = scaleBaseVal + (bestBaseY - vb.box.y0) * scaleSlope;
              ser.values[bestIdx] = std::round(val * 100.0) / 100.0;
              ++resolvedCount;
            }
          }
          chart.series.push_back(std::move(ser));
        }

        if (totalBars > 0 && resolvedCount == totalBars) {
          chart.confidence = hasYScale ? 0.85 : 0.78;
          return chart;
        }
        chart.categories.clear();
        chart.series.clear();
      }
    }
  }

  // 3) Try HORIZONTAL BAR CHART (ChartType::BarHoriz: bars sharing a common left baseline x0)
  if (bars.size() >= 2) {
    double bestBaseX = 0.0;
    std::vector<VectorBar> bestHBars;
    const double baseTolX = std::max(3.0, region.w() * 0.035);
    for (const auto& ref : bars) {
      if (ref.box.h() > region.h() * 0.38) continue;
      if (ref.box.w() < region.w() * 0.05) continue;
      std::vector<VectorBar> group;
      double maxW = 0.0;
      for (const auto& b : bars) {
        if (b.box.h() > region.h() * 0.38) continue;
        if (std::fabs(b.box.x0 - ref.box.x0) <= baseTolX && b.box.w() >= region.w() * 0.03) {
          group.push_back(b);
          maxW = std::max(maxW, b.box.w());
        }
      }
      if (maxW >= region.w() * 0.08 && group.size() > bestHBars.size()) {
        bestHBars = std::move(group);
        bestBaseX = ref.box.x0;
      }
    }

    if (bestHBars.size() >= 2) {
      std::sort(bestHBars.begin(), bestHBars.end(),
                [](const VectorBar& a, const VectorBar& b) { return a.box.cy() < b.box.cy(); });
      const double plotY0 = bestHBars.front().box.y0;
      const double plotY1 = bestHBars.back().box.y1;

      struct AxisTickX {
        double pos = 0.0;
        double val = 0.0;
      };
      std::vector<AxisTickX> xTicks;
      for (const auto& tl : labels) {
        if (tl.box.y0 >= plotY1 - 4.0 && tl.box.cx() >= bestBaseX - region.w() * 0.05) {
          double v = 0.0;
          if (parseNumericLabel(tl.text, v)) xTicks.push_back({tl.box.cx(), v});
        }
      }
      std::sort(xTicks.begin(), xTicks.end(),
                [](const AxisTickX& a, const AxisTickX& b) { return a.pos < b.pos; });

      bool hasXScale = false;
      double scaleSlopeX = 0.0;
      double scaleBaseValX = 0.0;
      if (xTicks.size() >= 2 && (xTicks.back().pos - xTicks.front().pos) > 12.0) {
        const double dx = xTicks.back().pos - xTicks.front().pos;
        const double dv = xTicks.back().val - xTicks.front().val;
        if (dv > 0.0) {
          scaleSlopeX = dv / dx;
          scaleBaseValX = xTicks.front().val + (bestBaseX - xTicks.front().pos) * scaleSlopeX;
          hasXScale = true;
        }
      }

      struct ColorClusterH {
        unsigned int r = 0, g = 0, b = 0;
        std::vector<VectorBar> items;
      };
      std::vector<ColorClusterH> colorClusters;
      for (const auto& vb : bestHBars) {
        bool matched = false;
        for (auto& cc : colorClusters) {
          const int dr = static_cast<int>(vb.r) - static_cast<int>(cc.r);
          const int dg = static_cast<int>(vb.g) - static_cast<int>(cc.g);
          const int db = static_cast<int>(vb.b) - static_cast<int>(cc.b);
          if (dr * dr + dg * dg + db * db < 38 * 38) {
            cc.items.push_back(vb);
            matched = true;
            break;
          }
        }
        if (!matched && colorClusters.size() < 6) {
          colorClusters.push_back({vb.r, vb.g, vb.b, {vb}});
        }
      }

      std::vector<TextLine> yCatLabels;
      for (const auto& tl : labels) {
        if (isLegendLabel(tl)) continue;
        if (tl.box.x1 <= bestBaseX + 4.0 &&
            tl.box.cy() >= plotY0 - region.h() * 0.08 &&
            tl.box.cy() <= plotY1 + region.h() * 0.08) {
          yCatLabels.push_back(tl);
        }
      }
      std::sort(yCatLabels.begin(), yCatLabels.end(),
                [](const TextLine& a, const TextLine& b) { return a.box.cy() < b.box.cy(); });

      auto findDirectHBarValue = [&](const VectorBar& vb, double& outVal) -> bool {
        double bestD = 1e9;
        bool found = false;
        for (const auto& tl : labels) {
          if (isLegendLabel(tl)) continue;
          if (tl.box.cx() < vb.box.x1 - vb.box.w() * 0.25) continue;
          if (tl.box.x0 > vb.box.x1 + region.w() * 0.16) continue;
          if (std::fabs(tl.box.cy() - vb.box.cy()) > std::max(vb.box.h() * 1.1, 12.0)) continue;
          double v = 0.0;
          if (parseNumericLabel(tl.text, v)) {
            const double d = std::fabs(tl.box.cy() - vb.box.cy()) + std::fabs(tl.box.x0 - vb.box.x1);
            if (d < bestD) {
              bestD = d;
              outVal = v;
              found = true;
            }
          }
        }
        return found;
      };

      size_t nCats = 0;
      for (const auto& cc : colorClusters) nCats = std::max(nCats, cc.items.size());
      if (nCats >= 2 && (hasXScale || !labels.empty())) {
        int resolvedCount = 0;
        int totalBars = 0;
        chart.type = ChartType::BarHoriz;
        chart.title = detectedTitle;
        chart.categories.clear();
        chart.series.clear();

        std::vector<double> catY;
        if (yCatLabels.size() == nCats) {
          for (const auto& yl : yCatLabels) {
            chart.categories.push_back(yl.text);
            catY.push_back(yl.box.cy());
          }
        } else {
          const auto& primary = *std::max_element(
              colorClusters.begin(), colorClusters.end(),
              [](const ColorClusterH& a, const ColorClusterH& b) { return a.items.size() < b.items.size(); });
          for (size_t i = 0; i < primary.items.size(); ++i) {
            const double cy = primary.items[i].box.cy();
            catY.push_back(cy);
            std::string lbl;
            double bestD = 1e9;
            for (const auto& yl : yCatLabels) {
              const double d = std::fabs(yl.box.cy() - cy);
              if (d < bestD && d < std::max(24.0, (plotY1 - plotY0) / std::max(1.0, static_cast<double>(nCats)) * 0.75)) {
                bestD = d;
                lbl = yl.text;
              }
            }
            chart.categories.push_back(lbl.empty() ? ("项目" + std::to_string(i + 1)) : lbl);
          }
        }

        for (size_t s = 0; s < colorClusters.size(); ++s) {
          const auto& cc = colorClusters[s];
          if (cc.items.empty()) continue;
          ChartSeries ser;
          ser.name = resolveSeriesName(cc.r, cc.g, cc.b, s);
          ser.hexColor = rgbToHex(cc.r, cc.g, cc.b);
          ser.values.assign(catY.size(), 0.0);

          for (const auto& vb : cc.items) {
            size_t bestIdx = 0;
            double bestD = 1e9;
            for (size_t i = 0; i < catY.size(); ++i) {
              const double d = std::fabs(vb.box.cy() - catY[i]);
              if (d < bestD) {
                bestD = d;
                bestIdx = i;
              }
            }
            ++totalBars;
            double val = 0.0;
            if (findDirectHBarValue(vb, val)) {
              ser.values[bestIdx] = val;
              ++resolvedCount;
            } else if (hasXScale) {
              val = scaleBaseValX + (vb.box.x1 - bestBaseX) * scaleSlopeX;
              ser.values[bestIdx] = std::round(val * 100.0) / 100.0;
              ++resolvedCount;
            }
          }
          chart.series.push_back(std::move(ser));
        }

        if (totalBars > 0 && resolvedCount == totalBars) {
          chart.confidence = hasXScale ? 0.84 : 0.76;
          return chart;
        }
        chart.categories.clear();
        chart.series.clear();
      }
    }
  }

  // 4) Try LINE CHART (when Y-axis numeric scale OR Cartesian axes + direct marker labels exist)
  if (!cropBgr.empty() && cropBgr.cols >= 100 && cropBgr.rows >= 80 && labels.size() >= 5) {
    struct Tick {
      double pos = 0.0;
      double val = 0.0;
    };
    std::vector<Tick> yTicks;
    for (const auto& tl : labels) {
      if (tl.box.x1 <= region.x0 + region.w() * 0.24 && tl.box.cy() > titleBottomY) {
        double v = 0.0;
        if (parseNumericLabel(tl.text, v)) yTicks.push_back({tl.box.cy(), v});
      }
    }
    std::sort(yTicks.begin(), yTicks.end(),
              [](const Tick& a, const Tick& b) { return a.pos < b.pos; });

    const bool hasYScale =
        (yTicks.size() >= 2 && (yTicks.back().pos - yTicks.front().pos) > region.h() * 0.22 &&
         yTicks.front().val > yTicks.back().val);

    double yTop = hasYScale ? yTicks.front().pos : (titleBottomY + 4.0);
    double yBot = hasYScale ? yTicks.back().pos : (region.y0 + region.h() * 0.82);
    const double vTop = hasYScale ? yTicks.front().val : 100.0;
    const double vBot = hasYScale ? yTicks.back().val : 0.0;

    std::vector<TextLine> xLabels;
    if (hasYScale) {
      for (const auto& tl : labels) {
        if (isLegendLabel(tl)) continue;
        if (tl.box.y0 >= yBot - 4.0 && tl.box.x0 >= region.x0 + region.w() * 0.14) {
          xLabels.push_back(tl);
        }
      }
    } else if (hasCartesianAxisLines) {
      double maxTextCy = -1e9;
      for (const auto& tl : labels) {
        if (isLegendLabel(tl) || tl.text == detectedTitle) continue;
        double dv = 0.0;
        if (parseNumericLabel(tl.text, dv)) continue;
        if (tl.box.cy() > region.y0 + region.h() * 0.55) {
          maxTextCy = std::max(maxTextCy, tl.box.cy());
        }
      }
      if (maxTextCy > -1e8) {
        double minCatTop = region.y1;
        for (const auto& tl : labels) {
          if (isLegendLabel(tl) || tl.text == detectedTitle) continue;
          double dv = 0.0;
          if (parseNumericLabel(tl.text, dv)) continue;
          if (std::fabs(tl.box.cy() - maxTextCy) <= 10.0) {
            xLabels.push_back(tl);
            minCatTop = std::min(minCatTop, tl.box.y0);
          }
        }
        yBot = std::max(yTop + 20.0, minCatTop - 4.0);
      }
    }
    std::sort(xLabels.begin(), xLabels.end(),
              [](const TextLine& a, const TextLine& b) { return a.box.cx() < b.box.cx(); });

    if (hasYScale || (hasCartesianAxisLines && xLabels.size() >= 3)) {

      if (xLabels.size() >= 3 && xLabels.size() <= 24) {
        cv::Mat hsv;
        cv::cvtColor(cropBgr, hsv, cv::COLOR_BGR2HSV);
        cv::Mat mask;
        cv::inRange(hsv, cv::Scalar(0, 70, 40), cv::Scalar(180, 255, 240), mask);

        const double pxPerUnitX = static_cast<double>(cropBgr.cols) / region.w();
        const double pxPerUnitY = static_cast<double>(cropBgr.rows) / region.h();
        const int pyTop =
            std::clamp(static_cast<int>(std::round((yTop - region.y0) * pxPerUnitY)), 0, cropBgr.rows - 1);
        const int pyBot =
            std::clamp(static_cast<int>(std::round((yBot - region.y0) * pxPerUnitY)), pyTop + 1, cropBgr.rows - 1);

        // Multi-series line chart extraction using legend swatch colors
        if (legendEntries.size() >= 2 && hasYScale) {
          std::vector<ChartSeries> multiSeries;
          bool allSeriesOk = true;
          const int maxDxM = std::max(4, static_cast<int>(std::round(7.0 * pxPerUnitX)));
          for (const auto& le : legendEntries) {
            ChartSeries ms;
            ms.name = le.name;
            ms.hexColor = rgbToHex(le.r, le.g, le.b);
            int mHits = 0;
            for (const auto& xl : xLabels) {
              const int px = std::clamp(
                  static_cast<int>(std::round((xl.box.cx() - region.x0) * pxPerUnitX)), 0,
                  cropBgr.cols - 1);
              std::vector<int> ys;
              for (int absDx = 0; absDx <= maxDxM && ys.empty(); ++absDx) {
                for (int sign = -1; sign <= 1 && ys.empty(); sign += (absDx == 0 ? 3 : 2)) {
                  const int cx = px + sign * absDx;
                  if (cx < 0 || cx >= cropBgr.cols) continue;
                  for (int y = pyTop; y <= pyBot; ++y) {
                    if (mask.at<uint8_t>(y, cx) == 0) continue;
                    const cv::Vec3b bgr = cropBgr.at<cv::Vec3b>(y, cx);
                    const int dr = static_cast<int>(bgr[2]) - static_cast<int>(le.r);
                    const int dg = static_cast<int>(bgr[1]) - static_cast<int>(le.g);
                    const int db = static_cast<int>(bgr[0]) - static_cast<int>(le.b);
                    if (dr * dr + dg * dg + db * db <= 65 * 65) ys.push_back(y);
                  }
                }
              }
              if (!ys.empty()) {
                const int medY = ys[ys.size() / 2];
                const double docY = region.y0 + medY / pxPerUnitY;
                const double ratio = (yBot - docY) / std::max(1.0, yBot - yTop);
                const double val = vBot + ratio * (vTop - vBot);
                ms.values.push_back(std::round(val * 100.0) / 100.0);
                ++mHits;
              }
            }
            if (mHits == static_cast<int>(xLabels.size()) && mHits >= 3) {
              multiSeries.push_back(std::move(ms));
            } else {
              allSeriesOk = false;
              break;
            }
          }
          if (allSeriesOk && multiSeries.size() >= 2) {
            chart.type = ChartType::Line;
            chart.title = detectedTitle;
            for (const auto& xl : xLabels) chart.categories.push_back(xl.text);
            chart.series = std::move(multiSeries);
            chart.confidence = 0.78;
            return chart;
          }
        }

        ChartSeries ser;
        ser.name = legendEntries.size() == 1 ? legendEntries[0].name : "趋势";
        int hits = 0;
        bool multiSeriesAmbiguity = (legendEntries.size() > 1);
        double sumR = 0, sumG = 0, sumB = 0;

        const int maxDx = std::max(4, static_cast<int>(std::round(7.0 * pxPerUnitX)));
        for (const auto& xl : xLabels) {
          const int px =
              std::clamp(static_cast<int>(std::round((xl.box.cx() - region.x0) * pxPerUnitX)), 0, cropBgr.cols - 1);
          std::vector<int> ys;
          for (int absDx = 0; absDx <= maxDx && ys.empty(); ++absDx) {
            for (int sign = -1; sign <= 1 && ys.empty(); sign += (absDx == 0 ? 3 : 2)) {
              const int cx = px + sign * absDx;
              if (cx < 0 || cx >= cropBgr.cols) continue;
              for (int y = pyTop; y <= pyBot; ++y) {
                if (mask.at<uint8_t>(y, cx) > 0) {
                  ys.push_back(y);
                  const cv::Vec3b bgr = cropBgr.at<cv::Vec3b>(y, cx);
                  sumB += bgr[0];
                  sumG += bgr[1];
                  sumR += bgr[2];
                }
              }
            }
          }
          if (!ys.empty()) {
            // If two widely separated colored strokes exist at the same X, do not average them
            // into a fabricated midpoint series; fall back to high-DPI PNG instead.
            if (ys.back() - ys.front() > std::max(14, static_cast<int>((pyBot - pyTop) * 0.18))) {
              multiSeriesAmbiguity = true;
              break;
            }
            const int medY = ys[ys.size() / 2];
            const double docY = region.y0 + medY / pxPerUnitY;

            // Prefer an explicit numeric data label printed near the marker (docX, docY)
            double directVal = 0.0;
            bool haveDirect = false;
            double bestLabelDist = 1e9;
            for (const auto& tl : labels) {
              if (isLegendLabel(tl)) continue;
              if (tl.box.y0 >= yBot - 4.0 || (hasYScale && tl.box.x1 <= region.x0 + region.w() * 0.22)) continue;
              double lv = 0.0;
              if (!parseNumericLabel(tl.text, lv)) continue;
              const double d = std::hypot(tl.box.cx() - xl.box.cx(), tl.box.cy() - docY);
              if (d < bestLabelDist && d <= std::max(24.0, region.h() * 0.14)) {
                bestLabelDist = d;
                directVal = lv;
                haveDirect = true;
              }
            }

            if (haveDirect) {
              ser.values.push_back(directVal);
              ++hits;
            } else if (hasYScale) {
              const double ratio = (yBot - docY) / std::max(1.0, yBot - yTop);
              const double val = vBot + ratio * (vTop - vBot);
              ser.values.push_back(std::round(val * 100.0) / 100.0);
              ++hits;
            }
          }
        }

        // Require EVERY X category to resolve cleanly (never fabricate 0.0 for missing points).
        if (!multiSeriesAmbiguity && hits == static_cast<int>(xLabels.size()) && hits >= 3) {
          chart.type = ChartType::Line;
          chart.title = detectedTitle;
          for (const auto& xl : xLabels) chart.categories.push_back(xl.text);
          const double denom = std::max(1.0, static_cast<double>(hits));
          ser.hexColor = rgbToHex(static_cast<unsigned int>(sumR / denom),
                                  static_cast<unsigned int>(sumG / denom),
                                  static_cast<unsigned int>(sumB / denom));
          chart.series.push_back(std::move(ser));
          chart.confidence = 0.72;
          return chart;
        }
      }
    }
  }

  // 5) Try PIE CHART when there is NO Cartesian X/Y axis scale (bar/line checks already ran above)
  if (!hasLeftMonotonicYAxis && !hasCartesianAxisLines) {
    struct PieSlice {
      std::string label;
      double pct = 0.0;
      RectD box;
    };
    std::vector<PieSlice> slices;
    for (const auto& tl : labels) {
      double pct = 0.0;
      std::string lbl;
      if (extractPercentFromText(tl.text, pct, lbl)) {
        if (lbl.empty()) {
          double bestDist = 1e9;
          for (const auto& other : labels) {
            if (&other == &tl) continue;
            double dval = 0.0;
            if (parseNumericLabel(other.text, dval)) continue;
            if (other.text == detectedTitle) continue;
            const double dist = std::hypot(other.box.cx() - tl.box.cx(), other.box.cy() - tl.box.cy());
            if (dist < bestDist && dist < std::max(region.w(), region.h()) * 0.25) {
              bestDist = dist;
              lbl = other.text;
            }
          }
        }
        slices.push_back(
            {lbl.empty() ? ("类别" + std::to_string(slices.size() + 1)) : lbl, pct, tl.box});
      }
    }
    if (slices.size() >= 2 && slices.size() <= 16) {
      double pctSum = 0.0;
      for (const auto& s : slices) pctSum += s.pct;
      if (pctSum >= 78.0 && pctSum <= 122.0) {
        chart.type = ChartType::Pie;
        chart.title = detectedTitle;
        ChartSeries ser;
        ser.name = "占比";
        for (const auto& s : slices) {
          chart.categories.push_back(s.label);
          ser.values.push_back(s.pct);
        }
        chart.series.push_back(std::move(ser));
        chart.confidence = (pctSum >= 92.0 && pctSum <= 108.0) ? 0.85 : 0.65;
        return chart;
      }
    }
  }

  return chart;
}

// ---------------------------------------------------------------------------
// Electronic PDF Page Analyzer (PDFium text + vector objects + images)
// ---------------------------------------------------------------------------

bool hasExplicitBoldFontToken(const std::string& lowerFontName) {
  static const char* kBoldTokens[] = {
      "bold", "-bd", "_bd", ",bd", "black", "heavy", "semibold", "demibold", "extrabold", "ultrabold",
  };
  for (const char* tok : kBoldTokens) {
    if (lowerFontName.find(tok) != std::string::npos) return true;
  }
  return false;
}

bool hasExplicitItalicFontToken(const std::string& lowerFontName) {
  static const char* kItalicTokens[] = {
      "italic", "oblique", "slanted", "-it", "_it", ",it", "boldit", "regularit",
  };
  for (const char* tok : kItalicTokens) {
    if (lowerFontName.find(tok) != std::string::npos) return true;
  }
  return false;
}

std::string extractMeaningfulTextColorHex(FPDF_TEXTPAGE tp, int charIdx) {
  unsigned int r = 0, g = 0, b = 0, a = 0;
  if (!FPDFText_GetFillColor(tp, charIdx, &r, &g, &b, &a)) return {};
  if (a < 40) return {};
  const unsigned int maxC = std::max({r, g, b});
  const unsigned int minC = std::min({r, g, b});
  // Ignore default black / near-black text and invisible near-white text.
  if (maxC < 48) return {};
  if (minC > 235) return {};
  // Keep colored text (chroma >= 28) or intentional mid-gray text (e.g. #595959 subtitles).
  if ((maxC - minC) < 28 && (minC < 72 || maxC > 185)) return {};
  return rgbToHex(r, g, b);
}

void extractPdfPageTextLines(FPDF_PAGE page, const Affine2D& ptd, std::vector<TextLine>& outLines) {
  outLines.clear();
  FPDF_TEXTPAGE tp = FPDFText_LoadPage(page);
  if (!tp) return;

  struct RawGlyph {
    RectD ink;
    RectD loose;
    double fs = 10.5;
    bool bold = false;
    bool italic = false;
    std::string hexColor;
    std::string s;
  };
  std::vector<RawGlyph> glyphs;
  const int nChars = FPDFText_CountChars(tp);
  glyphs.reserve(static_cast<size_t>(std::max(0, nChars)));
  const int rot = FPDFPage_GetRotation(page) & 3;
  constexpr double kHalfPi = 1.5707963267948966;

  for (int i = 0; i < nChars; ++i) {
    const unsigned int cp = FPDFText_GetUnicode(tp, i);
    if (cp == 0 || cp == 0xFFFE || cp == 0xFFFF || cp == '\r' || cp == '\n' ||
        cp == 0x0B || cp == 0x0C) {
      continue;
    }
    const float ang = FPDFText_GetCharAngle(tp, i);
    if (ang > -0.5f) {
      const double normAng = std::fmod(std::fabs(static_cast<double>(ang)), kHalfPi);
      const double distOrtho = std::min(normAng, kHalfPi - normAng);
      if (rot == 0 && std::fabs(static_cast<double>(ang)) > 0.12) continue;
      if (rot != 0 && distOrtho > 0.14) continue;
    }

    double l = 0, r = 0, bt = 0, top = 0;
    if (!FPDFText_GetCharBox(tp, i, &l, &r, &bt, &top)) continue;
    RectD inkBox = ptd.applyRect(l, bt, r, top);
    RectD looseBox = inkBox;

    FS_RECTF lr{};
    if (FPDFText_GetLooseCharBox(tp, i, &lr) &&
        (lr.right > lr.left || cp == ' ') && lr.top > lr.bottom) {
      RectD lb = ptd.applyRect(lr.left, lr.bottom, lr.right, lr.top);
      if (lb.w() >= 0.0 && lb.h() > 0.0) looseBox = lb;
    }
    if (inkBox.w() <= 1e-3 && looseBox.w() <= 1e-3) continue;

    double fs = FPDFText_GetFontSize(tp, i);
    if (fs <= 0.0) fs = std::max(6.0, looseBox.h());

    char fontName[128] = {};
    int fontFlags = 0;
    FPDFText_GetFontInfo(tp, i, fontName, sizeof(fontName), &fontFlags);
    std::string fn(fontName);
    for (char& c : fn) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    const int weight = FPDFText_GetFontWeight(tp, i);
    const bool forceBoldFlag = (fontFlags & 0x40000) != 0;  // PDF FontDescriptor ForceBold (bit 19)
    const bool italicFlag = (fontFlags & 0x40) != 0;        // PDF FontDescriptor Italic (bit 7)
    bool isBold = false;
    if (weight > 0) {
      isBold = (weight >= 600) || forceBoldFlag;
    } else {
      isBold = forceBoldFlag || hasExplicitBoldFontToken(fn);
    }
    const bool isItalic = italicFlag || hasExplicitItalicFontToken(fn);
    std::string hexColor = (cp == ' ' || cp == '\t') ? std::string() : extractMeaningfulTextColorHex(tp, i);

    glyphs.push_back({inkBox, looseBox, fs, isBold, isItalic, std::move(hexColor), cpToUtf8Doc(cp)});
  }
  FPDFText_ClosePage(tp);

  if (glyphs.empty()) return;

  // Group glyphs into horizontal lines by typographic vertical center (searching all lines
  // so multi-column PDF streams emitted column-by-column still group cleanly).
  struct RawLine {
    double meanCy = 0.0;
    double meanFs = 10.5;
    std::vector<RawGlyph> items;
  };
  std::vector<RawLine> rawLines;
  for (const auto& g : glyphs) {
    const double gcy = g.loose.cy();
    int bestIdx = -1;
    double bestDy = 1e9;
    for (int idx = static_cast<int>(rawLines.size()) - 1; idx >= 0; --idx) {
      const double tol = std::max(3.0, 0.44 * std::min(g.fs, rawLines[static_cast<size_t>(idx)].meanFs));
      const double dy = std::fabs(gcy - rawLines[static_cast<size_t>(idx)].meanCy);
      if (dy <= tol && dy < bestDy) {
        bestDy = dy;
        bestIdx = idx;
        if (dy <= 1.0) break;
      }
    }
    if (bestIdx >= 0) {
      auto& rl = rawLines[static_cast<size_t>(bestIdx)];
      const double n = static_cast<double>(rl.items.size());
      rl.meanCy = (rl.meanCy * n + gcy) / (n + 1.0);
      rl.meanFs = (rl.meanFs * n + g.fs) / (n + 1.0);
      rl.items.push_back(g);
    } else {
      rawLines.push_back({gcy, g.fs, {g}});
    }
  }

  // Split lines at wide horizontal column/axis gaps, and synthesize spaces only on true token jumps.
  for (auto& rlObj : rawLines) {
    auto& rl = rlObj.items;
    std::sort(rl.begin(), rl.end(),
              [](const RawGlyph& a, const RawGlyph& b) { return a.loose.cx() < b.loose.cx(); });
    size_t segStart = 0;
    while (segStart < rl.size()) {
      size_t segEnd = segStart + 1;
      while (segEnd < rl.size()) {
        const double looseGap = rl[segEnd].loose.x0 - rl[segEnd - 1].loose.x1;
        const double inkGap = rl[segEnd].ink.x0 - rl[segEnd - 1].ink.x1;
        const double fs = std::max(6.0, rl[segEnd - 1].fs);
        if (looseGap > std::max(fs * 2.5, 22.0) && inkGap > std::max(fs * 2.7, 24.0)) break;
        ++segEnd;
      }
      TextLine tl;
      bool haveBox = false;
      double fsSum = 0.0;
      int boldCnt = 0;
      int nonSpace = 0;
      auto appendToRuns = [&](const std::string& ch, double fsVal, bool bVal, bool iVal,
                              const std::string& colVal, bool isWhitespace) {
        if (ch.empty()) return;
        if (isWhitespace) {
          if (!tl.runs.empty()) {
            tl.runs.back().text += ch;
          }
          return;
        }
        const double clampedFs = std::clamp(fsVal, 7.0, 28.0);
        if (!tl.runs.empty()) {
          DocRun& back = tl.runs.back();
          if (back.bold == bVal && back.italic == iVal && back.hexColor == colVal &&
              std::fabs(back.fontSizePt - clampedFs) <= 0.8) {
            back.text += ch;
            return;
          }
        }
        DocRun nr;
        nr.text = ch;
        nr.fontSizePt = clampedFs;
        nr.bold = bVal;
        nr.italic = iVal;
        nr.hexColor = colVal;
        tl.runs.push_back(std::move(nr));
      };

      for (size_t k = segStart; k < segEnd; ++k) {
        const auto& g = rl[k];
        if (k > segStart && !tl.text.empty() && tl.text.back() != ' ' && g.s != " ") {
          const double looseGap = g.loose.x0 - rl[k - 1].loose.x1;
          const double inkGap = g.ink.x0 - rl[k - 1].ink.x1;
          const double fs = std::max(6.0, g.fs);
          if (looseGap > std::max(2.2, fs * 0.24) && inkGap > std::max(3.4, fs * 0.44)) {
            tl.text.push_back(' ');
            appendToRuns(" ", g.fs, g.bold, g.italic, g.hexColor, /*isWhitespace=*/true);
          }
        }
        tl.text += g.s;
        const bool isWs = (g.s == " " || g.s == "\t");
        appendToRuns(g.s, g.fs, g.bold, g.italic, g.hexColor, isWs);
        const RectD ubox = (g.loose.w() > 0.0 && g.loose.h() > 0.0) ? g.loose : g.ink;
        if (!haveBox) {
          tl.box = ubox;
          haveBox = true;
        } else {
          tl.box = rectUnion(tl.box, ubox);
        }
        if (!isWs) {
          fsSum += g.fs;
          if (g.bold) ++boldCnt;
          ++nonSpace;
        }
      }
      // Trim trailing whitespace on the last run so runs match trimUtf8(tl.text).
      while (!tl.runs.empty()) {
        std::string& rt = tl.runs.back().text;
        while (!rt.empty() && static_cast<unsigned char>(rt.back()) <= ' ') rt.pop_back();
        if (rt.empty()) {
          tl.runs.pop_back();
        } else {
          break;
        }
      }
      tl.text = trimUtf8(tl.text);
      if (!tl.text.empty() && nonSpace > 0) {
        tl.fontSize = fsSum / static_cast<double>(nonSpace);
        tl.bold = (boldCnt * 2 >= nonSpace);
        outLines.push_back(std::move(tl));
      }
      segStart = segEnd;
    }
  }
}

struct AxisRuleSeg {
  RectD box;
  bool horiz = false;
};

void inspectPdfObjectRecursive(FPDF_PAGEOBJECT obj, const Affine2D& parentCtm, const Affine2D& ptd,
                               double pageW, double pageH, std::vector<RectD>& imageRects,
                               std::vector<RectD>& vectorGraphicRects,
                               std::vector<VectorBar>& vectorBars,
                               std::vector<AxisRuleSeg>& axisLines, int depth) {
  if (!obj || depth > 8) return;
  const int otype = FPDFPageObj_GetType(obj);

  FS_MATRIX fm{1, 0, 0, 1, 0, 0};
  Affine2D local;
  if (FPDFPageObj_GetMatrix(obj, &fm)) {
    local = {fm.a, fm.b, fm.c, fm.d, fm.e, fm.f};
  }
  const Affine2D ctm = parentCtm.compose(local);

  if (otype == FPDF_PAGEOBJ_FORM) {
    const int cnt = FPDFFormObj_CountObjects(obj);
    for (int i = 0; i < cnt; ++i) {
      inspectPdfObjectRecursive(FPDFFormObj_GetObject(obj, static_cast<unsigned long>(i)), ctm, ptd,
                                pageW, pageH, imageRects, vectorGraphicRects, vectorBars, axisLines,
                                depth + 1);
    }
    return;
  }

  // FPDFPageObj_GetBounds returns bounds in parent space (already including `local`).
  float l = 0, bt = 0, r = 0, top = 0;
  if (!FPDFPageObj_GetBounds(obj, &l, &bt, &r, &top)) return;
  const Affine2D parentToDisp = ptd.compose(parentCtm);
  RectD rc = parentToDisp.applyRect(l, bt, r, top);
  if (rc.w() < 0.5 && rc.h() < 0.5) return;

  if (otype == FPDF_PAGEOBJ_IMAGE) {
    if (rc.w() >= 48.0 && rc.h() >= 36.0 && !(rc.w() > pageW * 0.95 && rc.h() > pageH * 0.95)) {
      imageRects.push_back(rc);
    }
    return;
  }

  if (otype == FPDF_PAGEOBJ_PATH) {
    // Recompute exact transformed path bounds from path segments so rotated paths are exact.
    const int nSeg = FPDFPath_CountSegments(obj);
    const Affine2D pathToDisp = ptd.compose(ctm);
    if (nSeg >= 2) {
      double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
      bool anyPt = false;
      for (int si = 0; si < nSeg; ++si) {
        FPDF_PATHSEGMENT seg = FPDFPath_GetPathSegment(obj, si);
        if (!seg) continue;
        float fx = 0, fy = 0;
        if (!FPDFPathSegment_GetPoint(seg, &fx, &fy)) continue;
        double dx = 0, dy = 0;
        pathToDisp.apply(fx, fy, &dx, &dy);
        minX = std::min(minX, dx);
        maxX = std::max(maxX, dx);
        minY = std::min(minY, dy);
        maxY = std::max(maxY, dy);
        anyPt = true;
      }
      if (anyPt) rc = {minX, minY, maxX, maxY};
    }

    if (rc.w() > pageW * 0.92 && rc.h() > pageH * 0.88) return;

    if ((rc.h() <= 2.5 && rc.w() >= 24.0) || (rc.w() <= 2.5 && rc.h() >= 18.0)) {
      axisLines.push_back({rc, rc.w() >= rc.h()});
      return;
    }

    // Short saturated colored horizontal stroke (e.g., line-chart legend swatch "— 2025")
    if (rc.h() <= 4.5 && rc.w() >= 8.0 && rc.w() <= 26.0) {
      unsigned int sr = 0, sg = 0, sb = 0, sa = 0;
      if (FPDFPageObj_GetStrokeColor(obj, &sr, &sg, &sb, &sa) && sa > 40) {
        const unsigned int satDiff = std::max({sr, sg, sb}) - std::min({sr, sg, sb});
        if (satDiff >= 35) {
          vectorBars.push_back({rc, sr, sg, sb});
          vectorGraphicRects.push_back(rc);
          return;
        }
      }
    }

    int fillMode = FPDF_FILLMODE_NONE;
    FPDF_BOOL stroke = FALSE;
    FPDFPath_GetDrawMode(obj, &fillMode, &stroke);
    unsigned int fr = 0, fg = 0, fb = 0, fa = 0;
    bool hasColorFill = false;
    if (fillMode != FPDF_FILLMODE_NONE && FPDFPageObj_GetFillColor(obj, &fr, &fg, &fb, &fa) &&
        fa > 40) {
      const bool isNearWhite = (fr > 238 && fg > 238 && fb > 238);
      const bool isLightGray =
          (std::max({fr, fg, fb}) - std::min({fr, fg, fb}) < 16 && fr > 215);
      if (!isNearWhite && !isLightGray) {
        hasColorFill = true;
        if (rc.w() >= 4.0 && rc.h() >= 4.0 && rc.w() < pageW * 0.82 && rc.h() < pageH * 0.65) {
          vectorBars.push_back({rc, fr, fg, fb});
        }
      }
    }

    if (hasColorFill || (stroke && rc.w() >= 10.0 && rc.h() >= 10.0)) {
      vectorGraphicRects.push_back(rc);
    }
  }
}

void clusterGraphicRects(std::vector<RectD>& rects, double mergePad) {
  bool merged = true;
  while (merged) {
    merged = false;
    for (size_t i = 0; i < rects.size() && !merged; ++i) {
      for (size_t j = i + 1; j < rects.size(); ++j) {
        if (rectsOverlap(rects[i], rects[j], mergePad)) {
          rects[i] = rectUnion(rects[i], rects[j]);
          rects.erase(rects.begin() + static_cast<ptrdiff_t>(j));
          merged = true;
          break;
        }
      }
    }
  }
}

void clusterGraphicRectsAvoidTables(std::vector<RectD>& rects, double mergePad,
                                    const std::vector<RectD>& tableRects) {
  auto hitsTable = [&](const RectD& u) -> bool {
    for (const auto& trc : tableRects) {
      if (rectOverlapRatio(trc, u) > 0.15 || rectOverlapRatio(u, trc) > 0.25) return true;
    }
    return false;
  };
  bool merged = true;
  while (merged) {
    merged = false;
    for (size_t i = 0; i < rects.size() && !merged; ++i) {
      for (size_t j = i + 1; j < rects.size(); ++j) {
        if (rectsOverlap(rects[i], rects[j], mergePad)) {
          const RectD u = rectUnion(rects[i], rects[j]);
          if (hitsTable(u)) continue;
          rects[i] = u;
          rects.erase(rects.begin() + static_cast<ptrdiff_t>(j));
          merged = true;
          break;
        }
      }
    }
  }
}

bool startsWithSectionPrefix(const std::string& raw) {
  const std::string s = trimUtf8(raw);
  if (s.empty()) return false;
  static const char* kCjkPrefixes[] = {
      "一、", "二、", "三、", "四、", "五、", "六、", "七、", "八、", "九、", "十、",
      "（一）", "（二）", "（三）", "（四）", "（五）", "(一)", "(二)", "(三)", "第",
  };
  for (const char* p : kCjkPrefixes) {
    const size_t n = std::strlen(p);
    if (s.size() >= n && s.compare(0, n, p) == 0) {
      if (std::strcmp(p, "第") == 0) {
        return s.find("章") != std::string::npos || s.find("节") != std::string::npos ||
               s.find("部分") != std::string::npos;
      }
      return true;
    }
  }
  if (s[0] >= '1' && s[0] <= '9') {
    size_t k = 0;
    while (k < s.size() && ((s[k] >= '0' && s[k] <= '9') || s[k] == '.')) ++k;
    if (k >= 2 && k < s.size() && (s[k - 1] == '.' || s[k] == ' ' || s[k] == ')')) return true;
  }
  return false;
}

bool startsWithListMarker(const std::string& raw) {
  const std::string s = trimUtf8(raw);
  if (s.empty()) return false;
  if (startsWithSectionPrefix(s)) return true;
  static const char* kBullets[] = {"•", "·", "▪", "■", "●", "○", "※", "- ", "* ", "— "};
  for (const char* b : kBullets) {
    const size_t n = std::strlen(b);
    if (s.size() >= n && s.compare(0, n, b) == 0) return true;
  }
  if (s[0] == '[' || s[0] == '(') {
    size_t k = 1;
    while (k < s.size() && s[k] >= '0' && s[k] <= '9') ++k;
    if (k > 1 && k < s.size() && (s[k] == ']' || s[k] == ')')) return true;
  }
  if (s.size() >= 6 && s.compare(0, 3, "（") == 0 && s[3] >= '0' && s[3] <= '9') return true;
  return false;
}

bool isCaptionLine(const std::string& raw) {
  const std::string s = trimUtf8(raw);
  if (s.compare(0, 6, "Figure") == 0 || s.compare(0, 4, "Fig.") == 0 ||
      s.compare(0, 5, "Table") == 0) {
    return true;
  }
  if (s.size() >= 4 && (s.compare(0, 3, "图") == 0 || s.compare(0, 3, "表") == 0)) {
    size_t k = 3;
    while (k < s.size() && (s[k] == ' ' || s[k] == '\t' ||
           (k + 1 < s.size() && static_cast<unsigned char>(s[k]) == 0xC2 &&
            static_cast<unsigned char>(s[k + 1]) == 0xA0))) {
      k += (static_cast<unsigned char>(s[k]) == 0xC2) ? 2 : 1;
    }
    if (k < s.size() && s[k] >= '0' && s[k] <= '9') return true;
  }
  return false;
}

// Band-wise XY-cut reading-order sort: keeps full-width spanning elements in top-to-bottom
// order while emitting side-by-side multi-column bands column-by-column (left col then right col).
void sortPageItemsReadingOrder(std::vector<PageBlockItem>& items, double pageW) {
  if (items.size() <= 1) return;
  auto cmpYX = [](const PageBlockItem& a, const PageBlockItem& b) {
    if (std::fabs(a.sortY - b.sortY) > 6.0) return a.sortY < b.sortY;
    return a.sortX < b.sortX;
  };
  // Prefer PP-DocLayoutV4 neural pointer-network reading order when available on most blocks.
  size_t orderedCnt = 0;
  for (const auto& it : items) {
    if (it.readingOrder >= 0) ++orderedCnt;
  }
  if (orderedCnt >= items.size() * 2 / 3 && orderedCnt >= 2) {
    std::stable_sort(items.begin(), items.end(), [&](const PageBlockItem& a, const PageBlockItem& b) {
      if (a.readingOrder >= 0 && b.readingOrder >= 0 && a.readingOrder != b.readingOrder) {
        return a.readingOrder < b.readingOrder;
      }
      return cmpYX(a, b);
    });
    return;
  }
  std::sort(items.begin(), items.end(), cmpYX);
  if (pageW <= 1.0) return;

  auto isFullWidthSpan = [&](const PageBlockItem& it) -> bool {
    const double w = it.box.w();
    if (w <= 0.0) return true;
    return (w >= pageW * 0.52 && it.box.x0 < pageW * 0.44 && it.box.x1 > pageW * 0.56);
  };

  std::vector<PageBlockItem> result;
  result.reserve(items.size());

  auto flushBand = [&](std::vector<PageBlockItem>& band) {
    if (band.size() <= 1) {
      for (auto& b : band) result.push_back(std::move(b));
      band.clear();
      return;
    }
    std::vector<double> edges;
    for (const auto& it : band) {
      edges.push_back(it.box.x0);
      edges.push_back(it.box.x1);
    }
    std::sort(edges.begin(), edges.end());
    double bestSplit = -1.0;
    double bestGutter = 0.0;
    for (size_t i = 0; i + 1 < edges.size(); ++i) {
      const double mid = 0.5 * (edges[i] + edges[i + 1]);
      if (mid < pageW * 0.34 || mid > pageW * 0.66) continue;
      bool crosses = false;
      int leftCnt = 0, rightCnt = 0;
      double maxLeftX = -1e18, minRightX = 1e18;
      for (const auto& it : band) {
        if (it.box.x0 < mid - 2.0 && it.box.x1 > mid + 2.0) {
          crosses = true;
          break;
        }
        if (it.box.cx() < mid) {
          ++leftCnt;
          maxLeftX = std::max(maxLeftX, it.box.x1);
        } else {
          ++rightCnt;
          minRightX = std::min(minRightX, it.box.x0);
        }
      }
      if (!crosses && leftCnt >= 1 && rightCnt >= 1 && (leftCnt + rightCnt) >= 3) {
        const double gutter = minRightX - maxLeftX;
        if (gutter >= std::max(10.0, pageW * 0.016) && gutter > bestGutter) {
          bestGutter = gutter;
          bestSplit = mid;
        }
      }
    }

    if (bestSplit > 0.0) {
      std::vector<PageBlockItem> leftCol, rightCol;
      for (auto& it : band) {
        if (it.box.cx() < bestSplit) {
          leftCol.push_back(std::move(it));
        } else {
          rightCol.push_back(std::move(it));
        }
      }
      std::sort(leftCol.begin(), leftCol.end(), cmpYX);
      std::sort(rightCol.begin(), rightCol.end(), cmpYX);
      for (auto& it : leftCol) result.push_back(std::move(it));
      for (auto& it : rightCol) result.push_back(std::move(it));
    } else {
      std::sort(band.begin(), band.end(), cmpYX);
      for (auto& it : band) result.push_back(std::move(it));
    }
    band.clear();
  };

  std::vector<PageBlockItem> curBand;
  for (auto& it : items) {
    if (isFullWidthSpan(it)) {
      flushBand(curBand);
      result.push_back(std::move(it));
    } else {
      curBand.push_back(std::move(it));
    }
  }
  flushBand(curBand);
  items = std::move(result);
}

// Normalizes a candidate running header/footer string by lowercasing ASCII, collapsing
// whitespace, and replacing digit runs with '#' so "Page 1 of 10" and "Page 2 of 10" match.
std::string normalizeRunningMarginText(const std::string& raw) {
  std::string s = trimUtf8(raw);
  if (s.empty() || countCodepoints(s) > 64) return {};
  std::string out;
  out.reserve(s.size());
  bool inDigits = false;
  bool prevSpace = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= '0' && c <= '9') {
      if (!inDigits) {
        out.push_back('#');
        inDigits = true;
      }
      prevSpace = false;
    } else if (c <= ' ') {
      inDigits = false;
      if (!prevSpace && !out.empty()) {
        out.push_back(' ');
        prevSpace = true;
      }
    } else {
      inDigits = false;
      prevSpace = false;
      out.push_back(static_cast<char>(c < 0x80 ? std::tolower(c) : c));
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

bool isStandalonePageNumberLine(const TextLine& tl, double pageW, double pageH) {
  if (pageH <= 0.0 || pageW <= 0.0) return false;
  const double cy = tl.box.cy();
  const bool inMargin = (cy < pageH * 0.11) || (cy > pageH * 0.89);
  if (!inMargin) return false;
  if (tl.box.w() > pageW * 0.45) return false;

  std::string s = trimUtf8(tl.text);
  if (s.empty() || countCodepoints(s) > 24) return false;

  // Strip common decorative wrappers around page numbers: "- 3 -", "— 3 —", "[3]", "(3)", "· 3 ·"
  auto stripWrap = [](std::string& t) {
    bool changed = true;
    while (changed && !t.empty()) {
      changed = false;
      t = trimUtf8(t);
      if (t.size() >= 2 &&
          ((t.front() == '-' && t.back() == '-') || (t.front() == '[' && t.back() == ']') ||
           (t.front() == '(' && t.back() == ')') || (t.front() == '|' && t.back() == '|'))) {
        t = t.substr(1, t.size() - 2);
        changed = true;
      } else if (t.size() >= 6 &&
                 ((t.substr(0, 3) == "\xE2\x80\x94" && t.substr(t.size() - 3) == "\xE2\x80\x94") ||
                  (t.substr(0, 3) == "\xE2\x80\x93" && t.substr(t.size() - 3) == "\xE2\x80\x93"))) {
        t = t.substr(3, t.size() - 6);
        changed = true;
      } else if (t.size() >= 4 &&
                 t.substr(0, 2) == "\xC2\xB7" && t.substr(t.size() - 2) == "\xC2\xB7") {
        t = t.substr(2, t.size() - 4);
        changed = true;
      }
    }
    t = trimUtf8(t);
  };
  stripWrap(s);
  if (s.empty()) return false;

  auto isDigits1To4 = [](const std::string& t) {
    if (t.empty() || t.size() > 4) return false;
    for (unsigned char c : t) {
      if (c < '0' || c > '9') return false;
    }
    return true;
  };
  if (isDigits1To4(s)) return true;

  // "3 / 10" or "3/10"
  const size_t slash = s.find('/');
  if (slash != std::string::npos) {
    const std::string left = trimUtf8(s.substr(0, slash));
    const std::string right = trimUtf8(s.substr(slash + 1));
    if (isDigits1To4(left) && isDigits1To4(right)) return true;
  }

  // English: "Page 3", "Page 3 of 10", "P. 3", "p.3"
  std::string lower;
  lower.reserve(s.size());
  for (unsigned char c : s) {
    lower.push_back(static_cast<char>(c < 0x80 ? std::tolower(c) : c));
  }
  auto checkPagePrefix = [&](const std::string& pref) {
    if (lower.size() <= pref.size() || lower.compare(0, pref.size(), pref) != 0) return false;
    std::string rest = trimUtf8(lower.substr(pref.size()));
    if (isDigits1To4(rest)) return true;
    const size_t ofPos = rest.find(" of ");
    if (ofPos != std::string::npos) {
      return isDigits1To4(trimUtf8(rest.substr(0, ofPos))) &&
             isDigits1To4(trimUtf8(rest.substr(ofPos + 4)));
    }
    const size_t slPos = rest.find('/');
    if (slPos != std::string::npos) {
      return isDigits1To4(trimUtf8(rest.substr(0, slPos))) &&
             isDigits1To4(trimUtf8(rest.substr(slPos + 1)));
    }
    return false;
  };
  if (checkPagePrefix("page ") || checkPagePrefix("p. ") || checkPagePrefix("p.")) return true;

  // Chinese: "第 3 页", "第3页 共10页", "第3页/共10页"
  const std::string kDi = "\xE7\xAC\xAC";     // 第
  const std::string kYe = "\xE9\xA1\xB5";     // 页
  if (s.size() > kDi.size() + kYe.size() && s.compare(0, kDi.size(), kDi) == 0) {
    const size_t yePos = s.find(kYe, kDi.size());
    if (yePos != std::string::npos) {
      const std::string numPart = trimUtf8(s.substr(kDi.size(), yePos - kDi.size()));
      if (isDigits1To4(numPart)) {
        const std::string tail = trimUtf8(s.substr(yePos + kYe.size()));
        if (tail.empty() || countCodepoints(tail) <= 10) return true;
      }
    }
  }
  return false;
}

void appendRunsCoalesced(std::vector<DocRun>& dst, const std::vector<DocRun>& src, bool addSpace) {
  if (src.empty()) return;
  if (addSpace && !dst.empty()) {
    dst.back().text.push_back(' ');
  }
  for (const auto& r : src) {
    if (r.text.empty()) continue;
    if (!dst.empty()) {
      DocRun& back = dst.back();
      if (back.bold == r.bold && back.italic == r.italic && back.underline == r.underline &&
          back.hexColor == r.hexColor && std::fabs(back.fontSizePt - r.fontSizePt) <= 0.8) {
        back.text += r.text;
        continue;
      }
    }
    dst.push_back(r);
  }
}

bool endsWithSentencePunct(const std::string& raw) {
  const std::string s = trimUtf8(raw);
  if (s.empty()) return false;
  const char last = s.back();
  if (last == '.' || last == '!' || last == '?' || last == ';' || last == ':') return true;
  if (s.size() >= 3) {
    const std::string tail = s.substr(s.size() - 3);
    if (tail == "\xE3\x80\x82" ||  // 。
        tail == "\xEF\xBC\x81" ||  // ！
        tail == "\xEF\xBC\x9F" ||  // ？
        tail == "\xEF\xBC\x9B" ||  // ；
        tail == "\xEF\xBC\x9A" ||  // ：
        tail == "\xE2\x80\x9D" ||  // ”
        tail == "\xE3\x80\x8B") {  // 》
      return true;
    }
  }
  return false;
}

// Emits clustered headings & body paragraphs, inferring the page's real text column bounds
// (bodyLeft/bodyRight) so full-width body lines are never misclassified as centered, while
// genuine centered titles, right-aligned signatures/dates, first-line indents, and natural
// paragraph breaks are faithfully reconstructed.
void buildParagraphBlocks(const std::vector<TextLine>& linesIn, double pageW,
                          std::vector<PageBlockItem>& outItems) {
  if (linesIn.empty()) return;

  // 0) Stitch same-Y scattered centered title fragments (e.g. spaced Chinese headers "通  知").
  std::vector<TextLine> lines = linesIn;
  std::sort(lines.begin(), lines.end(), [](const TextLine& a, const TextLine& b) {
    if (std::fabs(a.box.cy() - b.box.cy()) > 3.5) return a.box.cy() < b.box.cy();
    return a.box.x0 < b.box.x0;
  });
  {
    std::vector<TextLine> stitched;
    stitched.reserve(lines.size());
    size_t idx = 0;
    while (idx < lines.size()) {
      size_t j = idx + 1;
      const double refCy = lines[idx].box.cy();
      const double refFs = lines[idx].fontSize;
      while (j < lines.size() &&
             std::fabs(lines[j].box.cy() - refCy) <= std::max(3.0, refFs * 0.35) &&
             std::fabs(lines[j].fontSize - refFs) <= std::max(1.5, refFs * 0.14)) {
        ++j;
      }
      const size_t cnt = j - idx;
      if (cnt >= 2 && cnt <= 8) {
        bool allShort = true;
        double spanX0 = lines[idx].box.x0;
        double spanX1 = lines[j - 1].box.x1;
        for (size_t k = idx; k < j; ++k) {
          if (countCodepoints(lines[k].text) > 4) {
            allShort = false;
            break;
          }
        }
        const double spanCx = 0.5 * (spanX0 + spanX1);
        const bool centeredSpan =
            (pageW > 1.0 && std::fabs(spanCx - pageW * 0.5) < pageW * 0.08 &&
             (spanX1 - spanX0) < pageW * 0.65);
        if (allShort && centeredSpan) {
          TextLine merged = lines[idx];
          for (size_t k = idx + 1; k < j; ++k) {
            merged.text += " ";
            merged.text += lines[k].text;
            appendRunsCoalesced(merged.runs, lines[k].runs, /*addSpace=*/true);
            merged.box = rectUnion(merged.box, lines[k].box);
          }
          stitched.push_back(std::move(merged));
          idx = j;
          continue;
        }
      }
      for (size_t k = idx; k < j; ++k) stitched.push_back(std::move(lines[k]));
      idx = j;
    }
    lines = std::move(stitched);
  }

  // 1) Compute character-weighted median body font size so footnotes/headers don't skew bodyFs.
  std::vector<double> weightedSizes;
  weightedSizes.reserve(lines.size() * 4);
  int boldLines = 0;
  for (const auto& l : lines) {
    const size_t weight = std::clamp<size_t>(countCodepoints(l.text), 1, 24);
    for (size_t w = 0; w < weight; ++w) weightedSizes.push_back(l.fontSize);
    if (l.bold) ++boldLines;
  }
  std::sort(weightedSizes.begin(), weightedSizes.end());
  const double bodyFs = weightedSizes[weightedSizes.size() / 2];
  const bool mostlyBoldDoc = (boldLines * 4 >= static_cast<int>(lines.size()) * 3);

  std::vector<TextLine> sorted = std::move(lines);
  std::sort(sorted.begin(), sorted.end(), [](const TextLine& a, const TextLine& b) {
    if (std::fabs(a.box.y0 - b.box.y0) > 3.0) return a.box.y0 < b.box.y0;
    return a.box.x0 < b.box.x0;
  });

  // 2) Infer the page's real body text box (bodyLeft, bodyRight) and median line gap.
  std::vector<double> longLefts;
  std::vector<double> longRights;
  for (const auto& l : sorted) {
    if (pageW > 1.0 && l.box.w() >= pageW * 0.42 &&
        std::fabs(l.fontSize - bodyFs) <= std::max(2.5, bodyFs * 0.25)) {
      longLefts.push_back(l.box.x0);
      longRights.push_back(l.box.x1);
    }
  }
  double bodyLeft = pageW * 0.12;
  double bodyRight = pageW * 0.88;
  if (longLefts.size() >= 2) {
    std::sort(longLefts.begin(), longLefts.end());
    std::sort(longRights.begin(), longRights.end());
    // 15th percentile left edge skips first-line-indented lines; 85th percentile right edge skips short tails.
    bodyLeft = longLefts[longLefts.size() * 15 / 100];
    bodyRight = longRights[std::min(longRights.size() - 1, longRights.size() * 85 / 100)];
  } else if (longLefts.size() == 1) {
    bodyLeft = longLefts[0];
    bodyRight = longRights[0];
  } else if (sorted.size() >= 2 && pageW > 1.0) {
    double minX = 1e18, maxX = -1e18;
    for (const auto& l : sorted) {
      minX = std::min(minX, l.box.x0);
      maxX = std::max(maxX, l.box.x1);
    }
    if (maxX - minX >= pageW * 0.35) {
      bodyLeft = minX;
      bodyRight = maxX;
    }
  }
  const double bodyWidth = std::max(pageW * 0.45, bodyRight - bodyLeft);
  const double bodyCenter = 0.5 * (bodyLeft + bodyRight);

  std::vector<double> lineGaps;
  for (size_t k = 1; k < sorted.size(); ++k) {
    const double g = sorted[k].box.y0 - sorted[k - 1].box.y1;
    if (g >= -bodyFs * 0.15 && g <= bodyFs * 2.2) {
      // Only sample gaps between horizontally overlapping lines (same column)
      if (sorted[k].box.x0 < sorted[k - 1].box.x1 && sorted[k].box.x1 > sorted[k - 1].box.x0) {
        lineGaps.push_back(std::max(0.0, g));
      }
    }
  }
  double medianLineGap = bodyFs * 0.55;
  if (!lineGaps.empty()) {
    std::sort(lineGaps.begin(), lineGaps.end());
    medianLineGap = std::clamp(lineGaps[lineGaps.size() / 2], bodyFs * 0.15, bodyFs * 1.45);
  }

  auto classifyLineAlign = [&](const TextLine& tl) -> CellAlign {
    if (pageW <= 1.0) return CellAlign::Left;
    const double lu = std::max(tl.box.h(), tl.fontSize);
    const double w = tl.box.w();
    const double marginPad = std::max(lu * 1.4, bodyWidth * 0.07);

    // Truly centered ONLY when noticeably narrower than the body column, indented from BOTH
    // bodyLeft and bodyRight, and balanced around bodyCenter or page center.
    const bool narrowerThanBody = (w < bodyWidth * 0.78);
    const bool insetBothSides =
        (tl.box.x0 > bodyLeft + marginPad && tl.box.x1 < bodyRight - marginPad);
    const bool nearCenter =
        (std::fabs(tl.box.cx() - bodyCenter) < std::max(lu * 1.2, bodyWidth * 0.06)) ||
        (std::fabs(tl.box.cx() - pageW * 0.5) < std::max(lu * 1.2, pageW * 0.04));
    const bool looksLikeLongProseSentence =
        (countCodepoints(tl.text) > 18 && endsWithSentencePunct(tl.text) &&
         tl.fontSize <= bodyFs * 1.05);
    if (narrowerThanBody && insetBothSides && nearCenter && !looksLikeLongProseSentence) {
      return CellAlign::Center;
    }

    // Right-aligned (e.g. official document issuing agency / date signature block)
    if (w < bodyWidth * 0.58 &&
        tl.box.x0 > bodyLeft + bodyWidth * 0.34 &&
        tl.box.x1 >= bodyRight - std::max(lu * 3.0, bodyWidth * 0.14)) {
      return CellAlign::Right;
    }

    return CellAlign::Left;
  };

  auto detectHeadingLevel = [&](const TextLine& tl, CellAlign align) -> int {
    const size_t cp = countCodepoints(tl.text);
    if (tl.fontSize >= bodyFs * 1.36 && cp <= 60) return 1;
    if (tl.fontSize >= bodyFs * 1.15 && cp <= 60) return 2;
    if (tl.bold && !mostlyBoldDoc && cp <= 36 && tl.box.w() < bodyWidth * 0.92 &&
        (tl.fontSize >= bodyFs * 1.02 || startsWithSectionPrefix(tl.text)) &&
        !endsWithSentencePunct(tl.text)) {
      return 3;
    }
    if (!tl.bold && cp <= 20 && tl.fontSize >= bodyFs * 1.08 &&
        tl.box.w() < bodyWidth * 0.55 && !isCaptionLine(tl.text) &&
        !endsWithSentencePunct(tl.text) && align != CellAlign::Right) {
      return 3;
    }
    return 0;
  };

  std::vector<char> used(sorted.size(), 0);
  for (size_t i = 0; i < sorted.size(); ++i) {
    if (used[i]) continue;
    used[i] = 1;
    const TextLine& first = sorted[i];
    const double lineUnit = std::max(first.box.h(), first.fontSize);

    const CellAlign firstAlign = classifyLineAlign(first);
    const bool isCentered = (firstAlign == CellAlign::Center);
    const bool isRightAligned = (firstAlign == CellAlign::Right);
    const int heading = detectHeadingLevel(first, firstAlign);
    const bool firstIsCaption = isCaptionLine(first.text) && countCodepoints(first.text) <= 45;

    DocBlock blk;
    blk.kind = DocBlock::Kind::Paragraph;
    blk.para.headingLevel = heading;
    blk.para.fontSizePt = std::clamp(first.fontSize, 8.0, 26.0);
    blk.para.bold = first.bold || (heading > 0);
    blk.para.align = firstAlign;
    blk.para.text = first.text;
    if (!first.runs.empty()) {
      blk.para.runs = first.runs;
    }

    bool firstIndented = false;
    const double firstIndentPts = first.box.x0 - bodyLeft;
    if (heading == 0 && !isCentered && !isRightAligned) {
      if (startsWithListMarker(first.text)) {
        if (firstIndentPts > lineUnit * 0.8 && firstIndentPts < lineUnit * 4.5) {
          blk.para.leftIndentChars =
              std::clamp(std::round((firstIndentPts / std::max(8.0, first.fontSize)) * 2.0) / 2.0,
                         1.5, 4.0);
          blk.para.firstLineChars = -2.0;
        } else {
          blk.para.leftIndentChars = 2.0;
          blk.para.firstLineChars = -2.0;
        }
      } else if (firstIndentPts >= lineUnit * 1.1 && firstIndentPts <= lineUnit * 3.6) {
        firstIndented = true;
        const double chars =
            std::round((firstIndentPts / std::max(8.0, first.fontSize)) * 2.0) / 2.0;
        blk.para.firstLineChars = std::clamp(chars, 1.5, 3.0);
      }
    }

    RectD paraBox = first.box;
    double curBottom = first.box.y1;
    double lastLineRight = first.box.x1;
    double colLeft = first.box.x0;
    double colRight = first.box.x1;
    int mergedLineCount = 1;
    int fullWidthLines = (first.box.x1 >= bodyRight - std::max(lineUnit * 2.2, bodyWidth * 0.10)) ? 1 : 0;
    bool allSubsequentIndented = true;

    const double maxMergeGap = std::max(lineUnit * 1.35, medianLineGap * 1.55);

    if (heading == 0 && !isCentered && !isRightAligned && !firstIsCaption) {
      for (size_t j = i + 1; j < sorted.size(); ++j) {
        if (used[j]) continue;
        const TextLine& nxt = sorted[j];
        const double gapY = nxt.box.y0 - curBottom;
        if (gapY > maxMergeGap) break;
        if (gapY < -lineUnit * 0.45) continue;

        // Skip lines belonging to a different side-by-side column (they will form their own paragraph).
        if (nxt.box.x0 > colRight + lineUnit * 1.8 ||
            nxt.box.x1 < colLeft - lineUnit * 1.8) {
          continue;
        }

        // Stop if the previous line ended noticeably short of the right margin (end of paragraph).
        const bool prevEndedShort =
            (lastLineRight < bodyRight - std::max(lineUnit * 2.2, bodyWidth * 0.12));
        if (prevEndedShort &&
            (endsWithSentencePunct(blk.para.text) ||
             lastLineRight < bodyRight - std::max(lineUnit * 4.0, bodyWidth * 0.22))) {
          break;
        }

        // Stop if next line starts a new first-line-indented paragraph (when current paragraph
        // is already anchored near bodyLeft).
        const double nxtIndentPts = nxt.box.x0 - bodyLeft;
        const bool nxtLooksFirstIndented =
            (nxtIndentPts >= lineUnit * 1.1 && nxtIndentPts <= lineUnit * 3.6);
        if (nxtLooksFirstIndented &&
            (mergedLineCount >= 2 || !firstIndented ||
             std::fabs(nxt.box.x0 - first.box.x0) > lineUnit * 0.8)) {
          // If line 1 was indented and line 2 is ALSO indented at the same x0, it's either a
          // new 1-line indented paragraph (if line 1 ended short/punct) or an indented block quote.
          if (mergedLineCount >= 2 || !firstIndented || endsWithSentencePunct(blk.para.text)) {
            break;
          }
        }

        const CellAlign nxtAlign = classifyLineAlign(nxt);
        if (nxtAlign == CellAlign::Center || nxtAlign == CellAlign::Right) break;
        if (detectHeadingLevel(nxt, nxtAlign) > 0) break;

        // Allow returning from first-line indent back to bodyLeft, but reject unrelated X shifts.
        const double refLeft = std::min(colLeft, bodyLeft);
        if (std::fabs(nxt.box.x0 - refLeft) > lineUnit * 3.6 &&
            std::fabs(nxt.box.x0 - colLeft) > lineUnit * 2.5) {
          break;
        }

        if (std::fabs(nxt.fontSize - first.fontSize) > std::max(1.8, first.fontSize * 0.16)) break;
        const bool curTailBold = !blk.para.runs.empty() ? blk.para.runs.back().bold : first.bold;
        const bool nxtHeadBold = !nxt.runs.empty() ? nxt.runs.front().bold : nxt.bold;
        if (nxt.bold != first.bold && nxtHeadBold != curTailBold) break;
        if (startsWithListMarker(nxt.text)) break;
        if (isCaptionLine(nxt.text) && countCodepoints(nxt.text) <= 45) break;

        bool needSpace = false;
        if (!blk.para.text.empty() && !nxt.text.empty()) {
          const unsigned char lastCh = static_cast<unsigned char>(blk.para.text.back());
          const unsigned char firstCh = static_cast<unsigned char>(nxt.text.front());
          if (lastCh < 0x80 && firstCh < 0x80 && lastCh != '-') needSpace = true;
        }
        if (needSpace) blk.para.text.push_back(' ');
        blk.para.text += nxt.text;
        if (!blk.para.runs.empty()) {
          if (!nxt.runs.empty()) {
            appendRunsCoalesced(blk.para.runs, nxt.runs, needSpace);
          } else {
            DocRun fallbackRun;
            fallbackRun.text = nxt.text;
            fallbackRun.fontSizePt = std::clamp(nxt.fontSize, 8.0, 26.0);
            fallbackRun.bold = nxt.bold;
            appendRunsCoalesced(blk.para.runs, {fallbackRun}, needSpace);
          }
        }
        paraBox = rectUnion(paraBox, nxt.box);
        curBottom = std::max(curBottom, nxt.box.y1);
        lastLineRight = nxt.box.x1;
        colLeft = std::min(colLeft, nxt.box.x0);
        colRight = std::max(colRight, nxt.box.x1);
        ++mergedLineCount;
        if (nxt.box.x1 >= bodyRight - std::max(lineUnit * 2.2, bodyWidth * 0.10)) {
          ++fullWidthLines;
        }
        if (nxtIndentPts < lineUnit * 1.1) allSubsequentIndented = false;
        used[j] = 1;
      }
    }

    // If every line of a multi-line indented paragraph shares the same left indent, it is a
    // block-indented paragraph rather than a first-line-indented paragraph.
    if (firstIndented && mergedLineCount >= 2 && allSubsequentIndented) {
      blk.para.leftIndentChars = blk.para.firstLineChars;
      blk.para.firstLineChars = 0.0;
    }

    // Enable clean Word justification for multi-line full-width body paragraphs.
    if (heading == 0 && !isCentered && !isRightAligned && mergedLineCount >= 2 &&
        fullWidthLines >= 1) {
      blk.para.justify = true;
    }

    outItems.push_back({paraBox.y0, paraBox.x0, paraBox, std::move(blk)});
  }
}
// ---------------------------------------------------------------------------
// Scanned PDF / Standalone Image Page Analyzer (Full DL: DocOri + UVDoc +
// PP-DocLayoutV4 + PP-FormulaNet + TextlineOri + PP-OCR + Table Rec + VLM Chart)
// ---------------------------------------------------------------------------

void processRasterPage(const cv::Mat& pageBgrIn, const DocConvertOptions& opt,
                       DetModel* detModel, RecModel* recModel, ClsModel* docOriModel,
                       LayoutDetModel* layoutModel, TextlineOriModel* textlineOriModel,
                       FormulaRecModel* formulaModel, mineru::VlmEngine* vlmChartEngine,
                       Recognizer* tableRec, bool preferDeepLearning,
                       const std::atomic<bool>* cancel, std::vector<PageBlockItem>& outItems) {
  if (pageBgrIn.empty()) return;

  // 0) Optional document orientation correction (PP-LCNet_x1_0_doc_ori)
  cv::Mat pageBgr = pageBgrIn;
  if (docOriModel) {
    try {
      const auto [oriLbl, oriScore] = docOriModel->classifyWithScore(pageBgr);
      if (oriScore >= 0.80) {
        if (oriLbl == "90") {
          cv::Mat rot;
          cv::rotate(pageBgr, rot, cv::ROTATE_90_COUNTERCLOCKWISE);
          pageBgr = std::move(rot);
        } else if (oriLbl == "180") {
          cv::Mat rot;
          cv::rotate(pageBgr, rot, cv::ROTATE_180);
          pageBgr = std::move(rot);
        } else if (oriLbl == "270") {
          cv::Mat rot;
          cv::rotate(pageBgr, rot, cv::ROTATE_90_CLOCKWISE);
          pageBgr = std::move(rot);
        }
      }
    } catch (...) {
    }
  }

  // 0b) Optional neural document geometric unwarping (UVDoc) when clear perspective
  //     skew/curvature is detected on photographed pages.
  if (preferDeepLearning && hasNeuralUnwarpModel()) {
    std::array<cv::Point2f, 4> quad;
    if (preprocess_detail::probePerspectiveQuad(pageBgr, &quad)) {
      cv::Mat unwarped;
      if (tryNeuralUnwarp(pageBgr, unwarped) && !unwarped.empty()) {
        pageBgr = std::move(unwarped);
      }
    }
  }

  const int W = pageBgr.cols;
  const int H = pageBgr.rows;

  // 1) Full 25-class layout & reading-order detection (PP-DocLayoutV4 / PP-DocLayout_plus-L).
  struct OrderedRect {
    RectD rect;
    double score = 0.0;
    int readingOrder = -1;
    std::string label;
  };
  std::vector<OrderedRect> tableRegions;
  std::vector<OrderedRect> formulaRegions;
  std::vector<OrderedRect> layoutGraphicRegions;
  std::vector<OrderedRect> semanticTextRegions;
  std::vector<RectD> excludedRegions;  // headers, footers, page numbers, seals
  bool usedLayoutModel = false;
  if (layoutModel) {
    try {
      auto regions = layoutModel->detect(pageBgr, 0.35);
      usedLayoutModel = true;
      std::vector<OrderedRect> candTables, candFormulas, candGraphics, candTexts;
      for (const auto& reg : regions) {
        RectD r = {std::clamp(reg.box.x1, 0.0, static_cast<double>(W)),
                   std::clamp(reg.box.y1, 0.0, static_cast<double>(H)),
                   std::clamp(reg.box.x2, 0.0, static_cast<double>(W)),
                   std::clamp(reg.box.y2, 0.0, static_cast<double>(H))};
        if (r.w() < 16.0 || r.h() < 12.0) continue;
        OrderedRect oreg{r, reg.score, reg.readingOrder, reg.label};
        if (reg.label == "table" && reg.score >= 0.45 && r.w() >= 24.0 && r.h() >= 20.0) {
          candTables.push_back(std::move(oreg));
        } else if ((reg.label == "display_formula" || reg.label == "inline_formula") &&
                   reg.score >= 0.40) {
          candFormulas.push_back(std::move(oreg));
        } else if ((reg.label == "chart" || reg.label == "image") && reg.score >= 0.45) {
          if (!(r.w() > W * 0.95 && r.h() > H * 0.92)) {
            candGraphics.push_back(std::move(oreg));
          }
        } else if ((reg.label == "header" || reg.label == "footer" ||
                    reg.label == "header_image" || reg.label == "footer_image" ||
                    reg.label == "number" || reg.label == "seal" ||
                    reg.label == "formula_number") &&
                   reg.score >= 0.45) {
          excludedRegions.push_back(r);
        } else if ((reg.label == "doc_title" || reg.label == "paragraph_title" ||
                    reg.label == "figure_title" || reg.label == "text" ||
                    reg.label == "abstract" || reg.label == "content" ||
                    reg.label == "reference_content" || reg.label == "footnote" ||
                    reg.label == "aside_text" || reg.label == "vertical_text") &&
                   reg.score >= 0.40) {
          candTexts.push_back(std::move(oreg));
        }
      }
      auto nmsPush = [](std::vector<OrderedRect>& cands, std::vector<OrderedRect>& dst) {
        std::sort(cands.begin(), cands.end(),
                  [](const OrderedRect& a, const OrderedRect& b) { return a.score > b.score; });
        for (auto& kv : cands) {
          bool dup = false;
          for (const auto& ex : dst) {
            if (rectOverlapRatio(kv.rect, ex.rect) > 0.55 ||
                rectOverlapRatio(ex.rect, kv.rect) > 0.55) {
              dup = true;
              break;
            }
          }
          if (!dup) dst.push_back(std::move(kv));
        }
      };
      nmsPush(candTables, tableRegions);
      nmsPush(candFormulas, formulaRegions);
      nmsPush(candGraphics, layoutGraphicRegions);
      nmsPush(candTexts, semanticTextRegions);
      auto sortOrdered = [](std::vector<OrderedRect>& v) {
        std::sort(v.begin(), v.end(), [](const OrderedRect& a, const OrderedRect& b) {
          if (a.readingOrder >= 0 && b.readingOrder >= 0 && a.readingOrder != b.readingOrder) {
            return a.readingOrder < b.readingOrder;
          }
          if (std::fabs(a.rect.y0 - b.rect.y0) > 16.0) return a.rect.y0 < b.rect.y0;
          return a.rect.x0 < b.rect.x0;
        });
      };
      sortOrdered(tableRegions);
      sortOrdered(formulaRegions);
      sortOrdered(layoutGraphicRegions);
      sortOrdered(semanticTextRegions);
    } catch (...) {
      usedLayoutModel = false;
      tableRegions.clear();
      formulaRegions.clear();
      layoutGraphicRegions.clear();
      semanticTextRegions.clear();
      excludedRegions.clear();
    }
  }

  // Morphological fallback when layout model is unavailable or detected no tables
  if (tableRegions.empty()) {
    cv::Mat gray, bin;
    cv::cvtColor(pageBgr, gray, cv::COLOR_BGR2GRAY);
    cv::adaptiveThreshold(~gray, bin, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 15, -6);
    cv::Mat hLines = bin.clone();
    cv::Mat vLines = bin.clone();
    const int hSize = std::max(25, W / 22);
    const int vSize = std::max(25, H / 28);
    cv::Mat hKern = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hSize, 1));
    cv::Mat vKern = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vSize));
    cv::erode(hLines, hLines, hKern);
    cv::dilate(hLines, hLines, hKern);
    cv::erode(vLines, vLines, vKern);
    cv::dilate(vLines, vLines, vKern);

    cv::Mat gridMask = hLines | vLines;
    cv::Mat joints = hLines & vLines;
    cv::Mat kClose = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(11, 11));
    cv::dilate(gridMask, gridMask, kClose);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(gridMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& cnt : contours) {
      const cv::Rect rc = cv::boundingRect(cnt);
      if (rc.width < W * 0.25 || rc.height < 60) continue;
      const int jointCount = cv::countNonZero(joints(rc));
      if (jointCount < 6) continue;
      tableRegions.push_back({{static_cast<double>(rc.x), static_cast<double>(rc.y),
                               static_cast<double>(rc.x + rc.width),
                               static_cast<double>(rc.y + rc.height)},
                              1.0, -1, "table"});
    }
    std::sort(tableRegions.begin(), tableRegions.end(),
              [](const OrderedRect& a, const OrderedRect& b) {
                if (std::fabs(a.rect.y0 - b.rect.y0) > 16.0) return a.rect.y0 < b.rect.y0;
                return a.rect.x0 < b.rect.x0;
              });
  }

  // Run reusable Recognizer directly in memory via runMat (zero temporary disk files or reloads).
  std::vector<RectD> confirmedTableRects;
  if (!tableRegions.empty() && tableRec) {
    for (const OrderedRect& oreg : tableRegions) {
      const RectD& trc = oreg.rect;
      if (cancel && cancel->load()) throw Cancelled();
      const int padX = 10;
      const int padY = 10;
      const int x0 = std::max(0, static_cast<int>(std::floor(trc.x0)) - padX);
      const int y0 = std::max(0, static_cast<int>(std::floor(trc.y0)) - padY);
      const int x1 = std::min(W, static_cast<int>(std::ceil(trc.x1)) + padX);
      const int y1 = std::min(H, static_cast<int>(std::ceil(trc.y1)) + padY);
      if (x1 - x0 < 32 || y1 - y0 < 24) continue;
      const RectD paddedRect = {static_cast<double>(x0), static_cast<double>(y0),
                                static_cast<double>(x1), static_cast<double>(y1)};
      cv::Mat crop = pageBgr(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();
      try {
        auto tables = tableRec->runMat(crop, nullptr, cancel);
        bool anyAdded = false;
        for (auto& t : tables) {
          if (t.grid.empty()) continue;
          DocBlock blk;
          blk.kind = DocBlock::Kind::Table;
          blk.table.grid = std::move(t.grid);
          blk.table.spans = std::move(t.spans);
          blk.table.aligns = std::move(t.aligns);
          blk.table.colPx = std::move(t.colPx);
          blk.table.rowPx = std::move(t.rowPx);
          outItems.push_back({paddedRect.y0, paddedRect.x0, paddedRect, std::move(blk),
                              oreg.readingOrder});
          anyAdded = true;
        }
        if (anyAdded) confirmedTableRects.push_back(paddedRect);
      } catch (const Cancelled&) {
        throw;
      } catch (...) {
        // Unrecognized grid region remains eligible for OCR/image fallback below.
      }
    }
  }

  // 1b) Neural Formula Recognition (PP-FormulaNet_plus-M -> native Word OMML equations)
  std::vector<RectD> consumedFormulaRects;
  for (const OrderedRect& freg : formulaRegions) {
    if (cancel && cancel->load()) throw Cancelled();
    const RectD& fr = freg.rect;
    bool inTable = false;
    for (const auto& trc : confirmedTableRects) {
      if (rectOverlapRatio(fr, trc) > 0.35) {
        inTable = true;
        break;
      }
    }
    if (inTable) continue;
    const int pad = 4;
    const int x0 = std::clamp(static_cast<int>(std::floor(fr.x0)) - pad, 0, W - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(fr.y0)) - pad, 0, H - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(fr.x1)) + pad, x0 + 1, W);
    const int y1 = std::clamp(static_cast<int>(std::ceil(fr.y1)) + pad, y0 + 1, H);
    if (x1 - x0 < 12 || y1 - y0 < 10) continue;
    cv::Mat crop = pageBgr(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();

    std::string latex;
    if (formulaModel) {
      try {
        latex = formulaModel->recognize(crop);
      } catch (...) {
        latex.clear();
      }
    }
    const double widthIn = std::clamp((fr.w() / static_cast<double>(W)) * 6.0, 0.8, 5.8);
    const double heightIn =
        std::clamp(widthIn * (static_cast<double>(crop.rows) / std::max(1.0, static_cast<double>(crop.cols))),
                   0.3, 2.5);
    DocBlock blk;
    blk.kind = DocBlock::Kind::Formula;
    blk.formula.latex = std::move(latex);
    blk.formula.display = (freg.label != "inline_formula");
    blk.formula.widthIn = widthIn;
    blk.formula.heightIn = heightIn;
    encodeMatToPng(crop, blk.formula.fallbackPng);
    outItems.push_back({fr.y0, fr.x0, fr, std::move(blk), freg.readingOrder});
    consumedFormulaRects.push_back(fr);
  }

  // 2) Graphic / chart regions outside confirmed tables:
  //    Use PP-DocLayoutV4 chart/image boxes when available (avoids turning colored headers
  //    or red seals into images); fall back to HSV saturation grouping only without layout model.
  std::vector<OrderedRect> graphicRegions;
  if (usedLayoutModel) {
    for (const auto& oreg : layoutGraphicRegions) {
      bool inTable = false;
      for (const auto& trc : confirmedTableRects) {
        if (rectOverlapRatio(oreg.rect, trc) > 0.30 || rectOverlapRatio(trc, oreg.rect) > 0.30) {
          inTable = true;
          break;
        }
      }
      if (!inTable) graphicRegions.push_back(oreg);
    }
  } else {
    cv::Mat hsv, satMask;
    cv::cvtColor(pageBgr, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 48, 40), cv::Scalar(180, 255, 245), satMask);
    for (const auto& trc : confirmedTableRects) {
      cv::Rect rc(static_cast<int>(trc.x0), static_cast<int>(trc.y0),
                  std::max(1, static_cast<int>(trc.w())),
                  std::max(1, static_cast<int>(trc.h())));
      rc &= cv::Rect(0, 0, W, H);
      if (rc.width > 0 && rc.height > 0) satMask(rc).setTo(0);
    }
    const int dilX = std::max(18, W / 28);
    const int dilY = std::max(14, H / 36);
    cv::Mat kDil = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(dilX, dilY));
    cv::Mat grouped;
    cv::dilate(satMask, grouped, kDil);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(grouped, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<RectD> rawG;
    for (const auto& cnt : contours) {
      const cv::Rect rc = cv::boundingRect(cnt);
      if (rc.width < std::max(90, W / 7) || rc.height < std::max(70, H / 12)) continue;
      if (rc.width > W * 0.96 && rc.height > H * 0.92) continue;
      const int padX = std::max(24, static_cast<int>(rc.width * 0.14));
      const int padY = std::max(24, static_cast<int>(rc.height * 0.18));
      rawG.push_back({static_cast<double>(std::max(0, rc.x - padX)),
                      static_cast<double>(std::max(0, rc.y - padY)),
                      static_cast<double>(std::min(W, rc.x + rc.width + padX)),
                      static_cast<double>(std::min(H, rc.y + rc.height + padY))});
    }
    clusterGraphicRectsAvoidTables(rawG, 20.0, confirmedTableRects);
    for (const auto& gr : rawG) graphicRegions.push_back({gr, 1.0, -1, "chart"});
  }

  // 3) Run local OCR (with neural textline orientation) to recover body text & chart labels
  std::vector<TextLine> ocrLines;
  if (detModel && recModel) {
    std::vector<double> detScores;
    auto polys = detModel->run(pageBgr, &detScores, false);
    std::vector<cv::Mat> crops;
    std::vector<RectD> boxes;
    crops.reserve(polys.size());
    boxes.reserve(polys.size());
    for (const auto& poly : polys) {
      cv::Rect rc = cv::boundingRect(poly);
      rc &= cv::Rect(0, 0, W, H);
      if (rc.width < 4 || rc.height < 6) continue;
      const RectD rb = {static_cast<double>(rc.x), static_cast<double>(rc.y),
                        static_cast<double>(rc.x + rc.width),
                        static_cast<double>(rc.y + rc.height)};
      bool skip = false;
      for (const auto& trc : confirmedTableRects) {
        if (rectOverlapRatio(rb, trc) > 0.35) { skip = true; break; }
      }
      if (!skip) {
        for (const auto& fr : consumedFormulaRects) {
          if (rectOverlapRatio(rb, fr) > 0.45) { skip = true; break; }
        }
      }
      if (!skip) {
        for (const auto& ex : excludedRegions) {
          if (rectOverlapRatio(rb, ex) > 0.50) { skip = true; break; }
        }
      }
      if (skip) continue;
      crops.push_back(pageBgr(rc).clone());
      boxes.push_back(rb);
    }
    if (!crops.empty()) {
      if (textlineOriModel) {
        try {
          auto oriPreds = textlineOriModel->classifyBatch(crops);
          for (size_t k = 0; k < oriPreds.size() && k < crops.size(); ++k) {
            if (oriPreds[k].first == 180 && oriPreds[k].second >= 0.90) {
              cv::Mat flipped;
              cv::rotate(crops[k], flipped, cv::ROTATE_180);
              crops[k] = std::move(flipped);
            }
          }
        } catch (...) {
        }
      }
      auto recs = recModel->recognizeMany(crops, cancel);
      const double effDpi = (opt.renderDpi >= 72 && opt.renderDpi <= 600) ? opt.renderDpi : 200.0;
      for (size_t i = 0; i < recs.size() && i < boxes.size(); ++i) {
        std::string txt = trimUtf8(recs[i].text);
        if (txt.empty() || recs[i].score < 0.35) continue;
        TextLine tl;
        tl.box = boxes[i];
        tl.fontSize = std::clamp(boxes[i].h() * 72.0 / effDpi, 8.0, 24.0);
        tl.text = std::move(txt);
        ocrLines.push_back(std::move(tl));
      }
    }
  }

  // 4) Process graphic / chart regions (CV chart extraction + MinerU2.5-Pro VLM neural chart fallback)
  for (const OrderedRect& oreg : graphicRegions) {
    const RectD& gr = oreg.rect;
    const int x0 = std::clamp(static_cast<int>(std::floor(gr.x0)), 0, W - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(gr.y0)), 0, H - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(gr.x1)), x0 + 1, W);
    const int y1 = std::clamp(static_cast<int>(std::ceil(gr.y1)), y0 + 1, H);
    cv::Mat crop = pageBgr(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    const double widthIn = std::clamp((gr.w() / static_cast<double>(W)) * 6.2, 2.2, 6.1);
    double heightIn =
        widthIn * (static_cast<double>(crop.rows) / std::max(1.0, static_cast<double>(crop.cols)));
    heightIn = std::clamp(heightIn, 1.4, 5.2);

    std::vector<TextLine> regionLabels;
    for (const auto& tl : ocrLines) {
      if (rectOverlapRatio(tl.box, gr) > 0.45) regionLabels.push_back(tl);
    }

    if (opt.tryEditableCharts && (oreg.label == "chart" || !usedLayoutModel)) {
      DocChart ch = tryExtractEditableChart(gr, regionLabels, {}, crop, widthIn, heightIn, false);
      if (ch.confidence < 0.55 && vlmChartEngine && oreg.label == "chart") {
        DocChart vlmCh;
        vlmCh.widthIn = widthIn;
        vlmCh.heightIn = heightIn;
        if (vlmChartEngine->extractChart(crop, vlmCh, cancel) && vlmCh.confidence >= 0.55) {
          ch = std::move(vlmCh);
        }
      }
      if (ch.confidence >= 0.55) {
        DocBlock blk;
        blk.kind = DocBlock::Kind::Chart;
        blk.chart = std::move(ch);
        outItems.push_back({gr.y0, gr.x0, gr, std::move(blk), oreg.readingOrder});
        continue;
      }
    }
    DocBlock blk;
    blk.kind = DocBlock::Kind::Image;
    encodeMatToPng(crop, blk.image.pngBytes);
    blk.image.pixelW = crop.cols;
    blk.image.pixelH = crop.rows;
    blk.image.widthIn = widthIn;
    blk.image.heightIn = heightIn;
    outItems.push_back({gr.y0, gr.x0, gr, std::move(blk), oreg.readingOrder});
  }

  // 5) Remaining OCR lines outside tables, formulas & graphics:
  //    Group semantically by PP-DocLayoutV4 text/title/caption regions (preserving neural
  //    reading order) and fall back to buildParagraphBlocks for any uncovered lines.
  std::vector<TextLine> bodyLines;
  for (const auto& tl : ocrLines) {
    if (isStandalonePageNumberLine(tl, static_cast<double>(W), static_cast<double>(H))) continue;
    bool covered = false;
    for (const auto& oreg : graphicRegions) {
      if (rectOverlapRatio(tl.box, oreg.rect) > 0.45) {
        covered = true;
        break;
      }
    }
    if (!covered) bodyLines.push_back(tl);
  }

  if (usedLayoutModel && !semanticTextRegions.empty() && !bodyLines.empty()) {
    std::vector<char> lineUsed(bodyLines.size(), 0);
    for (const OrderedRect& treg : semanticTextRegions) {
      std::vector<TextLine> regLines;
      for (size_t i = 0; i < bodyLines.size(); ++i) {
        if (lineUsed[i]) continue;
        if (rectOverlapRatio(bodyLines[i].box, treg.rect) > 0.45) {
          regLines.push_back(bodyLines[i]);
          lineUsed[i] = 1;
        }
      }
      if (regLines.empty()) continue;
      std::sort(regLines.begin(), regLines.end(), [](const TextLine& a, const TextLine& b) {
        if (std::fabs(a.box.y0 - b.box.y0) > 6.0) return a.box.y0 < b.box.y0;
        return a.box.x0 < b.box.x0;
      });
      std::string joined;
      double sumFont = 0.0;
      for (size_t i = 0; i < regLines.size(); ++i) {
        if (i > 0) joined += (treg.label == "doc_title" || treg.label == "paragraph_title") ? " " : "";
        joined += regLines[i].text;
        sumFont += regLines[i].fontSize;
      }
      DocBlock blk;
      blk.kind = DocBlock::Kind::Paragraph;
      blk.para.text = std::move(joined);
      blk.para.fontSizePt = std::clamp(sumFont / static_cast<double>(regLines.size()), 9.0, 22.0);
      if (treg.label == "doc_title") {
        blk.para.headingLevel = 1;
        blk.para.bold = true;
        blk.para.align = CellAlign::Center;
      } else if (treg.label == "paragraph_title") {
        blk.para.headingLevel = 2;
        blk.para.bold = true;
      } else if (treg.label == "figure_title") {
        blk.para.align = CellAlign::Center;
        blk.para.fontSizePt = 9.5;
      } else if (treg.label == "footnote") {
        blk.para.fontSizePt = 8.5;
      } else {
        blk.para.justify = true;
      }
      outItems.push_back({treg.rect.y0, treg.rect.x0, treg.rect, std::move(blk),
                          treg.readingOrder});
    }
    std::vector<TextLine> leftover;
    for (size_t i = 0; i < bodyLines.size(); ++i) {
      if (!lineUsed[i]) leftover.push_back(bodyLines[i]);
    }
    if (!leftover.empty()) {
      buildParagraphBlocks(leftover, static_cast<double>(W), outItems);
    }
  } else {
    buildParagraphBlocks(bodyLines, static_cast<double>(W), outItems);
  }
}

}  // namespace

DocWriteStats convertDocumentToDocx(const std::string& inputPath, const std::string& outDocxPath,
                                    const ModelDirs& dirs, const DocConvertOptions& opt,
                                    const ProgressFn& progress,
                                    const std::atomic<bool>* cancel,
                                    const Recognizer::ProvisionFn& provision) {
  auto report = [&](int pct, const std::wstring& msg) {
    if (progress) progress(pct, msg);
  };
  auto checkCancel = [&]() {
    if (cancel && cancel->load()) throw Cancelled();
  };

  const int effRenderDpi = (opt.renderDpi >= 72 && opt.renderDpi <= 600) ? opt.renderDpi : 200;
  DocConvertOptions effOpt = opt;
  effOpt.renderDpi = effRenderDpi;

  RichDocument doc;
  std::unique_ptr<DetModel> detModel;
  std::unique_ptr<RecModel> recModel;
  std::unique_ptr<ClsModel> docOriModel;
  std::unique_ptr<LayoutDetModel> layoutModel;
  std::unique_ptr<TextlineOriModel> textlineOriModel;
  std::unique_ptr<FormulaRecModel> formulaModel;
  std::unique_ptr<mineru::VlmEngine> vlmChartEngine;
  std::unique_ptr<Recognizer> tableRec;
  bool rasterModelsInit = false;
  auto resolveOptSub = [&](const std::string& explicitDir, const char* defSub) -> std::string {
    if (!explicitDir.empty()) return explicitDir;
    if (!dirs.preferDeepLearning || dirs.modelsRoot.empty()) return {};
    std::string p = dirs.modelsRoot;
    if (!p.empty() && p.back() != '/' && p.back() != '\\') p.push_back('/');
    p += defSub;
    const DWORD attr = GetFileAttributesW((widenUtf8(p) + L"\\model.onnx").c_str());
    return (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0) ? p : std::string{};
  };
  auto ensureRasterModels = [&]() {
    if (rasterModelsInit) return;
    checkCancel();
    rasterModelsInit = true;
    if (dirs.preferDeepLearning) {
      NeuralModelPaths np;
      np.uvdoc = resolveOptSub(dirs.uvdoc, "UVDoc");
      np.superRes = resolveOptSub(dirs.superRes, "RealESRGAN_x4v3");
      np.watermarkDet = resolveOptSub(dirs.watermarkDet, "WatermarkDet_YOLO11");
      np.lama = resolveOptSub(dirs.lama, "LaMa");
      setNeuralServicePaths(np);
    }
    auto ensureReqModel = [&](const std::string& modelDir) {
      if (modelDir.empty() || !provision) return;
      std::string perr;
      if (!provision(modelDir, perr)) {
        checkCancel();
        throw std::runtime_error(perr.empty() ? ("模型准备失败：" + modelDir) : perr);
      }
      checkCancel();
    };
    auto ensureOptModel = [&](const std::string& modelDir) -> bool {
      if (modelDir.empty()) return false;
      if (!provision) return true;
      std::string perr;
      if (!provision(modelDir, perr)) {
        checkCancel();
        return false;
      }
      checkCancel();
      return true;
    };
    EngineOptions eopt;
    eopt.device = (dirs.ocrDevice == OcrDevice::Cpu)
                      ? PaddleDevice::Cpu
                      : (dirs.ocrDevice == OcrDevice::Gpu ? PaddleDevice::Gpu : PaddleDevice::Auto);
    eopt.gpuId = dirs.ocrGpuId;
    if (!dirs.det.empty() && !dirs.rec.empty()) {
      ensureReqModel(dirs.det);
      ensureReqModel(dirs.rec);
      detModel = std::make_unique<DetModel>(dirs.det, eopt);
      recModel = std::make_unique<RecModel>(dirs.rec, eopt);
    }
    if (!dirs.docOri.empty() && ensureOptModel(dirs.docOri)) {
      try {
        docOriModel = std::make_unique<ClsModel>(dirs.docOri, eopt);
      } catch (const std::exception& e) {
        TR_LOG_WARN("docx", "optional docOri model load failed: %s", e.what());
      } catch (...) {
        TR_LOG_WARN("docx", "optional docOri model load failed (unknown exception)");
      }
    }
    // Prefer PP-DocLayoutV4 (25 classes + pointer-network reading order) when installed.
    std::string effLayoutDir = resolveOptSub("", "PP-DocLayoutV4");
    if (effLayoutDir.empty()) effLayoutDir = dirs.layoutDet;
    if (!effLayoutDir.empty() && ensureOptModel(effLayoutDir)) {
      try {
        layoutModel = std::make_unique<LayoutDetModel>(effLayoutDir, eopt);
      } catch (const std::exception& e) {
        TR_LOG_WARN("docx", "optional layoutDet model load failed: %s", e.what());
      } catch (...) {
        TR_LOG_WARN("docx", "optional layoutDet model load failed (unknown exception)");
      }
    }
    const std::string effTextlineOri = resolveOptSub(dirs.textlineOri, "PP-LCNet_x1_0_textline_ori");
    if (!effTextlineOri.empty() && ensureOptModel(effTextlineOri)) {
      try {
        textlineOriModel = std::make_unique<TextlineOriModel>(effTextlineOri, eopt);
      } catch (const std::exception& e) {
        TR_LOG_WARN("docx", "optional textlineOri model load failed: %s", e.what());
      } catch (...) {
      }
    }
    const std::string effFormulaDir = resolveOptSub(dirs.formulaRec, "PP-FormulaNet_plus-M");
    if (!effFormulaDir.empty() && ensureOptModel(effFormulaDir)) {
      try {
        formulaModel = std::make_unique<FormulaRecModel>(effFormulaDir, eopt);
      } catch (const std::exception& e) {
        TR_LOG_WARN("docx", "optional formulaRec model load failed: %s", e.what());
      } catch (...) {
      }
    }
    if (effOpt.tryEditableCharts && dirs.preferDeepLearning && !dirs.modelsRoot.empty()) {
      VlmOptions vlmOpts = dirs.vlm;
      std::string vlmErr;
      if (mineru::resolveVlmModelFiles(dirs.modelsRoot, vlmOpts, vlmErr) &&
          mineru::checkVlmRuntime(dirs.modelsRoot, vlmOpts, vlmErr)) {
        try {
          const int cpuThreads = std::max(1, detectHardwareProfile().perfCores);
          vlmChartEngine = std::make_unique<mineru::VlmEngine>(vlmOpts, dirs.modelsRoot, cpuThreads);
        } catch (...) {
          vlmChartEngine.reset();
        }
      }
    }
    if (!dirs.det.empty() || dirs.useTencentOcr || dirs.useCloudOcr ||
        isMinerUVlmAlgorithm(dirs.tableAlgorithm)) {
      ModelDirs tableDirs = dirs;
      tableDirs.cleanup = ImageCleanupConfig{};  // pageBgr is already cleaned if active
      // Respect caller's tableAlgorithm (defaults to Auto: wired -> built-in -> VLM fallback)
      tableRec = std::make_unique<Recognizer>(tableDirs, provision, /*multiTable=*/true);
    }
  };

  if (isPdfPath(inputPath)) {
    report(5, L"正在打开 PDF 文档...");
    PdfOpenStatus openStatus = PdfOpenStatus::Ok;
    std::wstring why;
    PdfDoc pdfDoc = PdfDoc::open(inputPath, effOpt.pdf.password, &openStatus, &why, cancel);
    if (openStatus == PdfOpenStatus::PasswordRequired) {
      throw std::runtime_error(effOpt.pdf.password.empty()
                                   ? "PDF 已加密，请提供打开密码（命令行使用 --pdf-password）"
                                   : "PDF 密码错误，请检查后重试");
    }
    if (!pdfDoc.isOpen()) {
      throw std::runtime_error("无法打开 PDF：" + narrowUtf8(why));
    }
    const int totalPages = pdfDoc.pageCount();
    std::vector<int> pages;
    std::string pageErr;
    if (!parsePdfPageRange(effOpt.pdf.pageRange, totalPages, &pages, &pageErr)) {
      throw std::runtime_error("PDF 页码范围无效：" + pageErr);
    }
    if (pages.empty()) {
      for (int p = 0; p < totalPages; ++p) pages.push_back(p);
    }

    std::string fileBytes;
    {
      std::wstring rwhy;
      if (!readFileBytes(inputPath, fileBytes, &rwhy)) {
        throw std::runtime_error("无法读取 PDF 文件：" + narrowUtf8(rwhy));
      }
    }

    FPDF_DOCUMENT rawDoc = nullptr;
    if (effOpt.pdf.textLayer) {
      std::lock_guard<std::mutex> lock(pdfiumMutex());
      rawDoc = FPDF_LoadMemDocument(
          fileBytes.data(), static_cast<int>(fileBytes.size()),
          effOpt.pdf.password.empty() ? nullptr : effOpt.pdf.password.c_str());
    }
    struct RawDocGuard {
      FPDF_DOCUMENT d = nullptr;
      ~RawDocGuard() {
        if (d) {
          std::lock_guard<std::mutex> lock(pdfiumMutex());
          FPDF_CloseDocument(d);
        }
      }
    } docGuard{rawDoc};

    // Lightweight multi-page pre-pass to cache electronic PDF text lines and detect
    // repeating running headers/footers in the top/bottom 11% margin zones.
    struct CachedPdfPageText {
      bool loaded = false;
      double pageW = 595.0;
      double pageH = 842.0;
      std::vector<TextLine> lines;
    };
    std::vector<CachedPdfPageText> cachedPageTexts(pages.size());
    std::set<std::string> repeatingHeaders;
    std::set<std::string> repeatingFooters;
    if (rawDoc && effOpt.pdf.textLayer && pages.size() >= 2) {
      std::map<std::string, int> topPageCounts;
      std::map<std::string, int> botPageCounts;
      for (size_t pi = 0; pi < pages.size(); ++pi) {
        checkCancel();
        const int page0 = pages[pi];
        const bool cleanupThisPage =
            dirs.cleanup.isActive() &&
            (dirs.cleanup.applyToAllPdfPages || dirs.cleanup.targetPdfPage < 0 ||
             dirs.cleanup.targetPdfPage == page0);
        if (cleanupThisPage) continue;
        std::lock_guard<std::mutex> lock(pdfiumMutex());
        FPDF_PAGE page = FPDF_LoadPage(rawDoc, page0);
        if (!page) continue;
        auto& cp = cachedPageTexts[pi];
        cp.pageW = std::max(1.0, static_cast<double>(FPDF_GetPageWidthF(page)));
        cp.pageH = std::max(1.0, static_cast<double>(FPDF_GetPageHeightF(page)));
        const Affine2D ptd = buildPageToDisplay(page, cp.pageW, cp.pageH);
        extractPdfPageTextLines(page, ptd, cp.lines);
        cp.loaded = true;
        FPDF_ClosePage(page);

        std::set<std::string> pageTopKeys;
        std::set<std::string> pageBotKeys;
        for (const auto& tl : cp.lines) {
          if (tl.box.h() > cp.pageH * 0.05) continue;
          const double cy = tl.box.cy();
          const bool isTop = cy < cp.pageH * 0.11;
          const bool isBot = cy > cp.pageH * 0.89;
          if (!isTop && !isBot) continue;
          const std::string key = normalizeRunningMarginText(tl.text);
          if (key.empty()) continue;
          if (isTop) pageTopKeys.insert(key);
          if (isBot) pageBotKeys.insert(key);
        }
        for (const auto& k : pageTopKeys) ++topPageCounts[k];
        for (const auto& k : pageBotKeys) ++botPageCounts[k];
      }
      const int minRepeat = static_cast<int>(std::max<size_t>(2, (pages.size() + 1) / 2));
      for (const auto& kv : topPageCounts) {
        if (kv.second >= minRepeat) repeatingHeaders.insert(kv.first);
      }
      for (const auto& kv : botPageCounts) {
        if (kv.second >= minRepeat) repeatingFooters.insert(kv.first);
      }
    }

    for (size_t pi = 0; pi < pages.size(); ++pi) {
      checkCancel();
      const int page0 = pages[pi];
      const int page1 = page0 + 1;
      const int basePct = 10 + static_cast<int>((pi * 80) / std::max<size_t>(1, pages.size()));
      report(basePct, L"正在解析第 " + std::to_wstring(page1) + L" / " +
                          std::to_wstring(totalPages) + L" 页（文字、表格与图表）...");
      const bool cleanupThisPage =
          dirs.cleanup.isActive() &&
          (dirs.cleanup.applyToAllPdfPages || dirs.cleanup.targetPdfPage < 0 ||
           dirs.cleanup.targetPdfPage == page0);

      std::vector<TextLine> pdfLines;
      std::vector<RectD> imageRects;
      std::vector<RectD> vectorGraphicRects;
      std::vector<VectorBar> vectorBars;
      std::vector<AxisRuleSeg> axisLines;
      std::vector<PdfPageExtractedTable> extractedTables;
      double pageW = 595.28;
      double pageH = 841.89;
      double pageWPt = 595.28;
      double pageHPt = 841.89;

      if (rawDoc && effOpt.pdf.textLayer && !cleanupThisPage) {
        std::lock_guard<std::mutex> lock(pdfiumMutex());
        FPDF_PAGE page = FPDF_LoadPage(rawDoc, page0);
        if (page) {
          pageW = std::max(1.0, static_cast<double>(FPDF_GetPageWidthF(page)));
          pageH = std::max(1.0, static_cast<double>(FPDF_GetPageHeightF(page)));
          pageWPt = pageW;
          pageHPt = pageH;
          const Affine2D ptd = buildPageToDisplay(page, pageW, pageH);
          if (cachedPageTexts[pi].loaded) {
            pdfLines = std::move(cachedPageTexts[pi].lines);
          } else {
            extractPdfPageTextLines(page, ptd, pdfLines);
          }
          extractPdfSinglePageTablesLocked(page, page1, &extractedTables);

          const int objCount = FPDFPage_CountObjects(page);
          const Affine2D ident;
          for (int oi = 0; oi < objCount; ++oi) {
            inspectPdfObjectRecursive(FPDFPage_GetObject(page, oi), ident, ptd, pageW, pageH,
                                      imageRects, vectorGraphicRects, vectorBars, axisLines, 0);
          }
          FPDF_ClosePage(page);
        }
      }

      std::vector<PageBlockItem> pageItems;

      // Electronic PDF path when textLayer is enabled, no pixel cleanup is active on this page,
      // and the page carries a meaningful text layer.
      if (effOpt.pdf.textLayer && !cleanupThisPage && pdfLines.size() >= 4) {
        // 1) Emit per-page native tables paired 1-to-1 with exact geometric display bounding boxes
        std::vector<RectD> tableRects;
        tableRects.reserve(extractedTables.size());
        for (auto& hit : extractedTables) {
          if (hit.table.grid.empty()) continue;
          const RectD trc = {std::max(0.0, hit.box.x0 * pageW - 2.0),
                             std::max(0.0, hit.box.y0 * pageH - 2.0),
                             std::min(pageW, hit.box.x1 * pageW + 2.0),
                             std::min(pageH, hit.box.y1 * pageH + 2.0)};
          tableRects.push_back(trc);

          DocBlock blk;
          blk.kind = DocBlock::Kind::Table;
          blk.table.grid = std::move(hit.table.grid);
          blk.table.spans = std::move(hit.table.spans);
          blk.table.aligns = std::move(hit.table.aligns);
          blk.table.colPx = std::move(hit.table.colPx);
          blk.table.rowPx = std::move(hit.table.rowPx);
          const double tblFrac = trc.w() / std::max(1.0, pageW);
          blk.table.widthRatio = (tblFrac >= 0.72) ? 1.0 : std::clamp(tblFrac / 0.76, 0.65, 1.0);
          pageItems.push_back({trc.y0, trc.x0, trc, std::move(blk)});
        }
        // 2) Cluster vector graphic regions outside table areas (kept separate from pure embedded images
        //    so embedded photos/diagrams are NEVER padded into surrounding headings or captions).
        std::vector<RectD> vectorClusters;
        for (const auto& r : vectorGraphicRects) {
          bool inTbl = false;
          for (const auto& trc : tableRects) {
            if (rectOverlapRatio(r, trc) > 0.50) {
              inTbl = true;
              break;
            }
          }
          if (!inTbl) vectorClusters.push_back(r);
        }
        std::vector<AxisRuleSeg> nonTableAxes;
        for (const auto& al : axisLines) {
          bool inTbl = false;
          for (const auto& trc : tableRects) {
            if (rectOverlapRatio(al.box, trc) > 0.35 || rectsOverlap(al.box, trc, 4.0)) {
              inTbl = true;
              break;
            }
          }
          if (!inTbl) {
            // Skip page header/footer rules and section divider rules
            const double ny = al.box.cy() / pageH;
            if (al.horiz && al.box.w() > pageW * 0.72 && (ny < 0.14 || ny > 0.88)) continue;
            vectorClusters.push_back(al.box);
            nonTableAxes.push_back(al);
          }
        }
        clusterGraphicRectsAvoidTables(vectorClusters, 18.0, tableRects);
        // Absorb nearby small legend swatches (e.g., pie/line legend to the right or top of a chart)
        std::vector<RectD> mainChartRects;
        for (const auto& r : vectorClusters) {
          if (r.w() < 65.0 || r.h() < 45.0) continue;
          bool hitsTbl = false;
          for (const auto& trc : tableRects) {
            if (rectOverlapRatio(trc, r) > 0.20 || rectOverlapRatio(r, trc) > 0.25) {
              hitsTbl = true;
              break;
            }
          }
          if (!hitsTbl) mainChartRects.push_back(r);
        }
        for (auto& gr : mainChartRects) {
          for (const auto& vb : vectorBars) {
            const bool isSmallSwatch = (vb.box.w() <= 32.0 && vb.box.h() <= 24.0);
            if (!isSmallSwatch) continue;
            const bool rightNear = (vb.box.x0 >= gr.x1 - 4.0 && vb.box.x0 <= gr.x1 + 80.0 &&
                                    vb.box.cy() >= gr.y0 - 16.0 && vb.box.cy() <= gr.y1 + 16.0);
            const bool topNear = (vb.box.y1 <= gr.y0 + 4.0 && vb.box.y0 >= gr.y0 - 32.0 &&
                                  vb.box.cx() >= gr.x0 - 20.0 && vb.box.cx() <= gr.x1 + 40.0);
            if (rightNear || topNear) {
              gr = rectUnion(gr, vb.box);
              for (const auto& tl : pdfLines) {
                if (tl.box.x0 >= vb.box.x1 - 2.0 && tl.box.x0 <= vb.box.x1 + 24.0 &&
                    std::fabs(tl.box.cy() - vb.box.cy()) <= std::max(10.0, tl.fontSize * 0.9)) {
                  gr = rectUnion(gr, tl.box);
                }
              }
            }
          }
        }

        // Pure embedded images (not overlapping tables or vector charts) keep their EXACT bounds
        std::vector<RectD> pureImageRects;
        std::vector<bool> chartHasEmbeddedImage(mainChartRects.size(), false);
        for (const auto& ir : imageRects) {
          bool inTbl = false;
          for (const auto& trc : tableRects) {
            if (rectOverlapRatio(ir, trc) > 0.60) {
              inTbl = true;
              break;
            }
          }
          if (inTbl) continue;
          bool mergedIntoChart = false;
          for (size_t ci = 0; ci < mainChartRects.size(); ++ci) {
            if (rectsOverlap(ir, mainChartRects[ci], 12.0)) {
              mainChartRects[ci] = rectUnion(mainChartRects[ci], ir);
              chartHasEmbeddedImage[ci] = true;
              mergedIntoChart = true;
              break;
            }
          }
          if (!mergedIntoChart) pureImageRects.push_back(ir);
        }

        std::vector<RectD> expandedCharts;
        expandedCharts.reserve(mainChartRects.size());
        for (const auto& gr : mainChartRects) {
          RectD ex = {std::max(0.0, gr.x0 - 64.0), std::max(0.0, gr.y0 - 16.0),
                      std::min(pageW, gr.x1 + 24.0), std::min(pageH, gr.y1 + 28.0)};
          expandedCharts.push_back(ex);
        }

        cv::Mat pageBgr;
        if (!expandedCharts.empty() || !pureImageRects.empty()) {
          std::wstring rwhy;
          pdfDoc.renderPageBgr(page0, effRenderDpi, 3200, &pageBgr, &rwhy, cancel);
        }

        auto cropPageRegion = [&](const RectD& r) -> cv::Mat {
          if (pageBgr.empty()) return {};
          const double sx = static_cast<double>(pageBgr.cols) / pageW;
          const double sy = static_cast<double>(pageBgr.rows) / pageH;
          const int x0 = std::clamp(static_cast<int>(std::floor(r.x0 * sx)), 0, pageBgr.cols - 1);
          const int y0 = std::clamp(static_cast<int>(std::floor(r.y0 * sy)), 0, pageBgr.rows - 1);
          const int x1 = std::clamp(static_cast<int>(std::ceil(r.x1 * sx)), x0 + 1, pageBgr.cols);
          const int y1 = std::clamp(static_cast<int>(std::ceil(r.y1 * sy)), y0 + 1, pageBgr.rows);
          return pageBgr(cv::Rect(x0, y0, x1 - x0, y1 - y0));
        };

        // Emit pure embedded images with exact bounds (no padding, no chart misdetection)
        for (const auto& ir : pureImageRects) {
          cv::Mat cropBgr = cropPageRegion(ir);
          if (cropBgr.empty()) continue;
          const double widthIn = std::clamp((ir.w() / pageW) * 6.2, 1.5, 6.1);
          const double heightIn =
              std::clamp(widthIn * (ir.h() / std::max(1.0, ir.w())), 0.8, 5.5);
          DocBlock blk;
          blk.kind = DocBlock::Kind::Image;
          encodeMatToPng(cropBgr, blk.image.pngBytes);
          blk.image.pixelW = cropBgr.cols;
          blk.image.pixelH = cropBgr.rows;
          blk.image.widthIn = widthIn;
          blk.image.heightIn = heightIn;
          pageItems.push_back({ir.y0, ir.x0, ir, std::move(blk)});
        }

        std::vector<RectD> consumedChartRects;
        for (size_t gi = 0; gi < expandedCharts.size(); ++gi) {
          const RectD& gr = expandedCharts[gi];
          cv::Mat cropBgr = cropPageRegion(gr);

          const double widthIn = std::clamp((gr.w() / pageW) * 6.2, 2.0, 6.1);
          const double heightIn =
              std::clamp(widthIn * (gr.h() / std::max(1.0, gr.w())), 1.2, 5.2);

          std::vector<TextLine> regionLabels;
          for (const auto& tl : pdfLines) {
            bool inTbl = false;
            for (const auto& trc : tableRects) {
              if (rectOverlapRatio(tl.box, trc) > 0.45) {
                inTbl = true;
                break;
              }
            }
            if (!inTbl && rectOverlapRatio(tl.box, gr) > 0.45) regionLabels.push_back(tl);
          }
          std::vector<VectorBar> regionBars;
          for (const auto& vb : vectorBars) {
            if (rectOverlapRatio(vb.box, gr) > 0.45) regionBars.push_back(vb);
          }
          bool hasHorizAxis = false, hasVertAxis = false;
          for (const auto& al : nonTableAxes) {
            if (al.horiz) {
              if (al.box.cy() >= gr.y0 - 2.0 && al.box.cy() <= gr.y1 + 2.0) {
                const double ovX = std::min(al.box.x1, gr.x1) - std::max(al.box.x0, gr.x0);
                if (ovX >= gr.w() * 0.32) hasHorizAxis = true;
              }
            } else {
              if (al.box.cx() >= gr.x0 - 2.0 && al.box.cx() <= gr.x1 + 2.0) {
                const double ovY = std::min(al.box.y1, gr.y1) - std::max(al.box.y0, gr.y0);
                if (ovY >= gr.h() * 0.28) hasVertAxis = true;
              }
            }
          }

          if (effOpt.tryEditableCharts) {
            DocChart ch = tryExtractEditableChart(gr, regionLabels, regionBars, cropBgr, widthIn,
                                                  heightIn, hasHorizAxis && hasVertAxis);
            if (ch.confidence >= 0.55) {
              DocBlock blk;
              blk.kind = DocBlock::Kind::Chart;
              blk.chart = std::move(ch);
              pageItems.push_back({gr.y0, gr.x0, gr, std::move(blk)});
              consumedChartRects.push_back(gr);
              continue;
            }
          }

          // Guard against turning decorative page banners, info cards, or table-overlapping
          // vector backgrounds into static PNG screenshots that swallow editable PDF text.
          if (!chartHasEmbeddedImage[gi]) {
            bool overlapsTbl = false;
            for (const auto& trc : tableRects) {
              if (rectOverlapRatio(trc, gr) > 0.15 || rectOverlapRatio(gr, trc) > 0.25) {
                overlapsTbl = true;
                break;
              }
            }
            size_t totalCp = 0;
            for (const auto& tl : regionLabels) totalCp += countCodepoints(tl.text);
            const bool hugePageWrap = (gr.w() > pageW * 0.85 && gr.h() > pageH * 0.50);
            const bool textBannerOrCard =
                (regionLabels.size() >= 2 && totalCp >= 12 &&
                 !(hasHorizAxis && hasVertAxis) && regionBars.size() <= 4);
            if (overlapsTbl || hugePageWrap || textBannerOrCard) {
              continue;
            }
          }

          if (!cropBgr.empty()) {
            DocBlock blk;
            blk.kind = DocBlock::Kind::Image;
            encodeMatToPng(cropBgr, blk.image.pngBytes);
            blk.image.pixelW = cropBgr.cols;
            blk.image.pixelH = cropBgr.rows;
            blk.image.widthIn = widthIn;
            blk.image.heightIn = heightIn;
            pageItems.push_back({gr.y0, gr.x0, gr, std::move(blk)});
            consumedChartRects.push_back(gr);
          }
        }

        // 3) Remaining text lines outside exact table boxes, pure images & consumed chart boxes => headings & paragraphs
        std::vector<TextLine> bodyLines;
        for (const auto& tl : pdfLines) {
          bool covered = false;
          for (const auto& trc : tableRects) {
            if (rectOverlapRatio(tl.box, trc) > 0.45) {
              covered = true;
              break;
            }
          }
          if (!covered) {
            for (const auto& ir : pureImageRects) {
              if (rectOverlapRatio(tl.box, ir) > 0.55) {
                covered = true;
                break;
              }
            }
          }
          if (!covered) {
            for (const auto& gr : consumedChartRects) {
              if (rectOverlapRatio(tl.box, gr) > 0.45) {
                covered = true;
                break;
              }
            }
          }
          if (!covered) {
            if (isStandalonePageNumberLine(tl, pageW, pageH)) {
              covered = true;
            } else if ((!repeatingHeaders.empty() || !repeatingFooters.empty()) &&
                       tl.box.h() <= pageH * 0.05) {
              const double cy = tl.box.cy();
              const bool isTop = cy < pageH * 0.11;
              const bool isBot = cy > pageH * 0.89;
              if (isTop || isBot) {
                const std::string key = normalizeRunningMarginText(tl.text);
                if (!key.empty() &&
                    ((isTop && repeatingHeaders.count(key) > 0) ||
                     (isBot && repeatingFooters.count(key) > 0))) {
                  covered = true;
                }
              }
            }
          }
          if (!covered) bodyLines.push_back(tl);
        }
        buildParagraphBlocks(bodyLines, pageW, pageItems);
      } else {
        // Scanned / forced-OCR / interactive-cleaned PDF page: render and run raster pipeline
        cv::Mat pageBgr;
        std::wstring rwhy;
        if (pdfDoc.renderPageBgr(page0, effRenderDpi, 3200, &pageBgr, &rwhy, cancel) &&
            !pageBgr.empty()) {
          if (cleanupThisPage) {
            pageBgr = applyImageCleanup(pageBgr, dirs.cleanup, /*applyCrop=*/true);
          }
          ensureRasterModels();
          processRasterPage(pageBgr, effOpt, detModel.get(), recModel.get(), docOriModel.get(),
                            layoutModel.get(), textlineOriModel.get(), formulaModel.get(),
                            vlmChartEngine.get(), tableRec.get(), dirs.preferDeepLearning,
                            cancel, pageItems);
          pageW = static_cast<double>(pageBgr.cols);
          pageH = static_cast<double>(pageBgr.rows);
          pageWPt = (pageW * 72.0) / static_cast<double>(effRenderDpi);
          pageHPt = (pageH * 72.0) / static_cast<double>(effRenderDpi);
        }
      }

      if (pi == 0) {
        doc.pageWidthPt = pageWPt;
        doc.pageHeightPt = pageHPt;
      } else {
        DocBlock pb;
        pb.kind = DocBlock::Kind::PageBreak;
        pb.nextPageWidthPt = pageWPt;
        pb.nextPageHeightPt = pageHPt;
        doc.blocks.push_back(std::move(pb));
      }

      sortPageItemsReadingOrder(pageItems, pageW);
      for (auto& item : pageItems) doc.blocks.push_back(std::move(item.block));
    }
  } else {
    // Standalone complex image (screenshot / scanned document with text + tables + charts)
    report(10, L"正在读取图片...");
    std::wstring why;
    cv::Mat bgr = decodeImageFile(inputPath, &why);
    if (bgr.empty()) {
      throw std::runtime_error("无法读取图片：" + narrowUtf8(why));
    }
    if (dirs.cleanup.isActive()) {
      bgr = applyImageCleanup(bgr, dirs.cleanup, /*applyCrop=*/true);
    }
    if (bgr.cols > bgr.rows * 1.15) {
      doc.pageWidthPt = 841.89;
      doc.pageHeightPt = 595.28;
    }
    report(30, L"正在分析版面（文字、表格与图表）...");
    ensureRasterModels();
    std::vector<PageBlockItem> pageItems;
    processRasterPage(bgr, effOpt, detModel.get(), recModel.get(), docOriModel.get(),
                      layoutModel.get(), textlineOriModel.get(), formulaModel.get(),
                      vlmChartEngine.get(), tableRec.get(), dirs.preferDeepLearning,
                      cancel, pageItems);
    sortPageItemsReadingOrder(pageItems, static_cast<double>(bgr.cols));
    for (auto& item : pageItems) doc.blocks.push_back(std::move(item.block));
  }

  checkCancel();
  report(92, L"正在生成 Word (.docx) 文档与可编辑图表...");
  DocWriteStats stats = writeRichDocx(outDocxPath, doc);
  report(100, L"Word 文档导出完成。");
  return stats;
}

}  // namespace tr
