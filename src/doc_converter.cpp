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
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#pragma warning(push, 0)
#include <fpdf_edit.h>
#include <fpdf_text.h>
#include <fpdfview.h>
#pragma warning(pop)

#include "image_decode.h"
#include "models.h"
#include "pdf_merge.h"
#include "pdf_render.h"
#include "pdf_text.h"
#include "win_path.h"
#include "wired_grid.h"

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

bool rectsOverlap(const RectD& a, const RectD& b, double pad = 0.0) {
  return !(a.x1 + pad < b.x0 || b.x1 + pad < a.x0 || a.y1 + pad < b.y0 || b.y1 + pad < a.y0);
}

double rectOverlapRatio(const RectD& inner, const RectD& outer) {
  double ix0 = std::max(inner.x0, outer.x0);
  double iy0 = std::max(inner.y0, outer.y0);
  double ix1 = std::min(inner.x1, outer.x1);
  double iy1 = std::min(inner.y1, outer.y1);
  if (ix1 <= ix0 || iy1 <= iy0) return 0.0;
  double ia = (ix1 - ix0) * (iy1 - iy0);
  double a = inner.area();
  return a > 1e-6 ? (ia / a) : 0.0;
}

RectD rectUnion(const RectD& a, const RectD& b) {
  return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)};
}

std::string trimUtf8(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && (unsigned char)s[b] <= ' ') ++b;
  while (e > b && (unsigned char)s[e - 1] <= ' ') --e;
  return s.substr(b, e - b);
}

std::string cpToUtf8Doc(unsigned int cp) {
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
  // Strip common currency prefixes
  if (s.size() >= 3 && (unsigned char)s[0] == 0xC2 && (unsigned char)s[1] == 0xA5) {
    s = s.substr(2);
  } else if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBF &&
             (unsigned char)s[2] == 0xA5) {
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
  double v = std::strtod(clean.c_str(), &endPtr);
  if (!endPtr || *endPtr != '\0' || !std::isfinite(v)) return false;
  outVal = v;
  if (isPercent) *isPercent = pct;
  return true;
}

bool extractPercentFromText(const std::string& raw, double& outPct, std::string& outLabel) {
  size_t p = raw.find('%');
  if (p == std::string::npos || p == 0) return false;
  size_t start = p;
  while (start > 0 && ((raw[start - 1] >= '0' && raw[start - 1] <= '9') || raw[start - 1] == '.')) {
    --start;
  }
  if (start == p) return false;
  std::string numStr = raw.substr(start, p - start);
  char* endPtr = nullptr;
  double v = std::strtod(numStr.c_str(), &endPtr);
  if (!endPtr || *endPtr != '\0' || !std::isfinite(v) || v <= 0.0 || v > 100.0) return false;
  outPct = v;
  std::string left = trimUtf8(raw.substr(0, start));
  std::string right = trimUtf8(raw.substr(p + 1));
  // Strip trailing/leading punctuation like (), :, -
  auto stripPunct = [](std::string t) {
    while (!t.empty() && (t.back() == '(' || t.back() == ':' || t.back() == '-' || t.back() == ' '))
      t.pop_back();
    while (!t.empty() && (t.front() == ')' || t.front() == ':' || t.front() == '-' || t.front() == ' '))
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
  DocBlock block;
};

bool encodeMatToPng(const cv::Mat& bgr, std::vector<uint8_t>& out) {
  if (bgr.empty()) return false;
  return cv::imencode(".png", bgr, out);
}

// ---------------------------------------------------------------------------
// Chart Data Extraction (Vector + CV + Text Labels -> Editable Word Chart)
// ---------------------------------------------------------------------------

// Attempts to extract a Bar, Horizontal Bar, Pie, or Line chart from a region's
// text labels, optional PDF vector bars, and cropped BGR image.
// Coordinates of `region`, `labels`, and `vecBars` are in the same coordinate space
// (PDF points for electronic PDFs, or pixels for scanned/image pages).
DocChart tryExtractEditableChart(const RectD& region, const std::vector<TextLine>& labels,
                                 const std::vector<VectorBar>& vecBars, const cv::Mat& cropBgr,
                                 double widthIn, double heightIn) {
  DocChart chart;
  chart.widthIn = widthIn;
  chart.heightIn = heightIn;
  encodeMatToPng(cropBgr, chart.fallbackPng);

  if (region.w() < 40.0 || region.h() < 40.0) return chart;

  // 1) Collect candidate bars: prefer exact PDF vector bars; otherwise detect colored bars via CV
  std::vector<VectorBar> bars = vecBars;
  if (bars.size() < 2 && !cropBgr.empty() && cropBgr.cols >= 80 && cropBgr.rows >= 60) {
    cv::Mat hsv;
    cv::cvtColor(cropBgr, hsv, cv::COLOR_BGR2HSV);
    // Mask moderately saturated pixels (typical chart series colors)
    cv::Mat satMask;
    cv::inRange(hsv, cv::Scalar(0, 55, 45), cv::Scalar(180, 255, 245), satMask);
    cv::Mat kOpen = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(satMask, satMask, cv::MORPH_OPEN, kOpen);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(satMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double sx = region.w() / (double)cropBgr.cols;
    const double sy = region.h() / (double)cropBgr.rows;
    for (const auto& cnt : contours) {
      cv::Rect rc = cv::boundingRect(cnt);
      if (rc.width < 6 || rc.height < 6) continue;
      if (rc.width > cropBgr.cols * 0.65 && rc.height > cropBgr.rows * 0.65) continue;
      double area = cv::contourArea(cnt);
      double fillRatio = area / std::max(1.0, (double)rc.width * (double)rc.height);
      if (fillRatio < 0.72) continue;  // must be rectangular bar
      cv::Scalar meanBgr = cv::mean(cropBgr(rc), satMask(rc));
      VectorBar vb;
      vb.box = {region.x0 + rc.x * sx, region.y0 + rc.y * sy,
                region.x0 + (rc.x + rc.width) * sx, region.y0 + (rc.y + rc.height) * sy};
      vb.b = (unsigned int)std::clamp(std::round(meanBgr[0]), 0.0, 255.0);
      vb.g = (unsigned int)std::clamp(std::round(meanBgr[1]), 0.0, 255.0);
      vb.r = (unsigned int)std::clamp(std::round(meanBgr[2]), 0.0, 255.0);
      bars.push_back(vb);
    }
  }

  // Find chart title: wide/centered non-numeric text near the top of the region
  std::string detectedTitle;
  double titleBottomY = region.y0;
  for (const auto& tl : labels) {
    if (tl.box.y0 > region.y0 + region.h() * 0.22) continue;
    double dummy = 0.0;
    if (parseNumericLabel(tl.text, dummy)) continue;
    if (std::fabs(tl.box.cx() - region.cx()) < region.w() * 0.28 && tl.text.size() >= 2) {
      if (detectedTitle.empty() || tl.fontSize > 11.0) {
        detectedTitle = tl.text;
        titleBottomY = std::max(titleBottomY, tl.box.y1);
      }
    }
  }

  // 2) Try PIE CHART first if we find >= 2 percentage labels summing close to 100%
  {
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
        // If label wasn't inside the same string, look for closest non-numeric label nearby
        if (lbl.empty()) {
          double bestDist = 1e9;
          for (const auto& other : labels) {
            if (&other == &tl) continue;
            double dval = 0.0;
            if (parseNumericLabel(other.text, dval)) continue;
            if (other.text == detectedTitle) continue;
            double dx = other.box.cx() - tl.box.cx();
            double dy = other.box.cy() - tl.box.cy();
            double dist = std::hypot(dx, dy);
            if (dist < bestDist && dist < std::max(region.w(), region.h()) * 0.25) {
              bestDist = dist;
              lbl = other.text;
            }
          }
        }
        slices.push_back({lbl.empty() ? ("类别" + std::to_string(slices.size() + 1)) : lbl, pct, tl.box});
      }
    }
    if (slices.size() >= 2 && slices.size() <= 16) {
      double pctSum = 0.0;
      for (const auto& s : slices) pctSum += s.pct;
      if (pctSum >= 75.0 && pctSum <= 125.0 && bars.size() < slices.size()) {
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

  // 3) Try VERTICAL COLUMN CHART (bars sharing a common bottom baseline y1)
  if (bars.size() >= 2) {
    // Cluster bars by bottom edge y1
    double bestBaseY = 0.0;
    std::vector<VectorBar> bestBars;
    const double baseTol = std::max(3.0, region.h() * 0.035);
    for (const auto& ref : bars) {
      if (ref.box.w() > region.w() * 0.45) continue;  // skip wide background banners
      if (ref.box.h() < region.h() * 0.03) continue;
      std::vector<VectorBar> group;
      for (const auto& b : bars) {
        if (b.box.w() > region.w() * 0.45) continue;
        if (std::fabs(b.box.y1 - ref.box.y1) <= baseTol && b.box.h() >= region.h() * 0.02) {
          group.push_back(b);
        }
      }
      if (group.size() > bestBars.size()) {
        bestBars = std::move(group);
        bestBaseY = ref.box.y1;
      }
    }

    if (bestBars.size() >= 2) {
      std::sort(bestBars.begin(), bestBars.end(),
                [](const VectorBar& a, const VectorBar& b) { return a.box.cx() < b.box.cx(); });

      // Determine plot X bounds from bars
      double plotX0 = bestBars.front().box.x0;
      double plotX1 = bestBars.back().box.x1;
      double plotTopY = bestBaseY;
      for (const auto& b : bestBars) plotTopY = std::min(plotTopY, b.box.y0);

      // Collect Y-axis numeric ticks to the left of plotX0
      struct AxisTick {
        double pos = 0.0;  // y center
        double val = 0.0;
      };
      std::vector<AxisTick> yTicks;
      for (const auto& tl : labels) {
        if (tl.box.x1 <= plotX0 + region.w() * 0.04 && tl.box.cy() >= titleBottomY - 2.0 &&
            tl.box.cy() <= bestBaseY + region.h() * 0.06) {
          double v = 0.0;
          if (parseNumericLabel(tl.text, v)) {
            yTicks.push_back({tl.box.cy(), v});
          }
        }
      }
      std::sort(yTicks.begin(), yTicks.end(),
                [](const AxisTick& a, const AxisTick& b) { return a.pos < b.pos; });

      // Fit linear scale y -> value from top & bottom Y ticks (if available)
      bool hasYScale = false;
      double scaleSlope = 0.0;
      double scaleBaseVal = 0.0;
      if (yTicks.size() >= 2 && std::fabs(yTicks.back().pos - yTicks.front().pos) > 10.0) {
        const double dy = yTicks.back().pos - yTicks.front().pos;
        const double dv = yTicks.front().val - yTicks.back().val;  // top has larger value
        if (dv > 0.0) {
          scaleSlope = dv / dy;
          scaleBaseVal = yTicks.back().val + (yTicks.back().pos - bestBaseY) * scaleSlope;
          hasYScale = true;
        }
      }

      // Group bars by color into series
      struct ColorCluster {
        unsigned int r = 0, g = 0, b = 0;
        std::vector<VectorBar> items;
      };
      std::vector<ColorCluster> colorClusters;
      for (const auto& vb : bestBars) {
        bool matched = false;
        for (auto& cc : colorClusters) {
          int dr = (int)vb.r - (int)cc.r;
          int dg = (int)vb.g - (int)cc.g;
          int db = (int)vb.b - (int)cc.b;
          if (dr * dr + dg * dg + db * db < 42 * 42) {
            cc.items.push_back(vb);
            matched = true;
            break;
          }
        }
        if (!matched && colorClusters.size() < 6) {
          colorClusters.push_back({vb.r, vb.g, vb.b, {vb}});
        }
      }

      // Collect X-axis category labels below bestBaseY
      std::vector<TextLine> xLabels;
      for (const auto& tl : labels) {
        if (tl.box.y0 >= bestBaseY - 2.0 && tl.box.y0 <= bestBaseY + region.h() * 0.22 &&
            tl.box.cx() >= plotX0 - region.w() * 0.12 && tl.box.cx() <= plotX1 + region.w() * 0.12) {
          xLabels.push_back(tl);
        }
      }
      std::sort(xLabels.begin(), xLabels.end(),
                [](const TextLine& a, const TextLine& b) { return a.box.cx() < b.box.cx(); });

      // Helper: find direct numeric data label printed right above a bar
      auto findDirectBarValue = [&](const VectorBar& vb, double& outVal) -> bool {
        double bestD = 1e9;
        bool found = false;
        for (const auto& tl : labels) {
          if (tl.box.cy() > vb.box.y0 + vb.box.h() * 0.35) continue;
          if (tl.box.y1 < vb.box.y0 - region.h() * 0.12) continue;
          if (std::fabs(tl.box.cx() - vb.box.cx()) > std::max(vb.box.w() * 1.1, 14.0)) continue;
          double v = 0.0;
          if (parseNumericLabel(tl.text, v)) {
            double d = std::fabs(tl.box.cx() - vb.box.cx()) + std::fabs(vb.box.y0 - tl.box.y1);
            if (d < bestD) {
              bestD = d;
              outVal = v;
              found = true;
            }
          }
        }
        return found;
      };

      // Build categories from the largest color cluster (or xLabels)
      size_t nCats = 0;
      for (const auto& cc : colorClusters) nCats = std::max(nCats, cc.items.size());
      if (nCats >= 2 && (hasYScale || !labels.empty())) {
        // Check if every bar in primary cluster can resolve a value
        int resolvedCount = 0;
        int totalBars = 0;
        chart.type = ChartType::Bar;
        chart.title = detectedTitle;
        chart.categories.clear();
        chart.series.clear();

        // Determine category X centers
        std::vector<double> catX;
        if (xLabels.size() == nCats) {
          for (const auto& xl : xLabels) {
            chart.categories.push_back(xl.text);
            catX.push_back(xl.box.cx());
          }
        } else {
          // Use primary cluster's bar centers and match nearest xLabel
          const auto& primary = *std::max_element(
              colorClusters.begin(), colorClusters.end(),
              [](const ColorCluster& a, const ColorCluster& b) { return a.items.size() < b.items.size(); });
          for (size_t i = 0; i < primary.items.size(); ++i) {
            double cx = primary.items[i].box.cx();
            catX.push_back(cx);
            std::string lbl;
            double bestD = 1e9;
            for (const auto& xl : xLabels) {
              double d = std::fabs(xl.box.cx() - cx);
              if (d < bestD && d < (plotX1 - plotX0) / std::max(1.0, (double)nCats) * 0.75) {
                bestD = d;
                lbl = xl.text;
              }
            }
            chart.categories.push_back(lbl.empty() ? ("项目" + std::to_string(i + 1)) : lbl);
          }
        }

        // Populate series values
        for (size_t s = 0; s < colorClusters.size(); ++s) {
          const auto& cc = colorClusters[s];
          if (cc.items.empty()) continue;
          ChartSeries ser;
          ser.name = "系列" + std::to_string(s + 1);
          ser.hexColor = rgbToHex(cc.r, cc.g, cc.b);
          ser.values.assign(catX.size(), 0.0);

          for (const auto& vb : cc.items) {
            // Find nearest category slot
            size_t bestIdx = 0;
            double bestD = 1e9;
            for (size_t i = 0; i < catX.size(); ++i) {
              double d = std::fabs(vb.box.cx() - catX[i]);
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
          chart.confidence = hasYScale ? 0.85 : 0.75;
          return chart;
        } else {
          chart.categories.clear();
          chart.series.clear();
        }
      }
    }
  }

  // 4) Try LINE CHART (if Y-axis numeric ticks >= 2, X-axis labels >= 3, and colored strokes exist)
  if (!cropBgr.empty() && cropBgr.cols >= 100 && cropBgr.rows >= 80 && labels.size() >= 5) {
    struct Tick {
      double pos = 0.0;
      double val = 0.0;
    };
    std::vector<Tick> yTicks;
    for (const auto& tl : labels) {
      if (tl.box.x1 <= region.x0 + region.w() * 0.22 && tl.box.cy() > titleBottomY) {
        double v = 0.0;
        if (parseNumericLabel(tl.text, v)) yTicks.push_back({tl.box.cy(), v});
      }
    }
    std::sort(yTicks.begin(), yTicks.end(),
              [](const Tick& a, const Tick& b) { return a.pos < b.pos; });

    if (yTicks.size() >= 2 && (yTicks.back().pos - yTicks.front().pos) > region.h() * 0.25 &&
        yTicks.front().val > yTicks.back().val) {
      const double yTop = yTicks.front().pos;
      const double yBot = yTicks.back().pos;
      const double vTop = yTicks.front().val;
      const double vBot = yTicks.back().val;

      std::vector<TextLine> xLabels;
      for (const auto& tl : labels) {
        if (tl.box.y0 >= yBot - 4.0 && tl.box.x0 >= region.x0 + region.w() * 0.14) {
          xLabels.push_back(tl);
        }
      }
      std::sort(xLabels.begin(), xLabels.end(),
                [](const TextLine& a, const TextLine& b) { return a.box.cx() < b.box.cx(); });

      if (xLabels.size() >= 3 && xLabels.size() <= 24) {
        cv::Mat hsv;
        cv::cvtColor(cropBgr, hsv, cv::COLOR_BGR2HSV);
        cv::Mat mask;
        cv::inRange(hsv, cv::Scalar(0, 70, 40), cv::Scalar(180, 255, 240), mask);

        const double pxPerUnitX = (double)cropBgr.cols / region.w();
        const double pxPerUnitY = (double)cropBgr.rows / region.h();
        const int pyTop = std::clamp((int)std::round((yTop - region.y0) * pxPerUnitY), 0, cropBgr.rows - 1);
        const int pyBot = std::clamp((int)std::round((yBot - region.y0) * pxPerUnitY), pyTop + 1, cropBgr.rows - 1);

        ChartSeries ser;
        ser.name = "趋势";
        int hits = 0;
        double sumR = 0, sumG = 0, sumB = 0;
        for (const auto& xl : xLabels) {
          int px = std::clamp((int)std::round((xl.box.cx() - region.x0) * pxPerUnitX), 2, cropBgr.cols - 3);
          std::vector<int> ys;
          for (int y = pyTop; y <= pyBot; ++y) {
            for (int dx = -2; dx <= 2; ++dx) {
              if (mask.at<uint8_t>(y, px + dx) > 0) {
                ys.push_back(y);
                cv::Vec3b bgr = cropBgr.at<cv::Vec3b>(y, px + dx);
                sumB += bgr[0];
                sumG += bgr[1];
                sumR += bgr[2];
                break;
              }
            }
          }
          if (!ys.empty()) {
            int medY = ys[ys.size() / 2];
            double docY = region.y0 + medY / pxPerUnitY;
            double ratio = (yBot - docY) / std::max(1.0, yBot - yTop);
            double val = vBot + ratio * (vTop - vBot);
            ser.values.push_back(std::round(val * 100.0) / 100.0);
            ++hits;
          } else {
            ser.values.push_back(0.0);
          }
        }
        if (hits >= (int)xLabels.size() - 1 && hits >= 3) {
          chart.type = ChartType::Line;
          chart.title = detectedTitle;
          for (const auto& xl : xLabels) chart.categories.push_back(xl.text);
          if (hits > 0) {
            double denom = std::max(1.0, (double)hits);
            ser.hexColor = rgbToHex((unsigned int)(sumR / denom), (unsigned int)(sumG / denom),
                                    (unsigned int)(sumB / denom));
          }
          chart.series.push_back(std::move(ser));
          chart.confidence = 0.68;
          return chart;
        }
      }
    }
  }

  return chart;
}

// ---------------------------------------------------------------------------
// Electronic PDF Page Analyzer (PDFium text + vector objects + images)
// ---------------------------------------------------------------------------

void extractPdfPageTextLines(FPDF_PAGE page, double pageH, std::vector<TextLine>& outLines) {
  outLines.clear();
  FPDF_TEXTPAGE tp = FPDFText_LoadPage(page);
  if (!tp) return;

  struct RawGlyph {
    double x0, y0, x1, y1, fs;
    bool bold;
    std::string s;
  };
  std::vector<RawGlyph> glyphs;
  const int nChars = FPDFText_CountChars(tp);
  glyphs.reserve((size_t)std::max(0, nChars));

  for (int i = 0; i < nChars; ++i) {
    unsigned int cp = FPDFText_GetUnicode(tp, i);
    if (cp == 0 || cp == '\r' || cp == '\n') continue;
    double l = 0, r = 0, b = 0, t = 0;
    if (!FPDFText_GetCharBox(tp, i, &l, &r, &b, &t)) continue;
    if (r <= l && cp != ' ') continue;
    double fs = FPDFText_GetFontSize(tp, i);
    if (fs <= 0.0) fs = std::max(6.0, t - b);
    char fontName[128] = {};
    int fontFlags = 0;
    FPDFText_GetFontInfo(tp, i, fontName, sizeof(fontName), &fontFlags);
    std::string fn(fontName);
    for (char& c : fn) c = (char)std::tolower((unsigned char)c);
    bool isBold = (fn.find("bold") != std::string::npos) ||
                  (fn.find("black") != std::string::npos) ||
                  (fn.find("heavy") != std::string::npos) ||
                  (fn.find("demi") != std::string::npos) ||
                  (fn.find("hei") != std::string::npos);
    glyphs.push_back({l, pageH - t, r, pageH - b, fs, isBold, cpToUtf8Doc(cp)});
  }
  FPDFText_ClosePage(tp);

  if (glyphs.empty()) return;

  // Group glyphs into horizontal lines by Y-center overlap
  std::vector<std::vector<RawGlyph>> rawLines;
  for (const auto& g : glyphs) {
    const double gyc = 0.5 * (g.y0 + g.y1);
    bool placed = false;
    for (int idx = (int)rawLines.size() - 1; idx >= std::max(0, (int)rawLines.size() - 8); --idx) {
      const auto& last = rawLines[(size_t)idx].back();
      double lyc = 0.5 * (last.y0 + last.y1);
      double tol = std::max(3.0, 0.52 * std::min(g.fs, last.fs));
      if (std::fabs(gyc - lyc) <= tol) {
        rawLines[(size_t)idx].push_back(g);
        placed = true;
        break;
      }
    }
    if (!placed) rawLines.push_back({g});
  }

  // Split lines that have wide horizontal gaps (e.g. multi-column or chart axis labels)
  for (auto& rl : rawLines) {
    std::sort(rl.begin(), rl.end(),
              [](const RawGlyph& a, const RawGlyph& b) { return a.x0 < b.x0; });
    size_t segStart = 0;
    while (segStart < rl.size()) {
      size_t segEnd = segStart + 1;
      while (segEnd < rl.size()) {
        double gap = rl[segEnd].x0 - rl[segEnd - 1].x1;
        double fs = std::max(6.0, rl[segEnd - 1].fs);
        if (gap > fs * 1.8) break;
        ++segEnd;
      }
      TextLine tl;
      tl.box = {rl[segStart].x0, rl[segStart].y0, rl[segStart].x1, rl[segStart].y1};
      double fsSum = 0.0;
      int boldCnt = 0;
      int nonSpace = 0;
      for (size_t k = segStart; k < segEnd; ++k) {
        const auto& g = rl[k];
        if (k > segStart && g.x0 - rl[k - 1].x1 > g.fs * 0.28 &&
            !tl.text.empty() && tl.text.back() != ' ' && g.s != " ") {
          tl.text.push_back(' ');
        }
        tl.text += g.s;
        tl.box = rectUnion(tl.box, {g.x0, g.y0, g.x1, g.y1});
        if (g.s != " ") {
          fsSum += g.fs;
          if (g.bold) ++boldCnt;
          ++nonSpace;
        }
      }
      tl.text = trimUtf8(tl.text);
      if (!tl.text.empty() && nonSpace > 0) {
        tl.fontSize = fsSum / (double)nonSpace;
        tl.bold = (boldCnt * 2 >= nonSpace);
        outLines.push_back(std::move(tl));
      }
      segStart = segEnd;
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
          rects.erase(rects.begin() + (ptrdiff_t)j);
          merged = true;
          break;
        }
      }
    }
  }
}

// Emits clustered headings & body paragraphs from non-table, non-graphic text lines.
void buildParagraphBlocks(const std::vector<TextLine>& lines, double pageW,
                          std::vector<PageBlockItem>& outItems) {
  if (lines.empty()) return;

  // Compute median font size for body text
  std::vector<double> sizes;
  sizes.reserve(lines.size());
  for (const auto& l : lines) sizes.push_back(l.fontSize);
  std::sort(sizes.begin(), sizes.end());
  const double bodyFs = sizes[sizes.size() / 2];

  std::vector<TextLine> sorted = lines;
  std::sort(sorted.begin(), sorted.end(), [](const TextLine& a, const TextLine& b) {
    if (std::fabs(a.box.y0 - b.box.y0) > 3.0) return a.box.y0 < b.box.y0;
    return a.box.x0 < b.box.x0;
  });

  size_t i = 0;
  while (i < sorted.size()) {
    const TextLine& first = sorted[i];
    int heading = 0;
    if (first.fontSize >= bodyFs * 1.38) {
      heading = 1;
    } else if (first.fontSize >= bodyFs * 1.16) {
      heading = 2;
    } else if (first.bold && first.text.size() <= 90 && first.box.w() < pageW * 0.72) {
      heading = 3;
    }

    const bool isCentered =
        std::fabs(first.box.cx() - pageW * 0.5) < pageW * 0.08 && first.box.w() < pageW * 0.78;

    DocBlock blk;
    blk.kind = DocBlock::Kind::Paragraph;
    blk.para.headingLevel = heading;
    blk.para.fontSizePt = std::clamp(first.fontSize, 8.0, 26.0);
    blk.para.bold = first.bold || (heading > 0);
    blk.para.align = isCentered ? CellAlign::Center : CellAlign::Left;
    blk.para.text = first.text;

    double curBottom = first.box.y1;
    size_t j = i + 1;
    // Merge consecutive body lines belonging to the same paragraph
    if (heading == 0 && !isCentered) {
      while (j < sorted.size()) {
        const TextLine& nxt = sorted[j];
        double gapY = nxt.box.y0 - curBottom;
        if (gapY > first.fontSize * 0.95 || gapY < -first.fontSize * 0.5) break;
        if (std::fabs(nxt.fontSize - first.fontSize) > 1.5) break;
        if (nxt.bold != first.bold) break;
        if (std::fabs(nxt.box.x0 - first.box.x0) > first.fontSize * 3.5) break;
        // Join line cleanly (no extra space between CJK chars)
        if (!blk.para.text.empty() && !nxt.text.empty()) {
          unsigned char lastCh = (unsigned char)blk.para.text.back();
          unsigned char firstCh = (unsigned char)nxt.text.front();
          if (lastCh < 0x80 && firstCh < 0x80 && lastCh != '-') blk.para.text.push_back(' ');
        }
        blk.para.text += nxt.text;
        curBottom = std::max(curBottom, nxt.box.y1);
        ++j;
      }
    }

    outItems.push_back({first.box.y0, first.box.x0, std::move(blk)});
    i = j;
  }
}

// ---------------------------------------------------------------------------
// Scanned PDF / Standalone Image Page Analyzer (CV + PP-OCR + Table Rec)
// ---------------------------------------------------------------------------

void processRasterPage(const cv::Mat& pageBgr, const ModelDirs& dirs, const DocConvertOptions& opt,
                       DetModel* detModel, RecModel* recModel,
                       std::vector<PageBlockItem>& outItems) {
  if (pageBgr.empty()) return;
  const int W = pageBgr.cols;
  const int H = pageBgr.rows;

  // 1) Detect wired table regions using OpenCV morphology (horizontal + vertical rulings)
  std::vector<RectD> tableRects;
  {
    cv::Mat gray, bin;
    cv::cvtColor(pageBgr, gray, cv::COLOR_BGR2GRAY);
    cv::adaptiveThreshold(~gray, bin, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, 15, -6);
    cv::Mat hLines = bin.clone();
    cv::Mat vLines = bin.clone();
    int hSize = std::max(25, W / 22);
    int vSize = std::max(25, H / 28);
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
      cv::Rect rc = cv::boundingRect(cnt);
      if (rc.width < W * 0.25 || rc.height < 60) continue;
      int jointCount = cv::countNonZero(joints(rc));
      if (jointCount < 6) continue;
      tableRects.push_back({(double)rc.x, (double)rc.y, (double)(rc.x + rc.width),
                            (double)(rc.y + rc.height)});
    }
  }

  // Run existing Recognizer on each detected table crop (if models are available)
  if (!tableRects.empty() && !dirs.det.empty() && !dirs.rec.empty()) {
    ModelDirs tableDirs = dirs;
    tableDirs.tableAlgorithm = TableAlgorithm::SelfDeveloped;
    Recognizer rec(tableDirs, nullptr, false);
    for (size_t ti = 0; ti < tableRects.size(); ++ti) {
      const RectD& trc = tableRects[ti];
      int x0 = std::max(0, (int)std::floor(trc.x0) - 8);
      int y0 = std::max(0, (int)std::floor(trc.y0) - 8);
      int x1 = std::min(W, (int)std::ceil(trc.x1) + 8);
      int y1 = std::min(H, (int)std::ceil(trc.y1) + 8);
      cv::Mat crop = pageBgr(cv::Rect(x0, y0, x1 - x0, y1 - y0));
      std::string tmpPng = narrowUtf8(widenUtf8(dirs.modelsRoot.empty() ? "." : dirs.modelsRoot)) +
                           "/_snap2doc_tbl_" + std::to_string(ti) + ".png";
      // Write to Windows TEMP directory to avoid polluting models folder
      wchar_t tmpDir[MAX_PATH] = {};
      if (GetTempPathW(MAX_PATH, tmpDir) > 0) {
        tmpPng = narrowUtf8(std::wstring(tmpDir) + L"snap2doc_tbl_" + std::to_wstring(ti) + L".png");
      }
      std::vector<uint8_t> pngBuf;
      if (cv::imencode(".png", crop, pngBuf) &&
          writeFileBytes(tmpPng, pngBuf.data(), pngBuf.size(), nullptr)) {
        try {
          auto tables = rec.run(tmpPng, nullptr, nullptr);
          for (auto& t : tables) {
            if (t.grid.empty()) continue;
            DocBlock blk;
            blk.kind = DocBlock::Kind::Table;
            blk.table.grid = std::move(t.grid);
            blk.table.spans = std::move(t.spans);
            blk.table.aligns = std::move(t.aligns);
            blk.table.colPx = std::move(t.colPx);
            blk.table.rowPx = std::move(t.rowPx);
            outItems.push_back({trc.y0, trc.x0, std::move(blk)});
          }
        } catch (...) {
          // Fall through: table region will still be preserved as image if needed
        }
        DeleteFileW(widenUtf8(tmpPng).c_str());
      }
    }
  }

  // 2) Detect large graphic / chart regions outside tables (via saturated/colored blocks)
  std::vector<RectD> graphicRects;
  {
    cv::Mat hsv, satMask;
    cv::cvtColor(pageBgr, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, 48, 40), cv::Scalar(180, 255, 245), satMask);
    // Mask out table rects
    for (const auto& trc : tableRects) {
      cv::Rect rc((int)trc.x0, (int)trc.y0, std::max(1, (int)trc.w()), std::max(1, (int)trc.h()));
      rc &= cv::Rect(0, 0, W, H);
      if (rc.width > 0 && rc.height > 0) satMask(rc).setTo(0);
    }
    int dilX = std::max(18, W / 28);
    int dilY = std::max(14, H / 36);
    cv::Mat kDil = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(dilX, dilY));
    cv::Mat grouped;
    cv::dilate(satMask, grouped, kDil);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(grouped, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& cnt : contours) {
      cv::Rect rc = cv::boundingRect(cnt);
      if (rc.width < std::max(90, W / 7) || rc.height < std::max(70, H / 12)) continue;
      if (rc.width > W * 0.96 && rc.height > H * 0.92) continue;
      // Expand slightly to include axis tick labels around charts
      int padX = std::max(24, (int)(rc.width * 0.14));
      int padY = std::max(24, (int)(rc.height * 0.18));
      RectD gr = {(double)std::max(0, rc.x - padX), (double)std::max(0, rc.y - padY),
                  (double)std::min(W, rc.x + rc.width + padX),
                  (double)std::min(H, rc.y + rc.height + padY)};
      graphicRects.push_back(gr);
    }
    clusterGraphicRects(graphicRects, 20.0);
  }

  // 3) Run PP-OCRv6 on the page to recover text lines (both body text and chart axis labels)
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
      RectD rb = {(double)rc.x, (double)rc.y, (double)(rc.x + rc.width), (double)(rc.y + rc.height)};
      bool inTable = false;
      for (const auto& trc : tableRects) {
        if (rectOverlapRatio(rb, trc) > 0.5) {
          inTable = true;
          break;
        }
      }
      if (inTable) continue;
      crops.push_back(pageBgr(rc).clone());
      boxes.push_back(rb);
    }
    if (!crops.empty()) {
      auto recs = recModel->recognizeMany(crops, nullptr);
      for (size_t i = 0; i < recs.size() && i < boxes.size(); ++i) {
        std::string txt = trimUtf8(recs[i].text);
        if (txt.empty() || recs[i].score < 0.35) continue;
        TextLine tl;
        tl.box = boxes[i];
        tl.fontSize = std::clamp(boxes[i].h() * 72.0 / std::max(72.0, (double)opt.renderDpi), 8.0, 24.0);
        tl.text = std::move(txt);
        ocrLines.push_back(std::move(tl));
      }
    }
  }

  // 4) Process graphic / chart regions
  for (const auto& gr : graphicRects) {
    int x0 = std::clamp((int)std::floor(gr.x0), 0, W - 1);
    int y0 = std::clamp((int)std::floor(gr.y0), 0, H - 1);
    int x1 = std::clamp((int)std::ceil(gr.x1), x0 + 1, W);
    int y1 = std::clamp((int)std::ceil(gr.y1), y0 + 1, H);
    cv::Mat crop = pageBgr(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    double widthIn = std::clamp((gr.w() / (double)W) * 6.2, 2.2, 6.1);
    double heightIn = widthIn * ((double)crop.rows / std::max(1.0, (double)crop.cols));
    heightIn = std::clamp(heightIn, 1.4, 5.2);

    std::vector<TextLine> regionLabels;
    for (const auto& tl : ocrLines) {
      if (rectOverlapRatio(tl.box, gr) > 0.45) regionLabels.push_back(tl);
    }

    if (opt.tryEditableCharts) {
      DocChart ch = tryExtractEditableChart(gr, regionLabels, {}, crop, widthIn, heightIn);
      if (ch.confidence >= 0.55) {
        DocBlock blk;
        blk.kind = DocBlock::Kind::Chart;
        blk.chart = std::move(ch);
        outItems.push_back({gr.y0, gr.x0, std::move(blk)});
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
    outItems.push_back({gr.y0, gr.x0, std::move(blk)});
  }

  // 5) Remaining OCR lines outside tables & graphics become headings / paragraphs
  std::vector<TextLine> bodyLines;
  for (const auto& tl : ocrLines) {
    bool covered = false;
    for (const auto& gr : graphicRects) {
      if (rectOverlapRatio(tl.box, gr) > 0.45) {
        covered = true;
        break;
      }
    }
    if (!covered) bodyLines.push_back(tl);
  }
  buildParagraphBlocks(bodyLines, (double)W, outItems);
}

}  // namespace

DocWriteStats convertDocumentToDocx(const std::string& inputPath, const std::string& outDocxPath,
                                    const ModelDirs& dirs, const DocConvertOptions& opt,
                                    const ProgressFn& progress,
                                    const std::atomic<bool>* cancel) {
  auto report = [&](int pct, const std::wstring& msg) {
    if (progress) progress(pct, msg);
  };
  auto checkCancel = [&]() {
    if (cancel && cancel->load()) throw Cancelled();
  };

  RichDocument doc;
  std::unique_ptr<DetModel> detModel;
  std::unique_ptr<RecModel> recModel;
  auto ensureOcrModels = [&]() {
    if (!detModel && !dirs.det.empty() && !dirs.rec.empty()) {
      EngineOptions eopt;
      eopt.device = (dirs.ocrDevice == OcrDevice::Cpu)
                        ? PaddleDevice::Cpu
                        : (dirs.ocrDevice == OcrDevice::Gpu ? PaddleDevice::Gpu : PaddleDevice::Auto);
      eopt.gpuId = dirs.ocrGpuId;
      detModel = std::make_unique<DetModel>(dirs.det, eopt);
      recModel = std::make_unique<RecModel>(dirs.rec, eopt);
    }
  };

  if (isPdfPath(inputPath)) {
    report(5, L"正在打开 PDF 文档...");
    PdfOpenStatus openStatus = PdfOpenStatus::Ok;
    std::wstring why;
    PdfDoc pdfDoc = PdfDoc::open(inputPath, opt.pdf.password, &openStatus, &why, cancel);
    if (!pdfDoc.isOpen()) {
      throw std::runtime_error("无法打开 PDF：" + narrowUtf8(why));
    }
    const int totalPages = pdfDoc.pageCount();
    std::vector<int> pages;
    std::string pageErr;
    if (!parsePdfPageRange(opt.pdf.pageRange, totalPages, &pages, &pageErr)) {
      throw std::runtime_error("PDF 页码范围无效：" + pageErr);
    }
    if (pages.empty()) {
      for (int p = 0; p < totalPages; ++p) pages.push_back(p);
    }

    // Open a PDFium document handle for text/vector inspection alongside PdfDoc rendering
    std::string fileBytes;
    {
      std::wstring rwhy;
      if (!readFileBytes(inputPath, fileBytes, &rwhy)) {
        throw std::runtime_error("无法读取 PDF 文件：" + narrowUtf8(rwhy));
      }
    }

    FPDF_DOCUMENT rawDoc = nullptr;
    {
      std::lock_guard<std::mutex> lock(pdfiumMutex());
      rawDoc = FPDF_LoadMemDocument(fileBytes.data(), (int)fileBytes.size(),
                                    opt.pdf.password.empty() ? nullptr : opt.pdf.password.c_str());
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

    for (size_t pi = 0; pi < pages.size(); ++pi) {
      checkCancel();
      const int page0 = pages[pi];
      const int page1 = page0 + 1;
      int basePct = 10 + (int)((pi * 80) / std::max<size_t>(1, pages.size()));
      report(basePct, L"正在解析第 " + std::to_wstring(page1) + L" / " +
                          std::to_wstring(totalPages) + L" 页（文字、表格与图表）...");

      if (pi > 0) {
        DocBlock pb;
        pb.kind = DocBlock::Kind::PageBreak;
        doc.blocks.push_back(std::move(pb));
      }

      std::vector<TextLine> pdfLines;
      std::vector<RectD> imageRects;
      std::vector<RectD> vectorGraphicRects;
      std::vector<VectorBar> vectorBars;
      std::vector<RectD> tableRects;
      std::vector<RectD> allGridLineRects;
      double pageW = 595.0;
      double pageH = 842.0;

      if (rawDoc) {
        std::lock_guard<std::mutex> lock(pdfiumMutex());
        FPDF_PAGE page = FPDF_LoadPage(rawDoc, page0);
        if (page) {
          pageW = std::max(1.0, FPDF_GetPageWidth(page));
          pageH = std::max(1.0, FPDF_GetPageHeight(page));
          extractPdfPageTextLines(page, pageH, pdfLines);

          // Inspect page objects for images, vector chart bars, and table rulings
          struct SegLine {
            RectD box;
            bool horiz = false;
          };
          std::vector<SegLine> gridLines;
          const int objCount = FPDFPage_CountObjects(page);
          for (int oi = 0; oi < objCount; ++oi) {
            FPDF_PAGEOBJECT obj = FPDFPage_GetObject(page, oi);
            if (!obj) continue;
            const int otype = FPDFPageObj_GetType(obj);
            float l = 0, b = 0, r = 0, t = 0;
            if (!FPDFPageObj_GetBounds(obj, &l, &b, &r, &t)) continue;
            RectD rc = {(double)l, pageH - (double)t, (double)r, pageH - (double)b};
            if (rc.w() < 0.5 && rc.h() < 0.5) continue;

            if (otype == FPDF_PAGEOBJ_IMAGE) {
              if (rc.w() >= 48.0 && rc.h() >= 36.0 &&
                  !(rc.w() > pageW * 0.95 && rc.h() > pageH * 0.95)) {
                imageRects.push_back(rc);
              }
            } else if (otype == FPDF_PAGEOBJ_PATH) {
              // Skip full-page background fills
              if (rc.w() > pageW * 0.92 && rc.h() > pageH * 0.88) continue;

              // Thin axis-aligned line => potential table ruling or axis line
              if ((rc.h() <= 2.2 && rc.w() >= 24.0) || (rc.w() <= 2.2 && rc.h() >= 18.0)) {
                gridLines.push_back({rc, rc.w() >= rc.h()});
                allGridLineRects.push_back(rc);
                continue;
              }

              int fillMode = FPDF_FILLMODE_NONE;
              FPDF_BOOL stroke = FALSE;
              FPDFPath_GetDrawMode(obj, &fillMode, &stroke);
              unsigned int fr = 0, fg = 0, fb = 0, fa = 0;
              bool hasColorFill = false;
              if (fillMode != FPDF_FILLMODE_NONE &&
                  FPDFPageObj_GetFillColor(obj, &fr, &fg, &fb, &fa) && fa > 40) {
                // Ignore white / near-white background rectangles
                bool isNearWhite = (fr > 238 && fg > 238 && fb > 238);
                bool isLightGray = (std::max({fr, fg, fb}) - std::min({fr, fg, fb}) < 16 && fr > 215);
                if (!isNearWhite && !isLightGray) {
                  hasColorFill = true;
                  // Colored filled rect of bar-like proportions => candidate chart bar
                  if (rc.w() >= 4.0 && rc.h() >= 6.0 && rc.w() < pageW * 0.35 &&
                      rc.h() < pageH * 0.6) {
                    vectorBars.push_back({rc, fr, fg, fb});
                  }
                }
              }

              if (hasColorFill || (stroke && rc.w() >= 10.0 && rc.h() >= 10.0)) {
                vectorGraphicRects.push_back(rc);
              }
            }
          }

          // Detect wired table bounding boxes from intersecting horizontal & vertical rulings
          std::vector<RectD> hSegs, vSegs;
          for (const auto& gl : gridLines) {
            if (gl.horiz) hSegs.push_back(gl.box);
            else vSegs.push_back(gl.box);
          }
          if (hSegs.size() >= 3 && vSegs.size() >= 2) {
            std::vector<RectD> cand;
            for (const auto& hs : hSegs) {
              int vCross = 0;
              for (const auto& vs : vSegs) {
                if (vs.cx() >= hs.x0 - 4.0 && vs.cx() <= hs.x1 + 4.0 &&
                    hs.cy() >= vs.y0 - 4.0 && hs.cy() <= vs.y1 + 4.0) {
                  ++vCross;
                }
              }
              if (vCross >= 2) cand.push_back(hs);
            }
            for (const auto& vs : vSegs) {
              int hCross = 0;
              for (const auto& hs : hSegs) {
                if (vs.cx() >= hs.x0 - 4.0 && vs.cx() <= hs.x1 + 4.0 &&
                    hs.cy() >= vs.y0 - 4.0 && hs.cy() <= vs.y1 + 4.0) {
                  ++hCross;
                }
              }
              if (hCross >= 2) cand.push_back(vs);
            }
            clusterGraphicRects(cand, 6.0);
            for (const auto& r : cand) {
              if (r.w() >= pageW * 0.25 && r.h() >= 36.0) tableRects.push_back(r);
            }
          }

          FPDF_ClosePage(page);
        }
      }

      std::vector<PageBlockItem> pageItems;

      // Electronic PDF path if page has meaningful text layer (>= 4 text lines)
      if (pdfLines.size() >= 4) {
        // 1) Extract native PDF tables for this page via existing extractPdfTextTables
        std::vector<PdfTextTable> pdfTables;
        std::wstring twhy;
        if (extractPdfTextTables(inputPath, opt.pdf.password, std::to_string(page1), &pdfTables,
                                 &twhy) &&
            !pdfTables.empty()) {
          // If no geometric tableRect was found, approximate table rect from matching text lines
          if (tableRects.empty()) {
            RectD approx = {pageW, pageH, 0.0, 0.0};
            bool any = false;
            for (const auto& pt : pdfTables) {
              for (const auto& row : pt.grid) {
                for (const auto& cell : row) {
                  if (cell.size() < 2) continue;
                  for (const auto& tl : pdfLines) {
                    if (tl.text.find(cell) != std::string::npos ||
                        cell.find(tl.text) != std::string::npos) {
                      approx = any ? rectUnion(approx, tl.box) : tl.box;
                      any = true;
                    }
                  }
                }
              }
            }
            if (any && approx.w() > 40.0 && approx.h() > 20.0) tableRects.push_back(approx);
          }
          for (size_t ti = 0; ti < pdfTables.size(); ++ti) {
            DocBlock blk;
            blk.kind = DocBlock::Kind::Table;
            blk.table.grid = std::move(pdfTables[ti].grid);
            blk.table.spans = std::move(pdfTables[ti].spans);
            blk.table.colPx = std::move(pdfTables[ti].colPx);
            blk.table.rowPx = std::move(pdfTables[ti].rowPx);
            double sy = (ti < tableRects.size()) ? tableRects[ti].y0 : pageH * 0.5;
            double sx = (ti < tableRects.size()) ? tableRects[ti].x0 : 0.0;
            pageItems.push_back({sy, sx, std::move(blk)});
          }
        } else {
          // No structured table extracted; don't hide text inside candidate tableRects
          tableRects.clear();
        }

        // 2) Cluster vector graphic regions + embedded images (excluding table areas)
        std::vector<RectD> graphicRects;
        for (const auto& r : vectorGraphicRects) {
          bool inTbl = false;
          for (const auto& trc : tableRects) {
            if (rectOverlapRatio(r, trc) > 0.55) {
              inTbl = true;
              break;
            }
          }
          if (!inTbl) graphicRects.push_back(r);
        }
        // Include non-table axis / grid lines so chart bars and axes bridge into one region
        for (const auto& gl : allGridLineRects) {
          bool inTbl = false;
          for (const auto& trc : tableRects) {
            if (rectOverlapRatio(gl, trc) > 0.35 || rectsOverlap(gl, trc, 4.0)) {
              inTbl = true;
              break;
            }
          }
          if (!inTbl) graphicRects.push_back(gl);
        }
        clusterGraphicRects(graphicRects, 44.0);
        // Filter out tiny decorative bullets/rules
        graphicRects.erase(
            std::remove_if(graphicRects.begin(), graphicRects.end(),
                           [](const RectD& r) { return r.w() < 65.0 || r.h() < 45.0; }),
            graphicRects.end());

        // Add embedded images that aren't already inside a graphic cluster
        for (const auto& ir : imageRects) {
          bool merged = false;
          for (auto& gr : graphicRects) {
            if (rectsOverlap(ir, gr, 12.0)) {
              gr = rectUnion(gr, ir);
              merged = true;
              break;
            }
          }
          if (!merged) graphicRects.push_back(ir);
        }

        // Expand graphic rects slightly to capture adjacent axis tick labels & titles
        std::vector<RectD> expandedGraphics;
        expandedGraphics.reserve(graphicRects.size());
        for (const auto& gr : graphicRects) {
          RectD ex = {std::max(0.0, gr.x0 - 42.0), std::max(0.0, gr.y0 - 28.0),
                      std::min(pageW, gr.x1 + 24.0), std::min(pageH, gr.y1 + 32.0)};
          expandedGraphics.push_back(ex);
        }

        // Render page once at high DPI if we have any graphic / chart regions
        cv::Mat pageBgr;
        if (!expandedGraphics.empty()) {
          std::wstring rwhy;
          pdfDoc.renderPageBgr(page0, opt.renderDpi, 3200, &pageBgr, &rwhy, cancel);
        }

        for (size_t gi = 0; gi < expandedGraphics.size(); ++gi) {
          const RectD& gr = expandedGraphics[gi];
          cv::Mat cropBgr;
          if (!pageBgr.empty()) {
            const double sx = (double)pageBgr.cols / pageW;
            const double sy = (double)pageBgr.rows / pageH;
            int x0 = std::clamp((int)std::floor(gr.x0 * sx), 0, pageBgr.cols - 1);
            int y0 = std::clamp((int)std::floor(gr.y0 * sy), 0, pageBgr.rows - 1);
            int x1 = std::clamp((int)std::ceil(gr.x1 * sx), x0 + 1, pageBgr.cols);
            int y1 = std::clamp((int)std::ceil(gr.y1 * sy), y0 + 1, pageBgr.rows);
            cropBgr = pageBgr(cv::Rect(x0, y0, x1 - x0, y1 - y0));
          }

          double widthIn = std::clamp((gr.w() / pageW) * 6.2, 2.0, 6.1);
          double heightIn = std::clamp(widthIn * (gr.h() / std::max(1.0, gr.w())), 1.2, 5.2);

          std::vector<TextLine> regionLabels;
          for (const auto& tl : pdfLines) {
            if (rectOverlapRatio(tl.box, gr) > 0.45) regionLabels.push_back(tl);
          }
          std::vector<VectorBar> regionBars;
          for (const auto& vb : vectorBars) {
            if (rectOverlapRatio(vb.box, gr) > 0.45) regionBars.push_back(vb);
          }

          if (opt.tryEditableCharts) {
            DocChart ch =
                tryExtractEditableChart(gr, regionLabels, regionBars, cropBgr, widthIn, heightIn);
            if (ch.confidence >= 0.55) {
              DocBlock blk;
              blk.kind = DocBlock::Kind::Chart;
              blk.chart = std::move(ch);
              pageItems.push_back({gr.y0, gr.x0, std::move(blk)});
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
            pageItems.push_back({gr.y0, gr.x0, std::move(blk)});
          }
        }

        // 3) Remaining text lines outside tables & graphic/chart areas => headings & paragraphs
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
            for (const auto& gr : expandedGraphics) {
              if (rectOverlapRatio(tl.box, gr) > 0.45) {
                covered = true;
                break;
              }
            }
          }
          if (!covered) bodyLines.push_back(tl);
        }
        buildParagraphBlocks(bodyLines, pageW, pageItems);
      } else {
        // Scanned PDF page: render and run raster pipeline
        cv::Mat pageBgr;
        std::wstring rwhy;
        if (pdfDoc.renderPageBgr(page0, opt.renderDpi, 3200, &pageBgr, &rwhy, cancel) &&
            !pageBgr.empty()) {
          ensureOcrModels();
          processRasterPage(pageBgr, dirs, opt, detModel.get(), recModel.get(), pageItems);
        }
      }

      std::sort(pageItems.begin(), pageItems.end(),
                [](const PageBlockItem& a, const PageBlockItem& b) {
                  if (std::fabs(a.sortY - b.sortY) > 12.0) return a.sortY < b.sortY;
                  return a.sortX < b.sortX;
                });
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
    report(30, L"正在分析版面（文字、表格与图表）...");
    ensureOcrModels();
    std::vector<PageBlockItem> pageItems;
    processRasterPage(bgr, dirs, opt, detModel.get(), recModel.get(), pageItems);
    std::sort(pageItems.begin(), pageItems.end(),
              [](const PageBlockItem& a, const PageBlockItem& b) {
                if (std::fabs(a.sortY - b.sortY) > 12.0) return a.sortY < b.sortY;
                return a.sortX < b.sortX;
              });
    for (auto& item : pageItems) doc.blocks.push_back(std::move(item.block));
  }

  checkCancel();
  report(92, L"正在生成 Word (.docx) 文档与可编辑图表...");
  DocWriteStats stats = writeRichDocx(outDocxPath, doc);
  report(100, L"Word 文档导出完成。");
  return stats;
}

}  // namespace tr
