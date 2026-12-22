#pragma once

// SelfDeveloped wired-table recovery for extreme-aspect / complex merged wired tables.
// Strictly decoupled from MinerU (`mineru_table.h/.cpp` remains unmodified upstream logic).
// Reuses only read-only data types & pure HTML/logic utilities from `mineru_table.h` and
// grid-mask primitives from `wired_grid.h`.

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <regex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "mineru_table.h"
#include "wired_grid.h"

namespace tr {
namespace self_wired {

namespace detail {

inline std::string trimSpaces(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

inline uint32_t decodeUtf8At(const std::string& s, size_t pos, size_t* nextPos) {
  const unsigned char b0 = static_cast<unsigned char>(s[pos]);
  if (b0 < 0x80) {
    *nextPos = pos + 1;
    return b0;
  }
  if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
    *nextPos = pos + 2;
    return ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
  }
  if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
    *nextPos = pos + 3;
    return ((b0 & 0x0F) << 12) |
           ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
  }
  if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
    *nextPos = pos + 4;
    return ((b0 & 0x07) << 18) |
           ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
  }
  *nextPos = pos + 1;
  return b0;
}

inline std::vector<uint32_t> toCodepoints(const std::string& s) {
  std::vector<uint32_t> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t np = pos;
    out.push_back(decodeUtf8At(s, pos, &np));
    pos = np;
  }
  return out;
}

inline std::string fromCodepoints(const std::vector<uint32_t>& cps, size_t start, size_t end) {
  std::string out;
  for (size_t i = start; i < end && i < cps.size(); ++i) {
    const uint32_t cp = cps[i];
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

inline double charVisualWeight(uint32_t cp) {
  if (cp == ' ' || cp == '\t') return 0.35;
  if (cp >= 0x4E00 && cp <= 0x9FFF) return 1.0;
  if (cp >= 0x3000 && cp <= 0x303F) return 1.0;
  if (cp >= 0xFF00 && cp <= 0xFFEF) return 1.0;
  return 0.55;
}

inline mineru::Rect4 quadToRect02(const mineru::Poly4x2& q) {
  return {q[0][0], q[0][1], q[2][0], q[2][1]};
}

inline mineru::Poly4x2 rectToQuad(const mineru::Rect4& r) {
  return {{{r[0], r[1]}, {r[2], r[1]}, {r[2], r[3]}, {r[0], r[3]}}};
}

inline mineru::Rect4 intersectBox(const mineru::Rect4& box1, const mineru::Rect4& box2) {
  double x0 = std::max(box1[0], box2[0]);
  double y0 = std::max(box1[1], box2[1]);
  double x1 = std::min(box1[2], box2[2]);
  double y1 = std::min(box1[3], box2[3]);
  if (x1 <= x0) {
    x0 = box2[0];
    x1 = box2[2];
  }
  if (y1 <= y0) {
    y0 = box1[1];
    y1 = box1[3];
  }
  return {x0, y0, x1, y1};
}

inline mineru::OcrItem makeSplitOcrItem(const mineru::OcrItem& orig, const mineru::Rect4& bbox,
                                        const std::string& text) {
  mineru::OcrItem item = orig;
  item.quad = rectToQuad(bbox);
  item.rect = bbox;
  item.text = text;
  return item;
}

inline std::vector<std::string> extractCellTokens(const std::string& text, size_t cellCount) {
  const std::string stripped = trimSpaces(text);
  if (stripped.empty()) return {};
  std::vector<std::string> tokens;
  size_t pos = 0;
  static const std::regex kTokenRe(
      R"(^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^[-+]?\d{1,3}(?:,\d{3})+(?:\.\d{2})?%?|^[-+]?\d+(?:\.\d+)?%?|[A-Za-z]+)");
  while (pos < stripped.size()) {
    if (std::isspace(static_cast<unsigned char>(stripped[pos]))) {
      ++pos;
      continue;
    }
    size_t nextPos = pos;
    uint32_t cp = decodeUtf8At(stripped, pos, &nextPos);
    if (cp >= 0x4E00 && cp <= 0x9FFF) {
      size_t start = pos;
      pos = nextPos;
      while (pos < stripped.size()) {
        size_t np = pos;
        uint32_t c2 = decodeUtf8At(stripped, pos, &np);
        if (c2 < 0x4E00 || c2 > 0x9FFF) break;
        pos = np;
      }
      tokens.push_back(stripped.substr(start, pos - start));
      continue;
    }
    std::smatch m;
    if (std::regex_search(stripped.begin() + static_cast<std::ptrdiff_t>(pos), stripped.end(), m,
                          kTokenRe, std::regex_constants::match_continuous)) {
      tokens.push_back(m.str(0));
      pos += static_cast<size_t>(m.length(0));
      continue;
    }
    return {};
  }
  if (tokens.size() != cellCount) return {};
  return tokens;
}

inline std::vector<std::string> splitTextByCellBoundaries(
    const std::string& text, const mineru::Rect4& ocrBox,
    const std::vector<mineru::Rect4>& candidateBoxes) {
  const std::string stripped = trimSpaces(text);
  const auto cps = toCodepoints(stripped);
  if (cps.size() < candidateBoxes.size()) return {};
  const double ocrWidth = ocrBox[2] - ocrBox[0];
  if (ocrWidth <= 0.0) return {};

  std::vector<double> weights;
  weights.reserve(cps.size());
  double totalWeight = 0.0;
  for (uint32_t cp : cps) {
    double w = charVisualWeight(cp);
    weights.push_back(w);
    totalWeight += w;
  }
  if (totalWeight <= 0.0) return {};

  std::vector<double> cumWeights(cps.size(), 0.0);
  double acc = 0.0;
  for (size_t i = 0; i < cps.size(); ++i) {
    acc += weights[i];
    cumWeights[i] = acc;
  }

  std::vector<size_t> splitIndices;
  std::vector<double> splitBoundaries;
  size_t previousIdx = 0;
  for (size_t k = 0; k + 1 < candidateBoxes.size(); ++k) {
    const double boundaryX = (candidateBoxes[k][2] + candidateBoxes[k + 1][0]) * 0.5;
    const double ratio = std::clamp((boundaryX - ocrBox[0]) / ocrWidth, 0.0, 1.0);
    const double targetWeight = totalWeight * ratio;
    const size_t lb = static_cast<size_t>(
        std::lower_bound(cumWeights.begin(), cumWeights.end(), targetWeight) - cumWeights.begin());
    size_t splitIdx = lb + 1;
    if (lb >= cumWeights.size()) {
      splitIdx = cumWeights.size();
    } else if (lb > 0) {
      const double distPrev = std::fabs(targetWeight - cumWeights[lb - 1]);
      const double distCurr = std::fabs(cumWeights[lb] - targetWeight);
      if (distPrev < distCurr) splitIdx = lb;
    }

    const size_t remainingBoundaries = candidateBoxes.size() - splitIndices.size() - 1;
    const size_t minIdx = previousIdx + 1;
    const size_t maxIdx = cps.size() - remainingBoundaries;
    splitIdx = std::clamp(splitIdx, minIdx, maxIdx);
    if (splitIdx <= previousIdx) return {};
    splitIndices.push_back(splitIdx);
    splitBoundaries.push_back(std::clamp(boundaryX, ocrBox[0], ocrBox[2]));
    previousIdx = splitIdx;
  }

  std::vector<std::string> segments;
  size_t start = 0;
  splitIndices.push_back(cps.size());
  for (size_t splitIdx : splitIndices) {
    std::string seg = trimSpaces(fromCodepoints(cps, start, splitIdx));
    if (seg.empty()) return {};
    segments.push_back(std::move(seg));
    start = splitIdx;
  }

  std::vector<double> splitPositions;
  splitPositions.push_back(ocrBox[0]);
  splitPositions.insert(splitPositions.end(), splitBoundaries.begin(), splitBoundaries.end());
  splitPositions.push_back(ocrBox[2]);

  for (size_t k = 0; k < segments.size(); ++k) {
    const auto segCps = toCodepoints(segments[k]);
    double segWeight = 0.0;
    for (uint32_t cp : segCps) segWeight += charVisualWeight(cp);
    const double expectedWidth = ocrWidth * segWeight / totalWeight;
    if (splitPositions[k + 1] - splitPositions[k] < expectedWidth * 0.6) return {};
  }
  return segments;
}

inline double minProjectionSegmentWidth(const std::string& text, const mineru::Rect4& ocrBox) {
  const std::string stripped = trimSpaces(text);
  const double ocrWidth = ocrBox[2] - ocrBox[0];
  if (stripped.empty() || ocrWidth <= 0.0) return std::numeric_limits<double>::infinity();
  const auto cps = toCodepoints(stripped);
  if (cps.empty()) return std::numeric_limits<double>::infinity();
  double totalWeight = 0.0;
  double minW = std::numeric_limits<double>::infinity();
  for (uint32_t cp : cps) {
    double w = charVisualWeight(cp);
    totalWeight += w;
    minW = std::min(minW, w);
  }
  if (totalWeight <= 0.0) return std::numeric_limits<double>::infinity();
  return std::max(ocrWidth * minW / totalWeight * 0.7, ocrWidth * 0.04);
}

inline bool sameRowAdjacentCells(const std::vector<mineru::Rect4>& candidateBoxes) {
  if (candidateBoxes.size() < 2) return false;
  for (size_t k = 0; k + 1 < candidateBoxes.size(); ++k) {
    const mineru::Rect4& L = candidateBoxes[k];
    const mineru::Rect4& R = candidateBoxes[k + 1];
    const double yOverlap = std::min(L[3], R[3]) - std::max(L[1], R[1]);
    const double minH = std::min(L[3] - L[1], R[3] - R[1]);
    if (minH <= 0.0 || yOverlap / minH < 0.6) return false;
    const double gap = R[0] - L[2];
    const double minW = std::min(L[2] - L[0], R[2] - R[0]);
    if (std::abs(gap) > std::max(2.0, minW * 0.3)) return false;
  }
  return true;
}

inline std::vector<std::pair<int, mineru::OcrItem>> splitCrossCellOcrResult(
    const mineru::OcrItem& gtBox, const mineru::Rect4& ocrBox,
    const std::vector<mineru::Rect4>& predBoxes, const std::vector<int>& candidateIndices) {
  if (candidateIndices.size() < 2) return {};
  std::vector<int> sortedIndices = candidateIndices;
  std::sort(sortedIndices.begin(), sortedIndices.end(),
            [&](int a, int b) { return predBoxes[(size_t)a][0] < predBoxes[(size_t)b][0]; });
  std::vector<mineru::Rect4> candidateBoxes;
  candidateBoxes.reserve(sortedIndices.size());
  for (int idx : sortedIndices) candidateBoxes.push_back(predBoxes[(size_t)idx]);
  if (!sameRowAdjacentCells(candidateBoxes)) return {};

  std::vector<std::string> segments = extractCellTokens(gtBox.text, sortedIndices.size());
  if (segments.empty()) {
    segments = splitTextByCellBoundaries(gtBox.text, ocrBox, candidateBoxes);
  }
  if (segments.size() != sortedIndices.size()) return {};

  std::vector<std::pair<int, mineru::OcrItem>> out;
  out.reserve(sortedIndices.size());
  for (size_t k = 0; k < sortedIndices.size(); ++k) {
    mineru::Rect4 bbox = intersectBox(ocrBox, candidateBoxes[k]);
    out.emplace_back(sortedIndices[k], makeSplitOcrItem(gtBox, bbox, segments[k]));
  }
  return out;
}

inline int selectClearBestCell(const std::vector<int>& candidateIndices,
                               const std::vector<double>& coverageScores,
                               const std::vector<double>& iouScores,
                               const mineru::Rect4& ocrBox,
                               const std::vector<mineru::Rect4>& predBoxes) {
  if (candidateIndices.empty()) return -1;
  if (candidateIndices.size() == 1) return candidateIndices[0];
  std::vector<int> ranked = candidateIndices;
  std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
    if (coverageScores[(size_t)a] != coverageScores[(size_t)b])
      return coverageScores[(size_t)a] > coverageScores[(size_t)b];
    return iouScores[(size_t)a] > iouScores[(size_t)b];
  });
  const int bestIdx = ranked[0];
  const int secondIdx = ranked[1];
  const double bestCov = coverageScores[(size_t)bestIdx];
  const double secondCov = coverageScores[(size_t)secondIdx];

  const double cx = (ocrBox[0] + ocrBox[2]) * 0.5;
  const double cy = (ocrBox[1] + ocrBox[3]) * 0.5;
  std::vector<int> centerHits;
  for (int idx : candidateIndices) {
    const mineru::Rect4& b = predBoxes[(size_t)idx];
    if (b[0] <= cx && cx < b[2] && b[1] <= cy && cy <= b[3]) centerHits.push_back(idx);
  }
  if (centerHits.size() == 1 && centerHits[0] == bestIdx) {
    if (bestCov >= 0.55 && bestCov - secondCov >= 0.15) return bestIdx;
  }
  if (bestCov >= 0.65 && bestCov - secondCov >= 0.20) return bestIdx;
  return -1;
}

inline double calculateContrastBgr(const cv::Mat& crop) {
  if (crop.empty() || crop.rows < 1 || crop.cols < 1) return 0.0;
  cv::Mat gray;
  if (crop.channels() == 3)
    cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
  else if (crop.channels() == 4)
    cv::cvtColor(crop, gray, cv::COLOR_BGRA2GRAY);
  else
    gray = crop;
  double minV = 0.0, maxV = 0.0;
  cv::minMaxLoc(gray, &minV, &maxV);
  return (maxV - minV) / 255.0;
}

inline bool shouldDropBlankCellRecResult(const std::string& text, double score) {
  if (score < 0.6) return true;
  const std::string norm = trimSpaces(text);
  if (norm.empty()) return true;
  static const std::unordered_set<std::string> kDropTexts = {
      "1",        "\xE4\xB8\x80", "\xE2\x80\x94", "\xE5\x8F\xA3", "\xE2\x96\xA0",
      "\xEF\xBC\x88" "204\xE5\x8F\xB7", "\xEF\xBC\x88" "20", "\xEF\xBC\x88" "2",
      "\xEF\xBC\x88" "2\xE5\x8F\xB7", "\xEF\xBC\x88" "20\xE5\x8F\xB7", "\xE5\x8F\xB7",
      "\xEF\xBC\x88" "204"};
  return kDropTexts.count(norm) > 0;
}

// Extracts wired cell polygons in CCW order [TL, BL, BR, TR] with:
// - single-column partial horizontal rules preserved for stacked merged sub-rows
// - real-rule-segment horizontal merge check (resistant to text/watermark crossings)
// - bottom-edge extension when the bottom rule sits on the image edge
inline std::vector<mineru::Poly4x2> extractCellPolygons(const cv::Mat& bgrIn, bool colorRules,
                                                        GridSensitivity sensitivity) {
  if (bgrIn.empty() || bgrIn.rows < 20 || bgrIn.cols < 20) return {};
  constexpr int kGridWorkTrigger = 4000;
  constexpr int kGridWorkMaxSide = 1600;
  const int fullLong = std::max(bgrIn.rows, bgrIn.cols);
  const double workScale =
      fullLong > kGridWorkTrigger ? (double)kGridWorkMaxSide / (double)fullLong : 1.0;
  cv::Mat bgr = bgrIn;
  if (workScale < 1.0) {
    cv::resize(bgrIn, bgr,
               cv::Size(std::max(1, (int)std::lround(bgrIn.cols * workScale)),
                        std::max(1, (int)std::lround(bgrIn.rows * workScale))),
               0, 0, cv::INTER_AREA);
  }
  const int h = bgr.rows, w = bgr.cols;

  auto tryTier = [&](wired_detail::MaskTier tier) -> std::vector<mineru::Poly4x2> {
    cv::Mat hMask, vMask;
    wired_detail::extractGridLineMasksAdaptive(bgr, &hMask, &vMask, colorRules, tier, nullptr);
    std::vector<int> rowProj((size_t)h, 0), colProj((size_t)w, 0);
    for (int y = 0; y < h; ++y) rowProj[(size_t)y] = cv::countNonZero(hMask.row(y));
    for (int x = 0; x < w; ++x) colProj[(size_t)x] = cv::countNonZero(vMask.col(x));

    int yFirst = -1, yLast = -1, xFirst = -1, xLast = -1;
    for (int y = 0; y < h; ++y) {
      if (rowProj[(size_t)y] >= w / 4) {
        if (yFirst < 0) yFirst = y;
        yLast = y;
      }
    }
    for (int x = 0; x < w; ++x) {
      if (colProj[(size_t)x] >= h / 4) {
        if (xFirst < 0) xFirst = x;
        xLast = x;
      }
    }
    if (yFirst < 0 || xFirst < 0) return {};

    const int effW = xLast - xFirst + 1;
    const int effH = yLast - yFirst + 1;
    const int rowThresh = std::max(3, static_cast<int>(effW * 0.30));
    const int colThresh = std::max(3, static_cast<int>(effH * 0.30));
    std::vector<char> rowKeep((size_t)h, 0), colKeep((size_t)w, 0);
    for (int y = yFirst; y <= yLast; ++y) rowKeep[(size_t)y] = rowProj[(size_t)y] >= rowThresh;
    for (int x = xFirst; x <= xLast; ++x) colKeep[(size_t)x] = colProj[(size_t)x] >= colThresh;

    std::vector<int> xs = wired_detail::clusterProjectionPeaks(colProj, colKeep, 8);
    if (xs.size() < 3) return {};

    // Preserve single-column partial horizontal rules (e.g. stacked sub-rows under a
    // row-spanning parent cell) so DSU keeps them where drawn and merges elsewhere.
    std::vector<int> rowProjForCluster = rowProj;
    std::vector<char> rowKeepAll = rowKeep;
    std::vector<int> bandCount((size_t)h, 0);
    for (size_t ci = 0; ci + 1 < xs.size(); ++ci) {
      const int x0 = xs[ci], x1 = xs[ci + 1];
      const int bandW = x1 - x0;
      if (bandW < 24) continue;
      const int need = static_cast<int>(bandW * 0.9);
      for (int y = yFirst; y <= yLast; ++y) {
        const uchar* p = hMask.ptr<uchar>(y);
        int count = 0;
        for (int x = x0; x < x1; ++x) count += p[x] ? 1 : 0;
        bandCount[(size_t)y] = count;
      }
      for (int y = yFirst; y <= yLast; ++y) {
        const int best = std::max({bandCount[(size_t)y],
                                   y > yFirst ? bandCount[(size_t)y - 1] : 0,
                                   y < yLast ? bandCount[(size_t)y + 1] : 0});
        if (best >= need) {
          rowKeepAll[(size_t)y] = 1;
          if (rowProjForCluster[(size_t)y] < 1) rowProjForCluster[(size_t)y] = 1;
        }
      }
    }
    std::vector<int> ys = wired_detail::clusterProjectionPeaks(rowProjForCluster, rowKeepAll, 6);
    if (ys.size() < 3) return {};
    {
      std::vector<int> gaps;
      for (size_t i = 1; i < ys.size(); ++i) gaps.push_back(ys[i] - ys[i - 1]);
      std::sort(gaps.begin(), gaps.end());
      const int medGap = gaps.empty() ? 0 : gaps[gaps.size() / 2];
      if (ys.back() < h - 1 && h - 1 - ys.back() <= std::max(8, medGap)) ys.push_back(h - 1);
    }

    // Symmetric: preserve single-row partial vertical rules (e.g. nested sub-columns
    // inside a wide column) so DSU keeps them where drawn and merges elsewhere.
    std::vector<int> colProjForCluster = colProj;
    std::vector<char> colKeepAll = colKeep;
    std::vector<int> colBandCount((size_t)w, 0);
    for (size_t ri = 0; ri + 1 < ys.size(); ++ri) {
      const int y0 = ys[ri], y1 = ys[ri + 1];
      const int bandH = y1 - y0;
      if (bandH < 24) continue;
      const int need = static_cast<int>(bandH * 0.9);
      std::fill(colBandCount.begin() + xFirst, colBandCount.begin() + xLast + 1, 0);
      for (int y = y0; y < y1; ++y) {
        const uchar* p = vMask.ptr<uchar>(y);
        for (int x = xFirst; x <= xLast; ++x) colBandCount[(size_t)x] += p[x] ? 1 : 0;
      }
      for (int x = xFirst; x <= xLast; ++x) {
        const int best = std::max({colBandCount[(size_t)x],
                                   x > xFirst ? colBandCount[(size_t)x - 1] : 0,
                                   x < xLast ? colBandCount[(size_t)x + 1] : 0});
        if (best >= need) {
          colKeepAll[(size_t)x] = 1;
          if (colProjForCluster[(size_t)x] < 1) colProjForCluster[(size_t)x] = 1;
        }
      }
    }
    xs = wired_detail::clusterProjectionPeaks(colProjForCluster, colKeepAll, 8);
    if (xs.size() < 3) return {};

    const int R = static_cast<int>(ys.size()) - 1;
    const int C = static_cast<int>(xs.size()) - 1;
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    wired_detail::Dsu dsu(R * C);
    constexpr double kMergeEdgeThresh = 0.45;
    constexpr int kEdgeGrad = 22;
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        if (c + 1 < C) {
          const double cov = wired_detail::borderCoverage(
              vMask, gray, true, xs[(size_t)c + 1], ys[(size_t)r],
              ys[(size_t)r + 1] - ys[(size_t)r], kEdgeGrad);
          if (cov < kMergeEdgeThresh) dsu.unite(r * C + c, r * C + (c + 1));
        }
        if (r + 1 < R) {
          const int y = ys[(size_t)r + 1];
          const int x0 = xs[(size_t)c], x1 = xs[(size_t)c + 1];
          const int need = std::max(3, static_cast<int>((x1 - x0) * 0.6));
          bool line = false;
          for (int yy = std::max(0, y - 1); yy <= std::min(h - 1, y + 1) && !line; ++yy) {
            const uchar* p = hMask.ptr<uchar>(yy);
            int count = 0;
            for (int x = x0; x < x1; ++x) count += p[x] ? 1 : 0;
            line = count >= need;
          }
          if (!line) dsu.unite(r * C + c, (r + 1) * C + c);
        }
      }
    }

    std::vector<wired_detail::CellRegion> regs((size_t)(R * C));
    std::vector<char> hasReg((size_t)(R * C), 0);
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        const int root = dsu.find(r * C + c);
        auto& rg = regs[(size_t)root];
        if (!hasReg[(size_t)root]) {
          rg = {r, c, r, c, 1};
          hasReg[(size_t)root] = 1;
        } else {
          rg.r0 = std::min(rg.r0, r);
          rg.c0 = std::min(rg.c0, c);
          rg.r1 = std::max(rg.r1, r);
          rg.c1 = std::max(rg.c1, c);
          ++rg.count;
        }
      }
    }

    std::vector<wired_detail::CellRegion> valid;
    for (int i = 0; i < R * C; ++i) {
      if (!hasReg[(size_t)i]) continue;
      const auto& rg = regs[(size_t)i];
      if (rg.count != (rg.r1 - rg.r0 + 1) * (rg.c1 - rg.c0 + 1)) return {};
      valid.push_back(rg);
    }
    std::sort(valid.begin(), valid.end(), [](const wired_detail::CellRegion& a,
                                             const wired_detail::CellRegion& b) {
      if (a.r0 != b.r0) return a.r0 < b.r0;
      return a.c0 < b.c0;
    });

    std::vector<mineru::Poly4x2> polys;
    polys.reserve(valid.size());
    const double invScale = workScale < 1.0 ? (1.0 / workScale) : 1.0;
    for (const auto& rg : valid) {
      const double x0 = std::clamp(static_cast<double>(xs[(size_t)rg.c0]) * invScale, 0.0,
                                   static_cast<double>(bgrIn.cols - 1));
      const double y0 = std::clamp(static_cast<double>(ys[(size_t)rg.r0]) * invScale, 0.0,
                                   static_cast<double>(bgrIn.rows - 1));
      const double x1 = std::clamp(static_cast<double>(xs[(size_t)rg.c1 + 1]) * invScale, 0.0,
                                   static_cast<double>(bgrIn.cols - 1));
      const double y1 = std::clamp(static_cast<double>(ys[(size_t)rg.r1 + 1]) * invScale, 0.0,
                                   static_cast<double>(bgrIn.rows - 1));
      polys.push_back({{{x0, y0}, {x0, y1}, {x1, y1}, {x1, y0}}});
    }
    return polys;
  };

  if (sensitivity == GridSensitivity::Standard) return tryTier(wired_detail::MaskTier::Standard);
  if (sensitivity == GridSensitivity::Adaptive) return tryTier(wired_detail::MaskTier::Adaptive);
  if (sensitivity == GridSensitivity::High) return tryTier(wired_detail::MaskTier::High);

  auto p = tryTier(wired_detail::MaskTier::Standard);
  if (p.size() >= 4) return p;
  p = tryTier(wired_detail::MaskTier::Adaptive);
  if (p.size() >= 4) return p;
  return tryTier(wired_detail::MaskTier::High);
}

// Ink-verified OCR-to-cell matching: prevents DBNet unclip overhangs from chopping edge
// glyphs across cell borders and filters tiny low-confidence no-ink boxes.
inline std::map<int, std::vector<mineru::OcrItem>> matchOcrCellWithInk(
    const std::vector<mineru::OcrItem>& dtRecBoxes,
    const std::vector<mineru::Poly4x2>& cwPolygons, const cv::Mat& bgr) {
  std::map<int, std::vector<mineru::OcrItem>> matched;
  if (dtRecBoxes.empty() || cwPolygons.empty()) return matched;

  cv::Mat gray;
  if (!bgr.empty()) {
    if (bgr.channels() == 3)
      cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    else if (bgr.channels() == 4)
      cv::cvtColor(bgr, gray, cv::COLOR_BGRA2GRAY);
    else
      gray = bgr;
  }
  auto segmentHasTextInk = [&](const mineru::Rect4& ocrBox,
                               const mineru::Rect4& cellBox) -> bool {
    if (gray.empty()) return true;
    const int x1 = std::clamp(
        static_cast<int>(std::ceil(std::max(ocrBox[0], cellBox[0] + 2.0))), 0, gray.cols);
    const int x2 = std::clamp(
        static_cast<int>(std::floor(std::min(ocrBox[2], cellBox[2] - 2.0))), 0, gray.cols);
    const int y1 = std::clamp(
        static_cast<int>(std::ceil(std::max(ocrBox[1], cellBox[1] + 1.0))), 0, gray.rows);
    const int y2 = std::clamp(
        static_cast<int>(std::floor(std::min(ocrBox[3], cellBox[3] - 1.0))), 0, gray.rows);
    if (x2 - x1 < 3 || y2 - y1 < 3) return false;
    const cv::Mat patch = gray(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    double minV = 0.0, maxV = 0.0;
    cv::minMaxLoc(patch, &minV, &maxV);
    if (maxV - minV < 38.0) return false;
    const double midV = (minV + maxV) * 0.5;
    const double meanV = cv::mean(patch)[0];
    cv::Mat inkMask;
    if (meanV >= midV)
      cv::compare(patch, midV - 8.0, inkMask, cv::CMP_LT);
    else
      cv::compare(patch, midV + 8.0, inkMask, cv::CMP_GT);
    return cv::countNonZero(inkMask) >= 4;
  };

  std::vector<mineru::Rect4> predBoxes;
  predBoxes.reserve(cwPolygons.size());
  for (const auto& p : cwPolygons) predBoxes.push_back(quadToRect02(p));

  const size_t nCells = predBoxes.size();
  for (const auto& gtBox : dtRecBoxes) {
    const mineru::Rect4 ocrBox = quadToRect02(gtBox.quad);
    const double ocrW = ocrBox[2] - ocrBox[0];
    const double ocrH = ocrBox[3] - ocrBox[1];
    const double ocrArea = ocrW * ocrH;

    std::vector<double> coverage(nCells, 0.0);
    std::vector<double> iou(nCells, 0.0);
    std::vector<double> interW(nCells, 0.0);
    std::vector<int> projectionIndices;
    std::vector<int> matchedIndices;

    for (size_t ci = 0; ci < nCells; ++ci) {
      const mineru::Rect4& pb = predBoxes[ci];
      if (ocrBox[2] < pb[0] || ocrBox[0] > pb[2] || ocrBox[3] < pb[1] || ocrBox[1] > pb[3])
        continue;
      const double ix1 = std::max(ocrBox[0], pb[0]);
      const double iy1 = std::max(ocrBox[1], pb[1]);
      const double ix2 = std::min(ocrBox[2], pb[2]);
      const double iy2 = std::min(ocrBox[3], pb[3]);
      const double iw = std::max(0.0, ix2 - ix1);
      const double ih = std::max(0.0, iy2 - iy1);
      const double iArea = iw * ih;
      const double predArea = (pb[2] - pb[0]) * (pb[3] - pb[1]);
      const double uArea = ocrArea + predArea - iArea;

      interW[ci] = iw;
      const double outsideRatio = ocrArea > 0.0 ? (ocrArea - iArea) / ocrArea : 0.0;
      iou[ci] = (uArea != 0.0) ? (iArea / uArea) : 1.0;
      coverage[ci] = ocrArea > 0.0 ? (iArea / ocrArea) : 0.0;
      if (outsideRatio < 0.6 || iou[ci] > 0.8) matchedIndices.push_back(static_cast<int>(ci));

      const double projYRatio = ocrH > 0.0 ? (ih / ocrH) : 0.0;
      if (projYRatio >= 0.6 && iw > 0.0) projectionIndices.push_back(static_cast<int>(ci));
    }

    if (projectionIndices.size() > 1) {
      const double minSegW = minProjectionSegmentWidth(gtBox.text, ocrBox);
      std::vector<int> filteredProj;
      for (int idx : projectionIndices) {
        if (interW[(size_t)idx] >= minSegW && segmentHasTextInk(ocrBox, predBoxes[(size_t)idx]))
          filteredProj.push_back(idx);
      }
      auto splitRes = splitCrossCellOcrResult(gtBox, ocrBox, predBoxes, filteredProj);
      if (!splitRes.empty()) {
        for (auto& kv : splitRes) matched[kv.first].push_back(std::move(kv.second));
        continue;
      }
    }

    if (matchedIndices.empty()) continue;

    const int bestIdx = selectClearBestCell(matchedIndices, coverage, iou, ocrBox, predBoxes);
    if (bestIdx >= 0) {
      if (gtBox.score < 0.65 && ocrW <= 12.0 && ocrH <= 12.0 &&
          !segmentHasTextInk(ocrBox, predBoxes[(size_t)bestIdx])) {
        continue;
      }
      matched[bestIdx].push_back(gtBox);
      continue;
    }

    std::vector<int> inkMatched;
    for (int idx : matchedIndices) {
      if (segmentHasTextInk(ocrBox, predBoxes[(size_t)idx])) inkMatched.push_back(idx);
    }
    auto splitRes = splitCrossCellOcrResult(gtBox, ocrBox, predBoxes, inkMatched);
    if (!splitRes.empty()) {
      for (auto& kv : splitRes) matched[kv.first].push_back(std::move(kv.second));
      continue;
    }
  }
  return matched;
}

// Re-recognizes empty (or empty-text) cells with tight-cropping around compact interior ink
// so tiny single-char glyphs (such as lone "/" or "-") are not shrunk away before CTC rec.
inline void fillBlankRecTight(const cv::Mat& bgr,
                              const std::vector<mineru::Poly4x2>& cwPolygons,
                              std::map<int, std::vector<mineru::OcrItem>>& cellBoxMap,
                              const mineru::BlankCellRecFn& recFn) {
  if (!recFn || bgr.empty()) return;
  std::vector<cv::Mat> crops;
  std::vector<int> cellIndices;

  for (size_t i = 0; i < cwPolygons.size(); ++i) {
    auto it = cellBoxMap.find(static_cast<int>(i));
    if (it != cellBoxMap.end()) {
      bool hasText = false;
      for (const auto& existing : it->second) {
        if (!trimSpaces(existing.text).empty()) {
          hasText = true;
          break;
        }
      }
      if (hasText) continue;
    }
    const auto& box = cwPolygons[i];
    const int x1 = static_cast<int>(box[0][0]) + 1;
    const int y1 = static_cast<int>(box[0][1]) + 1;
    const int x2 = static_cast<int>(box[2][0]) - 1;
    const int y2 = static_cast<int>(box[2][1]) - 1;
    if (x1 >= x2 || y1 >= y2 || x1 < 0 || y1 < 0 || x2 > bgr.cols || y2 > bgr.rows) continue;
    const double w = static_cast<double>(x2 - x1);
    const double h = static_cast<double>(y2 - y1);
    if (w / h > 20.0 || h / w > 20.0) continue;
    cv::Mat crop = bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    if (calculateContrastBgr(crop) <= 0.17) {
      mineru::OcrItem emptyItem;
      emptyItem.quad = box;
      emptyItem.rect = quadToRect02(box);
      emptyItem.score = 0.1;
      cellBoxMap[static_cast<int>(i)].push_back(std::move(emptyItem));
      continue;
    }
    cv::Mat recCrop = crop;
    if (crop.rows > 26 && crop.cols > 12) {
      cv::Mat gray;
      if (crop.channels() == 3)
        cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);
      else if (crop.channels() == 4)
        cv::cvtColor(crop, gray, cv::COLOR_BGRA2GRAY);
      else
        gray = crop;
      const int marginX = std::min(3, crop.cols / 6);
      const int marginY = std::min(3, crop.rows / 6);
      int hist[256] = {};
      int bgTotal = 0;
      for (int r = marginY; r < crop.rows - marginY; ++r) {
        const uchar* gp = gray.ptr<uchar>(r);
        for (int c = marginX; c < crop.cols - marginX; ++c) {
          ++hist[gp[c]];
          ++bgTotal;
        }
      }
      int bgVal = 255;
      if (bgTotal > 0) {
        int acc = 0;
        const int target = (bgTotal * 3) / 4;
        for (int v = 0; v < 256; ++v) {
          acc += hist[v];
          if (acc >= target) {
            bgVal = v;
            break;
          }
        }
      }
      int ix0 = crop.cols, iy0 = crop.rows, ix1 = -1, iy1 = -1, inkCnt = 0;
      for (int r = marginY; r < crop.rows - marginY; ++r) {
        const uchar* gp = gray.ptr<uchar>(r);
        for (int c = marginX; c < crop.cols - marginX; ++c) {
          if (bgVal - static_cast<int>(gp[c]) >= 42) {
            ix0 = std::min(ix0, c);
            iy0 = std::min(iy0, r);
            ix1 = std::max(ix1, c);
            iy1 = std::max(iy1, r);
            ++inkCnt;
          }
        }
      }
      if (inkCnt >= 4 && ix1 >= ix0 && iy1 >= iy0) {
        const int inkW = ix1 - ix0 + 1;
        const int inkH = iy1 - iy0 + 1;
        if (inkH >= 4 && inkW >= 2 && (inkH * 10 < crop.rows * 7)) {
          const int padY = std::clamp(inkH / 3, 4, 10);
          const int padX = std::clamp(std::max(inkH / 2, 6), 6, 16);
          const int cx0 = std::max(0, ix0 - padX);
          const int cy0 = std::max(0, iy0 - padY);
          const int cx1 = std::min(crop.cols, ix1 + 1 + padX);
          const int cy1 = std::min(crop.rows, iy1 + 1 + padY);
          if (cx1 > cx0 && cy1 > cy0) {
            recCrop = crop(cv::Rect(cx0, cy0, cx1 - cx0, cy1 - cy0));
          }
        }
      }
    }
    crops.push_back(recCrop.clone());
    cellIndices.push_back(static_cast<int>(i));
  }

  if (crops.empty()) return;
  const auto recResults = recFn(crops);
  if (recResults.size() != crops.size()) return;
  for (size_t j = 0; j < cellIndices.size(); ++j) {
    const int ci = cellIndices[j];
    const auto& box = cwPolygons[(size_t)ci];
    mineru::OcrItem item;
    item.quad = box;
    item.rect = quadToRect02(box);
    if (shouldDropBlankCellRecResult(recResults[j].first, recResults[j].second)) {
      item.text.clear();
      item.score = 0.1;
    } else {
      item.text = mineru::escapeHtml(recResults[j].first);
      item.score = recResults[j].second;
    }
    if (!item.text.empty()) {
      cellBoxMap[ci].clear();
      cellBoxMap[ci].push_back(std::move(item));
    } else if (cellBoxMap[ci].empty()) {
      cellBoxMap[ci].push_back(std::move(item));
    }
  }
}

}  // namespace detail

// Full SelfDeveloped wired-table recovery (isolated from MinerU).
inline mineru::WiredTableOutput runWiredTableRecovery(
    const cv::Mat& bgr, const std::vector<mineru::OcrItem>& ocrItems, bool colorRules,
    GridSensitivity sensitivity, const mineru::BlankCellRecFn& recFn = nullptr) {
  mineru::WiredTableOutput out;
  auto polygons = detail::extractCellPolygons(bgr, colorRules, sensitivity);
  if (polygons.empty()) return out;

  out.logicPoints = mineru::recoverTableLogicPoints(polygons, 10.0, 15.0);
  for (auto& poly : polygons) std::swap(poly[1], poly[3]);

  auto cellBoxMap = detail::matchOcrCellWithInk(ocrItems, polygons, bgr);
  detail::fillBlankRecTight(bgr, polygons, cellBoxMap, recFn);

  std::map<int, std::vector<std::string>> cellTextMap;
  for (size_t i = 0; i < polygons.size(); ++i) {
    auto it = cellBoxMap.find(static_cast<int>(i));
    if (it == cellBoxMap.end() || it->second.empty()) continue;
    std::vector<mineru::Rect4> rects;
    std::vector<mineru::OcrFragment> frags;
    for (const auto& item : it->second) {
      if (item.text.empty()) continue;
      mineru::Rect4 r = detail::quadToRect02(item.quad);
      rects.push_back(r);
      frags.push_back({r, item.text});
    }
    if (frags.empty()) continue;
    const auto sortedIdx = mineru::sortedOcrBoxes(rects, 0.3);
    std::vector<mineru::OcrFragment> ordered;
    ordered.reserve(sortedIdx.size());
    for (int k : sortedIdx) ordered.push_back(std::move(frags[(size_t)k]));
    const auto rows = mineru::gatherOcrListByRow(std::move(ordered), 0.3, false);
    std::vector<std::string> lines;
    lines.reserve(rows.size());
    for (const auto& row : rows) lines.push_back(row.text);
    cellTextMap[static_cast<int>(i)] = std::move(lines);
  }

  // Preserve full-width title line(s) sitting cleanly above the top horizontal rule.
  if (!polygons.empty() && !out.logicPoints.empty()) {
    double tableX0 = 1e18, tableY0 = 1e18, tableX1 = -1e18, tableY1 = -1e18;
    int maxCol = 0;
    for (size_t i = 0; i < polygons.size(); ++i) {
      for (int k = 0; k < 4; ++k) {
        tableX0 = std::min(tableX0, polygons[i][k][0]);
        tableY0 = std::min(tableY0, polygons[i][k][1]);
        tableX1 = std::max(tableX1, polygons[i][k][0]);
        tableY1 = std::max(tableY1, polygons[i][k][1]);
      }
      maxCol = std::max(maxCol, out.logicPoints[i].colEnd);
    }
    const double maxAboveGap = std::max(80.0, (tableY1 - tableY0) * 0.25);
    std::vector<mineru::Rect4> titleRects;
    std::vector<mineru::OcrFragment> titleFrags;
    for (const auto& item : ocrItems) {
      if (item.text.empty()) continue;
      const mineru::Rect4 r = detail::quadToRect02(item.quad);
      const double cx = 0.5 * (r[0] + r[2]);
      const double cy = 0.5 * (r[1] + r[3]);
      if (cy < tableY0 - 2.0 && r[3] <= tableY0 + 6.0 && (tableY0 - cy) <= maxAboveGap &&
          cx >= tableX0 - 20.0 && cx <= tableX1 + 20.0) {
        titleRects.push_back(r);
        titleFrags.push_back({r, item.text});
      }
    }
    if (!titleFrags.empty()) {
      const auto sortedIdx = mineru::sortedOcrBoxes(titleRects, 0.3);
      std::vector<mineru::OcrFragment> ordered;
      ordered.reserve(sortedIdx.size());
      for (int k : sortedIdx) ordered.push_back(std::move(titleFrags[(size_t)k]));
      const auto titleRows = mineru::gatherOcrListByRow(std::move(ordered), 0.3, false);
      const int nTitle = static_cast<int>(titleRows.size());
      if (nTitle > 0) {
        std::vector<mineru::Poly4x2> newPolys;
        std::vector<mineru::LogicPoint> newLogic;
        std::map<int, std::vector<std::string>> newTextMap;
        newPolys.reserve(polygons.size() + (size_t)nTitle);
        newLogic.reserve(out.logicPoints.size() + (size_t)nTitle);
        for (int r = 0; r < nTitle; ++r) {
          const mineru::Rect4& tr = titleRows[(size_t)r].box;
          mineru::Poly4x2 tp;
          tp[0] = {tableX0, tr[1]};
          tp[1] = {tableX1, tr[1]};
          tp[2] = {tableX1, tr[3]};
          tp[3] = {tableX0, tr[3]};
          newPolys.push_back(tp);
          newLogic.push_back({r, r, 0, maxCol});
          newTextMap[r] = {titleRows[(size_t)r].text};
        }
        for (size_t i = 0; i < polygons.size(); ++i) {
          newPolys.push_back(polygons[i]);
          mineru::LogicPoint lp = out.logicPoints[i];
          lp.rowStart += nTitle;
          lp.rowEnd += nTitle;
          newLogic.push_back(lp);
          auto it = cellTextMap.find(static_cast<int>(i));
          if (it != cellTextMap.end()) {
            newTextMap[static_cast<int>(i) + nTitle] = std::move(it->second);
          }
        }
        polygons = std::move(newPolys);
        out.logicPoints = std::move(newLogic);
        cellTextMap = std::move(newTextMap);
      }
    }
  }

  out.predHtml = mineru::plotHtmlTable(out.logicPoints, cellTextMap, polygons);
  out.cellPolygons = std::move(polygons);
  return out;
}

}  // namespace self_wired
}  // namespace tr
