#pragma once
// Interactive, non-destructive image cleanup for Snap2Excel-PP.
//
// Performance & UX architecture:
// - CleanupPrecompCache precomputes local paper background, gray, CIE Lab, and text/grid
//   protection mask once per image/rotation (downscaled to <=1280px for interactive preview),
//   making slider drags, eyedropper picks, and brush edits run in <10 ms (60+ FPS).
// - High-chroma seals (red/blue/purple) use most-transparent channel recovery so dark text
//   underneath translucent stamps is preserved cleanly.
// - Supports 3 normalized brush kinds: Erase (paint paper bg), Scope (restrict color/stamp
//   removal to painted region), and Protect (restore original pixels unconditionally).
// - autoDetectInterference() inspects the precomputed cache in ~5 ms to suggest/apply
//   one-click smart cleanup (red stamp / blue stamp / light gray watermark).
#include <opencv2/core.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace tr {

enum class CleanupStrokeKind {
  Erase = 0,    // cover annotations/logos/noise with local paper background
  Scope = 1,    // restrict color/stamp/watermark cleanup to painted area
  Protect = 2,  // protect region from all cleanup (restore original pixels)
  SmartErase = 3,  // smart brush: auto-classifies red stamp / colored stamp / watermark / smudge under stroke
};

enum class SmartStrokeType {
  Auto = 0,
  RedStamp = 1,
  ColorSample = 2,
  Watermark = 3,
  HardErase = 4,
};

struct ColorSample {
  float normX = 0.0f;  // sampled position in rotated image normalized [0, 1] (-1 for auto)
  float normY = 0.0f;
  uint8_t b = 200;
  uint8_t g = 200;
  uint8_t r = 200;
  float labL = 200.0f;  // OpenCV 8-bit Lab: L in [0,255], a/b in [0,255] (128 neutral)
  float labA = 128.0f;
  float labB = 128.0f;
  float chroma = 0.0f;  // hypot(labA - 128, labB - 128)
  int bestChannel = 2;  // BGR channel with highest reflectance (R=2 red, B=0 blue, G=1 green)

  bool operator==(const ColorSample& o) const {
    return std::fabs(normX - o.normX) < 1e-4f && std::fabs(normY - o.normY) < 1e-4f &&
           b == o.b && g == o.g && r == o.r;
  }
  bool operator!=(const ColorSample& o) const { return !(*this == o); }
};

struct CleanupStroke {
  std::vector<cv::Point2f> pts;  // normalized [0, 1] coordinates in rotated image
  float radiusNorm = 0.020f;     // radius relative to min(width, height)
  CleanupStrokeKind kind = CleanupStrokeKind::Erase;
  SmartStrokeType smartType = SmartStrokeType::Auto;
  ColorSample smartSample;

  bool operator==(const CleanupStroke& o) const {
    if (kind != o.kind || smartType != o.smartType || smartSample != o.smartSample ||
        std::fabs(radiusNorm - o.radiusNorm) > 1e-5f || pts.size() != o.pts.size())
      return false;
    for (size_t i = 0; i < pts.size(); ++i) {
      if (std::fabs(pts[i].x - o.pts[i].x) > 1e-4f ||
          std::fabs(pts[i].y - o.pts[i].y) > 1e-4f)
        return false;
    }
    return true;
  }
  bool operator!=(const CleanupStroke& o) const { return !(*this == o); }
};

struct ImageCleanupConfig {
  std::vector<ColorSample> colorSamples;
  std::vector<CleanupStroke> strokes;
  bool autoWatermark = false;
  bool autoRedStamp = false;
  float tolerance = 34.0f;  // 10..80 (Lab distance / cleanup strength)
  bool protectText = true;
  bool hasCrop = false;
  float cropX0 = 0.0f;
  float cropY0 = 0.0f;
  float cropX1 = 1.0f;
  float cropY1 = 1.0f;
  int rotateQuarter = 0;  // 0, 1 (90 CW), 2 (180), 3 (270 CW)
  bool applyToAllPdfPages = false;
  int targetPdfPage = -1;  // 0-based page edited in GUI (-1 = N/A or all)

  bool hasStrokesOfKind(CleanupStrokeKind k) const {
    for (const auto& s : strokes) {
      if (s.kind == k && !s.pts.empty()) return true;
    }
    return false;
  }
  bool hasScopeStrokes() const { return hasStrokesOfKind(CleanupStrokeKind::Scope); }
  bool hasEraseStrokes() const { return hasStrokesOfKind(CleanupStrokeKind::Erase); }
  bool hasProtectStrokes() const { return hasStrokesOfKind(CleanupStrokeKind::Protect); }
  bool hasSmartEraseStrokes() const { return hasStrokesOfKind(CleanupStrokeKind::SmartErase); }

  bool hasValidCrop() const {
    return hasCrop && (cropX1 - cropX0) >= 0.02f && (cropY1 - cropY0) >= 0.02f &&
           !(cropX0 <= 0.002f && cropY0 <= 0.002f && cropX1 >= 0.998f && cropY1 >= 0.998f);
  }

  bool isActive() const {
    return !colorSamples.empty() || hasEraseStrokes() || hasSmartEraseStrokes() || autoWatermark ||
           autoRedStamp || hasValidCrop() || (rotateQuarter % 4) != 0;
  }

  bool operator==(const ImageCleanupConfig& o) const {
    return colorSamples == o.colorSamples && strokes == o.strokes &&
           autoWatermark == o.autoWatermark && autoRedStamp == o.autoRedStamp &&
           std::fabs(tolerance - o.tolerance) < 1e-3f && protectText == o.protectText &&
           hasCrop == o.hasCrop && std::fabs(cropX0 - o.cropX0) < 1e-4f &&
           std::fabs(cropY0 - o.cropY0) < 1e-4f && std::fabs(cropX1 - o.cropX1) < 1e-4f &&
           std::fabs(cropY1 - o.cropY1) < 1e-4f && (rotateQuarter % 4) == (o.rotateQuarter % 4) &&
           applyToAllPdfPages == o.applyToAllPdfPages && targetPdfPage == o.targetPdfPage;
  }
  bool operator!=(const ImageCleanupConfig& o) const { return !(*this == o); }
};

// Precomputed per-image buffers for sub-10ms interactive preview updates.
struct CleanupPrecompCache {
  int rotateQuarter = -1;
  int maxLongEdge = 0;
  cv::Mat workBgr;
  cv::Mat bg;
  cv::Mat gray;
  cv::Mat lab;
  cv::Mat guard;
  cv::Mat redBorderGuard;  // straight horizontal/vertical red lines (e.g. VAT invoice frames)
  mutable bool periodicWmTried = false;
  mutable bool periodicWmOk = false;
  mutable bool nonPeriodicWmOk = false;
  mutable cv::Mat periodicWmCleaned;
  mutable bool stampDetectTried = false;
  mutable bool stampFoundRed = false;
  mutable bool stampFoundBlue = false;
  mutable ColorSample stampBlueSample;
  mutable cv::Mat autoRedStampMask;
  mutable cv::Mat autoBlueStampMask;

  bool valid() const {
    return !workBgr.empty() && !bg.empty() && !gray.empty() && !lab.empty() && !guard.empty();
  }
  void clear() {
    rotateQuarter = -1;
    maxLongEdge = 0;
    workBgr.release();
    bg.release();
    gray.release();
    lab.release();
    guard.release();
    redBorderGuard.release();
    periodicWmTried = false;
    periodicWmOk = false;
    nonPeriodicWmOk = false;
    periodicWmCleaned.release();
    stampDetectTried = false;
    stampFoundRed = false;
    stampFoundBlue = false;
    autoRedStampMask.release();
    autoBlueStampMask.release();
  }
};

struct SmartCleanupSuggestion {
  bool foundRedStamp = false;
  bool foundBlueStamp = false;
  bool foundWatermark = false;
  ColorSample blueStampSample;
  std::wstring summaryZh;
  bool any() const { return foundRedStamp || foundBlueStamp || foundWatermark; }
};

namespace editor_detail {

inline cv::Mat applyQuarterRotation(const cv::Mat& src, int quarter) {
  const int q = ((quarter % 4) + 4) % 4;
  if (q == 0 || src.empty()) return src;
  cv::Mat dst;
  if (q == 1)
    cv::rotate(src, dst, cv::ROTATE_90_CLOCKWISE);
  else if (q == 2)
    cv::rotate(src, dst, cv::ROTATE_180);
  else
    cv::rotate(src, dst, cv::ROTATE_90_COUNTERCLOCKWISE);
  return dst;
}

inline cv::Mat estimateLocalPaperBg(const cv::Mat& bgr) {
  const int h = bgr.rows, w = bgr.cols;
  const int64_t px = (int64_t)h * (int64_t)w;
  double scale = (px > 360000) ? std::sqrt(360000.0 / (double)px) : 1.0;
  const int minEdge = std::min(h, w);
  if (minEdge >= 320 && minEdge * scale < 320.0) {
    scale = 320.0 / (double)minEdge;
  }
  if (std::max(h, w) * scale > 2048.0) {
    scale = 2048.0 / (double)std::max(h, w);
  }
  cv::Mat scaled;
  if (scale < 1.0) {
    cv::resize(bgr, scaled,
               cv::Size(std::max(1, (int)std::lround(w * scale)),
                        std::max(1, (int)std::lround(h * scale))),
               0, 0, cv::INTER_AREA);
  } else {
    scaled = bgr;
  }
  const int k = std::clamp(((std::min(scaled.rows, scaled.cols) / 4) | 1), 15, 55);
  cv::Mat dilated, blurred, bg;
  cv::dilate(scaled, dilated,
             cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k)));
  cv::GaussianBlur(dilated, blurred, cv::Size(15, 15), 0);
  if (scale < 1.0) {
    cv::resize(blurred, bg, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
  } else {
    bg = blurred;
  }
  return bg;
}

inline cv::Mat rasterizeStrokesMask(const std::vector<CleanupStroke>& strokes,
                                    CleanupStrokeKind kind, int w, int h) {
  cv::Mat mask = cv::Mat::zeros(h, w, CV_8U);
  const float minDim = (float)std::min(w, h);
  for (const auto& st : strokes) {
    if (st.kind != kind || st.pts.empty()) continue;
    const int radius = std::max(2, (int)std::lround(st.radiusNorm * minDim));
    if (st.pts.size() == 1) {
      const cv::Point p((int)std::lround(st.pts[0].x * (float)(w - 1)),
                        (int)std::lround(st.pts[0].y * (float)(h - 1)));
      cv::circle(mask, p, radius, cv::Scalar(255), cv::FILLED, cv::LINE_AA);
    } else {
      for (size_t i = 1; i < st.pts.size(); ++i) {
        const cv::Point p0((int)std::lround(st.pts[i - 1].x * (float)(w - 1)),
                           (int)std::lround(st.pts[i - 1].y * (float)(h - 1)));
        const cv::Point p1((int)std::lround(st.pts[i].x * (float)(w - 1)),
                           (int)std::lround(st.pts[i].y * (float)(h - 1)));
        cv::line(mask, p0, p1, cv::Scalar(255), radius * 2, cv::LINE_AA);
      }
    }
  }
  return mask;
}

// Builds a protection mask for dark text strokes and thin horizontal/vertical table rules.
inline cv::Mat buildTextAndGridGuard(const cv::Mat& bgr, const cv::Mat& gray) {
  const int h = bgr.rows, w = bgr.cols;
  cv::Mat guard = cv::Mat::zeros(h, w, CV_8U);

  for (int y = 0; y < h; ++y) {
    const uchar* p = bgr.ptr<uchar>(y);
    const uchar* gRow = gray.ptr<uchar>(y);
    uchar* dst = guard.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      const int b = p[3 * x];
      const int g = p[3 * x + 1];
      const int r = p[3 * x + 2];
      const int spread = std::max({r, g, b}) - std::min({r, g, b});
      if (gRow[x] < 95 && spread < 48) {
        dst[x] = 255;
      }
    }
  }

  // Subtract thick blobs (>= 7x7) first so large gray watermarks are never mistaken for rules.
  cv::Mat invGray = 255 - gray;
  cv::Mat lineBin;
  cv::threshold(invGray, lineBin, 18, 255, cv::THRESH_BINARY);
  cv::Mat thickBlobs, thinOnly, thinDil;
  cv::morphologyEx(lineBin, thickBlobs, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
  cv::subtract(lineBin, thickBlobs, thinOnly);
  // Dilate 3x3 before long H/V rule opening so slightly skewed (1..2.5 deg) scanned table rules
  // are still recognized, then intersect back with thinOnly to keep exact 1-2px rule thickness.
  cv::dilate(thinOnly, thinDil, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

  const int hk = std::clamp(w / 16, 28, 120);
  const int vk = std::clamp(h / 16, 26, 110);
  cv::Mat hLines, vLines, closeH5, closeV5, localVDiff, localHDiff, localVBin, localHBin, crispH, crispV;
  cv::morphologyEx(thinDil, hLines, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
  cv::morphologyEx(thinDil, vLines, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
  cv::bitwise_and(hLines, thinOnly, hLines);
  cv::bitwise_and(vLines, thinOnly, vLines);
  // 1D local morphological contrast catches 1-2px sub-header cell dividers even inside shaded
  // header rows (e.g. gray=215 divider inside a gray=233 header cell).
  cv::morphologyEx(gray, closeH5, cv::MORPH_CLOSE,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 1)));
  cv::morphologyEx(gray, closeV5, cv::MORPH_CLOSE,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 5)));
  cv::subtract(closeH5, gray, localVDiff);
  cv::subtract(closeV5, gray, localHDiff);
  cv::threshold(localVDiff, localVBin, 9, 255, cv::THRESH_BINARY);
  cv::threshold(localHDiff, localHBin, 9, 255, cv::THRESH_BINARY);
  cv::morphologyEx(localVBin, crispV, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 16)));
  cv::morphologyEx(localHBin, crispH, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(16, 1)));
  cv::bitwise_or(guard, hLines, guard);
  cv::bitwise_or(guard, vLines, guard);
  cv::bitwise_or(guard, crispH, guard);
  cv::bitwise_or(guard, crispV, guard);
  return guard;
}

inline cv::Mat buildRedBorderGuard(const cv::Mat& bgr) {
  const int h = bgr.rows, w = bgr.cols;
  cv::Mat redMask = cv::Mat::zeros(h, w, CV_8U);
  int count = 0;
  for (int y = 0; y < h; ++y) {
    const uchar* p = bgr.ptr<uchar>(y);
    uchar* dst = redMask.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      const int b = p[3 * x];
      const int g = p[3 * x + 1];
      const int r = p[3 * x + 2];
      if (r >= 110 && (r - std::max(g, b)) >= 28) {
        dst[x] = 255;
        ++count;
      }
    }
  }
  if (count < 100) return cv::Mat();
  const int hk = std::clamp(w / 10, 36, 160);
  const int vk = std::clamp(h / 8, 36, 160);
  cv::Mat rH, rV, borders;
  cv::morphologyEx(redMask, rH, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
  cv::morphologyEx(redMask, rV, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
  cv::bitwise_or(rH, rV, borders);
  if (cv::countNonZero(borders) == 0) return cv::Mat();
  cv::dilate(borders, borders, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
  return borders;
}

inline ColorSample makeColorSampleFromBgr(uint8_t b, uint8_t g, uint8_t r, float nx, float ny) {
  ColorSample out;
  out.normX = nx;
  out.normY = ny;
  out.b = b;
  out.g = g;
  out.r = r;
  cv::Mat patch(1, 1, CV_8UC3, cv::Scalar(b, g, r));
  cv::Mat lab;
  cv::cvtColor(patch, lab, cv::COLOR_BGR2Lab);
  const cv::Vec3b lv = lab.at<cv::Vec3b>(0, 0);
  out.labL = (float)lv[0];
  out.labA = (float)lv[1];
  out.labB = (float)lv[2];
  out.chroma = std::hypot(out.labA - 128.0f, out.labB - 128.0f);
  if (r >= g && r >= b)
    out.bestChannel = 2;
  else if (b >= g && b >= r)
    out.bestChannel = 0;
  else
    out.bestChannel = 1;
  return out;
}

inline bool isDarkBackgroundTable(const cv::Mat& gray) {
  if (gray.empty()) return false;
  const int h = gray.rows, w = gray.cols;
  const int stepY = std::max(1, h / 96);
  const int stepX = std::max(1, w / 96);
  std::vector<uchar> samples;
  samples.reserve(96 * 96);
  int bright = 0;
  for (int y = 0; y < h; y += stepY) {
    const uchar* gp = gray.ptr<uchar>(y);
    for (int x = 0; x < w; x += stepX) {
      samples.push_back(gp[x]);
      if (gp[x] > 150) ++bright;
    }
  }
  if (samples.empty()) return false;
  const size_t mid = samples.size() / 2;
  std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)mid, samples.end());
  const double brightFrac = (double)bright / (double)samples.size();
  return samples[mid] < 105 && brightFrac < 0.38;
}

inline double estimateBodyGlyphHeight(const cv::Mat& bgr, const cv::Mat& gray) {
  const int h = bgr.rows, w = bgr.cols;
  cv::Mat dark = cv::Mat::zeros(h, w, CV_8U);
  for (int y = 0; y < h; ++y) {
    const uchar* p = bgr.ptr<uchar>(y);
    const uchar* gp = gray.ptr<uchar>(y);
    uchar* dp = dark.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      if (gp[x] < 105) {
        const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
        if (std::max({b, g, r}) - std::min({b, g, r}) < 52) dp[x] = 255;
      }
    }
  }
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(dark, labels, stats, centroids, 8, CV_32S);
  std::vector<int> heights;
  heights.reserve(512);
  for (int i = 1; i < n; ++i) {
    const int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
    const int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
    const int area = stats.at<int>(i, cv::CC_STAT_AREA);
    if (area >= 16 && bh >= 6 && bh < 160 && bw < 260) heights.push_back(bh);
  }
  if (heights.size() < 16) return std::clamp((double)std::min(h, w) / 48.0, 11.0, 26.0);
  const size_t mid = heights.size() / 2;
  std::nth_element(heights.begin(), heights.begin() + (std::ptrdiff_t)mid, heights.end());
  return std::clamp((double)heights[mid], 10.0, 34.0);
}

// 1D horizontal row-preserving background interpolation across masked interference & dark ink.
// Bridges arbitrarily wide seals/logos/watermarks while preventing any vertical bleed across
// zebra-striped table rows or colored header bands.
inline cv::Mat interpolateMaskedRowBg(const cv::Mat& srcBgr, const cv::Mat& gray,
                                      const cv::Mat& excludeMask, const cv::Rect& bounds) {
  const int w = srcBgr.cols;
  cv::Mat out(bounds.height, bounds.width, CV_8UC3);
  std::vector<uint8_t> blocked((size_t)w, 0);
  std::vector<uint8_t> blockedDil((size_t)w, 0);

  for (int ry = 0; ry < bounds.height; ++ry) {
    const int y = bounds.y + ry;
    const uchar* sp = srcBgr.ptr<uchar>(y);
    const uchar* gp = gray.ptr<uchar>(y);
    const uchar* mp = excludeMask.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      blocked[(size_t)x] = (mp[x] != 0 || gp[x] < 135) ? 1 : 0;
    }
    for (int x = 0; x < w; ++x) {
      const uint8_t b0 = (x > 0) ? blocked[(size_t)(x - 1)] : blocked[(size_t)x];
      const uint8_t b1 = blocked[(size_t)x];
      const uint8_t b2 = (x + 1 < w) ? blocked[(size_t)(x + 1)] : blocked[(size_t)x];
      blockedDil[(size_t)x] = (b0 | b1 | b2);
    }

    uchar* dst = out.ptr<uchar>(ry);
    int x = bounds.x;
    const int xEnd = bounds.x + bounds.width;
    while (x < xEnd) {
      if (!blockedDil[(size_t)x]) {
        const int rx = x - bounds.x;
        dst[3 * rx] = sp[3 * x];
        dst[3 * rx + 1] = sp[3 * x + 1];
        dst[3 * rx + 2] = sp[3 * x + 2];
        ++x;
        continue;
      }
      int spanL = x;
      while (spanL > 0 && blockedDil[(size_t)(spanL - 1)]) --spanL;
      int spanR = x;
      while (spanR + 1 < w && blockedDil[(size_t)(spanR + 1)]) ++spanR;

      float colL[3] = {0.0f, 0.0f, 0.0f};
      int cntL = 0;
      for (int lx = spanL - 1; lx >= 0 && cntL < 10; --lx) {
        if (!blockedDil[(size_t)lx]) {
          colL[0] += (float)sp[3 * lx];
          colL[1] += (float)sp[3 * lx + 1];
          colL[2] += (float)sp[3 * lx + 2];
          ++cntL;
        }
      }
      float colR[3] = {0.0f, 0.0f, 0.0f};
      int cntR = 0;
      for (int rx2 = spanR + 1; rx2 < w && cntR < 10; ++rx2) {
        if (!blockedDil[(size_t)rx2]) {
          colR[0] += (float)sp[3 * rx2];
          colR[1] += (float)sp[3 * rx2 + 1];
          colR[2] += (float)sp[3 * rx2 + 2];
          ++cntR;
        }
      }

      if (cntL > 0) {
        colL[0] /= (float)cntL;
        colL[1] /= (float)cntL;
        colL[2] /= (float)cntL;
      }
      if (cntR > 0) {
        colR[0] /= (float)cntR;
        colR[1] /= (float)cntR;
        colR[2] /= (float)cntR;
      }
      if (cntL == 0 && cntR > 0) {
        colL[0] = colR[0];
        colL[1] = colR[1];
        colL[2] = colR[2];
        cntL = cntR;
      } else if (cntR == 0 && cntL > 0) {
        colR[0] = colL[0];
        colR[1] = colL[1];
        colR[2] = colL[2];
        cntR = cntL;
      } else if (cntL == 0 && cntR == 0) {
        colL[0] = colR[0] = 250.0f;
        colL[1] = colR[1] = 250.0f;
        colL[2] = colR[2] = 250.0f;
      }

      const float denom = (float)std::max(1, spanR - spanL + 2);
      const int fillEnd = std::min(xEnd, spanR + 1);
      for (int fx = x; fx < fillEnd; ++fx) {
        const float t = (float)(fx - spanL + 1) / denom;
        const int rx = fx - bounds.x;
        for (int c = 0; c < 3; ++c) {
          const float v = colL[c] * (1.0f - t) + colR[c] * t;
          dst[3 * rx + c] = (uchar)std::clamp((int)std::lround(v), 0, 255);
        }
      }
      x = fillEnd;
    }
  }
  return out;
}

// Exact two-channel physical transmittance recovery for translucent/multiply red, blue, and
// purple official seals: estimates the seal ink's dominant-to-absorbing channel ratio gamma so
// underlying cell backgrounds restore to exact untinted paper/zebra tones while overlapping dark
// table text recovers full neutral contrast without gray ghosting.
inline void cleanChromaStampChannelRecovery(cv::Mat& img, const cv::Mat& /*bg*/,
                                            const cv::Mat& mask, int bestChannel) {
  if (img.empty() || mask.empty() || cv::countNonZero(mask) == 0) return;
  const int h = img.rows, w = img.cols;
  const int dom = std::clamp(bestChannel, 0, 2);
  const int o1 = (dom + 1) % 3;
  const int o2 = (dom + 2) % 3;

  cv::Mat dil5;
  cv::dilate(mask, dil5, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
  cv::Mat workMask = mask.clone();
  for (int y = 0; y < h; ++y) {
    const uchar* dp = dil5.ptr<uchar>(y);
    const uchar* p = img.ptr<uchar>(y);
    uchar* wp = workMask.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      if (wp[x] != 0 || dp[x] == 0) continue;
      const int minO = std::min((int)p[3 * x + o1], (int)p[3 * x + o2]);
      if ((int)p[3 * x + dom] - minO >= 6) wp[x] = 255;
    }
  }

  const cv::Rect bounds = cv::boundingRect(workMask);
  if (bounds.width <= 0 || bounds.height <= 0) return;

  cv::Mat gray;
  cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  const cv::Mat cleanBg = interpolateMaskedRowBg(img, gray, workMask, bounds);

  std::vector<float> gammas;
  gammas.reserve(4096);
  for (int ry = 0; ry < bounds.height; ++ry) {
    const uchar* mp = mask.ptr<uchar>(bounds.y + ry) + bounds.x;
    const uchar* gp = gray.ptr<uchar>(bounds.y + ry) + bounds.x;
    const uchar* p = img.ptr<uchar>(bounds.y + ry) + bounds.x * 3;
    const uchar* bp = cleanBg.ptr<uchar>(ry);
    for (int rx = 0; rx < bounds.width; ++rx) {
      if (mp[rx] == 0 || gp[rx] < 75) continue;
      const float rDom = (float)p[3 * rx + dom] / std::max(1.0f, (float)bp[3 * rx + dom]);
      const float rO1 = (float)p[3 * rx + o1] / std::max(1.0f, (float)bp[3 * rx + o1]);
      const float rO2 = (float)p[3 * rx + o2] / std::max(1.0f, (float)bp[3 * rx + o2]);
      const float rMin = std::min(rO1, rO2);
      if (rDom - rMin >= 0.16f && rMin <= 0.85f && (1.0f - rMin) >= 0.08f) {
        gammas.push_back(std::clamp((1.0f - rDom) / (1.0f - rMin), 0.0f, 0.72f));
      }
    }
  }
  float gamma = 0.20f;
  if (gammas.size() >= 16) {
    const size_t idx30 = (gammas.size() * 30) / 100;
    std::nth_element(gammas.begin(), gammas.begin() + (std::ptrdiff_t)idx30, gammas.end());
    gamma = std::clamp(gammas[idx30], 0.0f, 0.68f);
  }

  cv::Mat softSub;
  cv::GaussianBlur(workMask(bounds), softSub, cv::Size(3, 3), 0);
  cv::max(softSub, mask(bounds), softSub);

  const float invOneMinusG = 1.0f / std::max(0.18f, 1.0f - gamma);
  for (int ry = 0; ry < bounds.height; ++ry) {
    uchar* p = img.ptr<uchar>(bounds.y + ry) + bounds.x * 3;
    const uchar* bp = cleanBg.ptr<uchar>(ry);
    const uchar* mp = softSub.ptr<uchar>(ry);
    for (int rx = 0; rx < bounds.width; ++rx) {
      const int m = mp[rx];
      if (m == 0) continue;
      const float rDom = (float)p[3 * rx + dom] / std::max(1.0f, (float)bp[3 * rx + dom]);
      const float rO1 = (float)p[3 * rx + o1] / std::max(1.0f, (float)bp[3 * rx + o1]);
      const float rO2 = (float)p[3 * rx + o2] / std::max(1.0f, (float)bp[3 * rx + o2]);
      const float rMin = std::min(rO1, rO2);
      if (rDom <= rMin + 0.015f) continue;

      float s = (rDom - gamma * rMin) * invOneMinusG;
      if (s >= 0.94f && rMin >= 0.10f) {
        s = std::min(1.0f, s + (s - 0.94f) * 1.1f);
      }
      s = std::clamp(s, 0.0f, 1.0f);
      const float alpha = (float)m * (1.0f / 255.0f);
      for (int c = 0; c < 3; ++c) {
        const float orig = (float)p[3 * rx + c];
        const float target = std::clamp(s * (float)bp[3 * rx + c], 0.0f, 255.0f);
        p[3 * rx + c] =
            (uchar)std::clamp((int)std::lround(orig * (1.0f - alpha) + target * alpha), 0, 255);
      }
    }
  }
}

inline void cleanNeutralWatermarkBlend(cv::Mat& img, const cv::Mat& /*bg*/, const cv::Mat& mask,
                                       const cv::Mat& guard) {
  cv::Mat effective = mask.clone();
  if (!guard.empty()) effective.setTo(0, guard);
  if (cv::countNonZero(effective) == 0) return;

  const cv::Rect bounds = cv::boundingRect(effective);
  if (bounds.width <= 0 || bounds.height <= 0) return;
  cv::Mat gray;
  cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  const cv::Mat cleanBg = interpolateMaskedRowBg(img, gray, effective, bounds);

  cv::Mat softSub;
  cv::GaussianBlur(effective(bounds), softSub, cv::Size(3, 3), 0);
  cv::max(softSub, effective(bounds), softSub);
  for (int ry = 0; ry < bounds.height; ++ry) {
    uchar* p = img.ptr<uchar>(bounds.y + ry) + bounds.x * 3;
    const uchar* bgp = cleanBg.ptr<uchar>(ry);
    const uchar* mp = softSub.ptr<uchar>(ry);
    for (int rx = 0; rx < bounds.width; ++rx) {
      const int m = mp[rx];
      if (m == 0) continue;
      const float alpha = (float)m * (1.0f / 255.0f);
      for (int c = 0; c < 3; ++c) {
        const float orig = (float)p[3 * rx + c];
        const float target = (float)bgp[3 * rx + c];
        p[3 * rx + c] =
            (uchar)std::clamp((int)std::lround(orig * (1.0f - alpha) + target * alpha), 0, 255);
      }
    }
  }
}

// Structural multi-row official seal detector (red & blue/purple chops/stamps).
// Rejects single-line red negative numbers, dark navy table headers, colored status pills,
// VAT invoice borders, pale translucent tiled watermarks, dark-mode UI accents, and scan noise.
inline void detectChromaStamps(const cv::Mat& bgr, const cv::Mat& redBorderGuard,
                               cv::Mat* outRedMask, cv::Mat* outBlueMask,
                               ColorSample* outBlueSample) {
  if (outRedMask) outRedMask->release();
  if (outBlueMask) outBlueMask->release();
  const int h = bgr.rows, w = bgr.cols;
  if (h < 80 || w < 80) return;

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  if (isDarkBackgroundTable(gray)) return;

  const double medGlyph = estimateBodyGlyphHeight(bgr, gray);
  const double scaleLin = std::min(1.0, (double)std::min(h, w) / 720.0);
  const double scaleArea = scaleLin * scaleLin;
  const int minExtW =
      std::max((int)std::lround(56.0 * scaleLin), (int)std::lround(2.5 * medGlyph));
  const int minExtH =
      std::max((int)std::lround(52.0 * scaleLin), (int)std::lround(2.5 * medGlyph));
  const int minRawPx = std::max(85, (int)std::lround(260.0 * scaleArea));
  const int closeK = std::clamp((int)std::lround(medGlyph * 0.90) | 1, 7, 21);

  auto detectForDom = [&](int domCh, cv::Mat* outAccMask, ColorSample* outSample) {
    const int o1 = (domCh + 1) % 3;
    const int o2 = (domCh + 2) % 3;
    cv::Mat raw = cv::Mat::zeros(h, w, CV_8U);
    int rawTot = 0;
    const bool useRb =
        (domCh == 2 && !redBorderGuard.empty() && redBorderGuard.size() == bgr.size());
    for (int y = 0; y < h; ++y) {
      const uchar* p = bgr.ptr<uchar>(y);
      const uchar* rb = useRb ? redBorderGuard.ptr<uchar>(y) : nullptr;
      uchar* dst = raw.ptr<uchar>(y);
      for (int x = 0; x < w; ++x) {
        if (rb && rb[x] != 0) continue;
        const int dv = p[3 * x + domCh];
        const int v1 = p[3 * x + o1];
        const int v2 = p[3 * x + o2];
        const int minO = std::min(v1, v2);
        const int maxO = std::max(v1, v2);
        // Official stamp ink over light paper stays bright in its dominant wavelength (dv >= 152,
        // rejecting dark navy/burgundy header bars) while strongly absorbing the opposite channel.
        if (dv >= 152 && (dv - minO) >= 48 && (dv - maxO) >= 18 && minO <= 188 && maxO <= 228) {
          dst[x] = 255;
          ++rawTot;
        }
      }
    }
    if (rawTot < minRawPx) return;

    const int hk = std::max(24, w / 10);
    const int vk = std::max(24, h / 8);
    cv::Mat hLine, vLine, borders;
    cv::morphologyEx(raw, hLine, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
    cv::morphologyEx(raw, vLine, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
    cv::bitwise_or(hLine, vLine, borders);
    if (cv::countNonZero(borders) > 0) {
      cv::dilate(borders, borders, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
      raw.setTo(0, borders);
      if (cv::countNonZero(raw) < minRawPx) return;
    }

    // Include softer stamp strokes & dark-text-under-stamp intersections inside accepted seals.
    cv::Mat softCand = cv::Mat::zeros(h, w, CV_8U);
    for (int y = 0; y < h; ++y) {
      const uchar* p = bgr.ptr<uchar>(y);
      const uchar* rb = useRb ? redBorderGuard.ptr<uchar>(y) : nullptr;
      uchar* dst = softCand.ptr<uchar>(y);
      for (int x = 0; x < w; ++x) {
        if (rb && rb[x] != 0) continue;
        const int dv = p[3 * x + domCh];
        const int minO = std::min((int)p[3 * x + o1], (int)p[3 * x + o2]);
        const int maxO = std::max((int)p[3 * x + o1], (int)p[3 * x + o2]);
        if ((dv >= 120 && (dv - minO) >= 18 && (dv - maxO) >= 6 && maxO <= 242) ||
            (dv >= 24 && dv < 120 && (dv - minO) >= 10 && dv * 10 >= minO * 14)) {
          dst[x] = 255;
        }
      }
    }
    if (!borders.empty() && cv::countNonZero(borders) > 0) softCand.setTo(0, borders);

    cv::Mat closed;
    cv::morphologyEx(raw, closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(closeK, closeK)));
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(closed, labels, stats, centroids, 8, CV_32S);
    cv::Mat acc = cv::Mat::zeros(h, w, CV_8U);
    int accepted = 0;
    int64_t sumB = 0, sumG = 0, sumR = 0, sumCnt = 0;

    std::vector<int> domDiffs;
    std::vector<int> minOthers;
    std::vector<cv::Point> hullInput, hullPts;
    for (int i = 1; i < n; ++i) {
      const int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
      const int by = stats.at<int>(i, cv::CC_STAT_TOP);
      const int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
      const int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
      if (bw < minExtW || bh < minExtH) continue;
      if (bw > (w * 3) / 4 || bh > (h * 3) / 4) continue;
      const double aspect = (double)bw / (double)std::max(1, bh);
      if (aspect < 0.38 || aspect > 3.3) continue;

      const cv::Rect box(bx, by, bw, bh);
      cv::Mat compRegion = (labels(box) == i);
      cv::Mat compRaw = (raw(box) > 0) & compRegion;
      const int pxCnt = cv::countNonZero(compRaw);
      if (pxCnt < minRawPx) continue;
      const double fill = (double)pxCnt / (double)(bw * bh);
      if (fill < 0.035 || fill > 0.56) continue;

      domDiffs.clear();
      minOthers.clear();
      hullInput.clear();
      domDiffs.reserve((size_t)pxCnt);
      minOthers.reserve((size_t)pxCnt);
      hullInput.reserve((size_t)pxCnt);
      for (int ry = 0; ry < bh; ++ry) {
        const uchar* cp = compRaw.ptr<uchar>(ry);
        const uchar* p = bgr.ptr<uchar>(by + ry) + bx * 3;
        for (int rx = 0; rx < bw; ++rx) {
          if (cp[rx] == 0) continue;
          const int dv = p[3 * rx + domCh];
          const int mnO = std::min((int)p[3 * rx + o1], (int)p[3 * rx + o2]);
          domDiffs.push_back(dv - mnO);
          minOthers.push_back(mnO);
          if (((rx + ry) & 1) == 0) hullInput.emplace_back(rx, ry);
        }
      }
      if (domDiffs.size() < (size_t)minRawPx) continue;
      const size_t i75 = (domDiffs.size() * 75) / 100;
      const size_t i25 = domDiffs.size() / 4;
      std::nth_element(domDiffs.begin(), domDiffs.begin() + (std::ptrdiff_t)i75, domDiffs.end());
      std::nth_element(minOthers.begin(), minOthers.begin() + (std::ptrdiff_t)i25, minOthers.end());
      if (domDiffs[i75] < 58 || minOthers[i25] > 176) continue;

      // Fill the convex hull of the outer seal frame so all interior seal text/dates/serials
      // (even lines spaced >20px inside an oval/circular ring) are captured in full.
      cv::Mat sealScope = compRegion.clone();
      if (hullInput.size() >= 12) {
        hullPts.clear();
        cv::convexHull(hullInput, hullPts);
        if (hullPts.size() >= 3) {
          cv::fillConvexPoly(sealScope, hullPts, cv::Scalar(255));
        }
      }
      cv::dilate(sealScope, sealScope,
                 cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
      cv::Mat compFull = (softCand(box) > 0) & sealScope;
      acc(box).setTo(255, compFull);
      ++accepted;
      if (outSample) {
        for (int ry = 0; ry < bh; ++ry) {
          const uchar* cp = compRaw.ptr<uchar>(ry);
          const uchar* p = bgr.ptr<uchar>(by + ry) + bx * 3;
          for (int rx = 0; rx < bw; ++rx) {
            if (cp[rx] == 0) continue;
            sumB += p[3 * rx];
            sumG += p[3 * rx + 1];
            sumR += p[3 * rx + 2];
            ++sumCnt;
          }
        }
      }
    }
    if (accepted > 0 && outAccMask) {
      *outAccMask = acc;
      if (outSample && sumCnt > 0) {
        *outSample = makeColorSampleFromBgr((uint8_t)std::clamp<int64_t>(sumB / sumCnt, 0, 255),
                                            (uint8_t)std::clamp<int64_t>(sumG / sumCnt, 0, 255),
                                            (uint8_t)std::clamp<int64_t>(sumR / sumCnt, 0, 255),
                                            -1.0f, -1.0f);
      }
    }
  };

  detectForDom(2, outRedMask, nullptr);
  detectForDom(0, outBlueMask, outBlueSample);
}

inline bool detectAndCleanChromaStamps(cv::Mat& img, bool probeOnly = false) {
  cv::Mat redMask, blueMask;
  const cv::Mat rbGuard = buildRedBorderGuard(img);
  detectChromaStamps(img, rbGuard, &redMask, &blueMask, nullptr);
  const bool hasRed = !redMask.empty();
  const bool hasBlue = !blueMask.empty();
  if (!hasRed && !hasBlue) return false;
  if (probeOnly) return true;
  if (hasRed) {
    cv::dilate(redMask, redMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
    cleanChromaStampChannelRecovery(img, cv::Mat(), redMask, 2);
  }
  if (hasBlue) {
    cv::dilate(blueMask, blueMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
    cleanChromaStampChannelRecovery(img, cv::Mat(), blueMask, 0);
  }
  return true;
}

// Measures median 3x1 local gray range on bright non-guard cells: strictly 0 on clean digital
// renders and >= 1 on noisy scanned/photographed paper.
inline int probePaperGrainRange(const cv::Mat& gray, const cv::Mat& guardDil) {
  const int h = gray.rows, w = gray.cols;
  std::vector<int> rngs;
  rngs.reserve(4096);
  const int sy = std::max(2, h / 128);
  const int sx = std::max(2, w / 128);
  for (int y = 0; y < h; y += sy) {
    const uchar* gp = gray.ptr<uchar>(y);
    const uchar* gdp = guardDil.empty() ? nullptr : guardDil.ptr<uchar>(y);
    for (int x = 1; x + 1 < w; x += sx) {
      if ((gdp && gdp[x] != 0) || gp[x] < 158) continue;
      const int hi = std::max({(int)gp[x - 1], (int)gp[x], (int)gp[x + 1]});
      const int lo = std::min({(int)gp[x - 1], (int)gp[x], (int)gp[x + 1]});
      rngs.push_back(hi - lo);
    }
  }
  if (rngs.size() < 32) return 0;
  const size_t mid = rngs.size() / 2;
  std::nth_element(rngs.begin(), rngs.begin() + (std::ptrdiff_t)mid, rngs.end());
  return rngs[mid];
}

// Builds a row-preserving 1D horizontal cell background by bridging dark ink (gray < 140) along
// each row first, then applying 1D horizontal MORPH_CLOSE so wide dense text words never pull the
// background down AND zebra/margin step edges suffer zero vertical or horizontal bleed.
inline cv::Mat buildInkBridgedRowBg(const cv::Mat& srcBgr, const cv::Mat& gray, int closeWidth) {
  const int h = srcBgr.rows, w = srcBgr.cols;
  cv::Mat inkFree = srcBgr.clone();
  for (int y = 0; y < h; ++y) {
    uchar* row = inkFree.ptr<uchar>(y);
    const uchar* gp = gray.ptr<uchar>(y);
    int lastValid = -1;
    for (int x = 0; x < w; ++x) {
      if (gp[x] >= 140) {
        if (lastValid < 0) {
          for (int k = 0; k < x; ++k) {
            row[3 * k] = row[3 * x];
            row[3 * k + 1] = row[3 * x + 1];
            row[3 * k + 2] = row[3 * x + 2];
          }
        }
        lastValid = x;
      } else if (lastValid >= 0) {
        row[3 * x] = row[3 * lastValid];
        row[3 * x + 1] = row[3 * lastValid + 1];
        row[3 * x + 2] = row[3 * lastValid + 2];
      }
    }
    // Average with right-to-left propagation across dark ink spans.
    int nextValid = -1;
    for (int x = w - 1; x >= 0; --x) {
      if (gp[x] >= 140) {
        nextValid = x;
      } else if (nextValid >= 0) {
        row[3 * x] = (uchar)(((int)row[3 * x] + (int)row[3 * nextValid]) >> 1);
        row[3 * x + 1] = (uchar)(((int)row[3 * x + 1] + (int)row[3 * nextValid + 1]) >> 1);
        row[3 * x + 2] = (uchar)(((int)row[3 * x + 2] + (int)row[3 * nextValid + 2]) >> 1);
      }
    }
  }
  cv::Mat closed;
  cv::morphologyEx(inkFree, closed, cv::MORPH_CLOSE,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(closeWidth, 1)));
  return closed;
}

// Fast 1D horizontal sliding-window 75th-percentile row background of non-dark pixels
// (halfWin ~ 240 px -> bridges up to ~360 px wide huge center watermarks/logos like 148pt "DRAFT"
// or 380px shield logos with zero vertical zebra bleed and zero outer-margin bleed).
inline cv::Mat estimateWideRowPercentileBg(const cv::Mat& srcBgr, const cv::Mat& gray) {
  const int h = srcBgr.rows, w = srcBgr.cols;
  const int stepX = 8;
  const int sw = std::max(8, (w + stepX - 1) / stepX);
  const int halfW = std::clamp(w / 6 / stepX, 12, 36);

  int sxMin = 0, sxMax = sw - 1;
  {
    std::vector<int> colAct((size_t)sw, 0);
    const int yStep = std::max(1, h / 180);
    int ySamples = 0;
    for (int y = 0; y < h; y += yStep) {
      const uchar* gp = gray.ptr<uchar>(y);
      ++ySamples;
      for (int sx = 0; sx < sw; ++sx) {
        const int x = std::min(w - 1, sx * stepX);
        if (gp[x] < 236) ++colAct[(size_t)sx];
      }
    }
    const int minAct = std::max(2, ySamples / 36);
    int first = -1, last = -1;
    for (int sx = 0; sx < sw; ++sx) {
      if (colAct[(size_t)sx] >= minAct) {
        if (first < 0) first = sx;
        last = sx;
      }
    }
    if (first >= 0 && (last - first) >= sw / 2) {
      sxMin = std::min(first + 1, last);
      sxMax = std::max(first, last - 1);
    }
  }

  cv::Mat smallBg(h, sw, CV_8UC3);
  uchar bufB[100], bufG[100], bufR[100];

  for (int y = 0; y < h; ++y) {
    const uchar* sp = srcBgr.ptr<uchar>(y);
    const uchar* gp = gray.ptr<uchar>(y);
    uchar* dp = smallBg.ptr<uchar>(y);
    for (int sx = 0; sx < sw; ++sx) {
      const bool inTable = (sx >= sxMin && sx <= sxMax);
      const int x0 = std::max(inTable ? sxMin : 0, sx - halfW);
      const int x1 = std::min(inTable ? sxMax : (sw - 1), sx + halfW);
      int cnt = 0;
      for (int k = x0; k <= x1 && cnt < 100; ++k) {
        const int x = std::min(w - 1, k * stepX);
        if (gp[x] < 142) continue;
        bufB[cnt] = sp[3 * x];
        bufG[cnt] = sp[3 * x + 1];
        bufR[cnt] = sp[3 * x + 2];
        ++cnt;
      }
      if (cnt == 0) {
        const int x = std::min(w - 1, sx * stepX);
        dp[3 * sx] = sp[3 * x];
        dp[3 * sx + 1] = sp[3 * x + 1];
        dp[3 * sx + 2] = sp[3 * x + 2];
      } else {
        const int q75 = (cnt * 76) / 100;
        std::nth_element(bufB, bufB + q75, bufB + cnt);
        std::nth_element(bufG, bufG + q75, bufG + cnt);
        std::nth_element(bufR, bufR + q75, bufR + cnt);
        dp[3 * sx] = bufB[q75];
        dp[3 * sx + 1] = bufG[q75];
        dp[3 * sx + 2] = bufR[q75];
      }
    }
  }
  cv::Mat fullBg;
  cv::resize(smallBg, fullBg, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
  return fullBg;
}

// Detects and removes non-periodic large translucent watermarks/logos (e.g. centered "DRAFT",
// hollow outline text, corporate shield logos, "第1页") and continuous wavy guilloche security
// curves while strictly preserving zebra stripes, subtitles, status pills, gray cell subtext,
// official red/blue seals, skewed table rules, and scanned paper grain.
inline bool detectAndRemoveNonPeriodicWatermark(cv::Mat& img, const cv::Mat& grayIn,
                                                const cv::Mat& guardIn,
                                                const cv::Mat& scopeMask = cv::Mat(),
                                                bool probeOnly = false,
                                                bool wavesOnly = false) {
  const int h = img.rows, w = img.cols;
  if (w < 140 || h < 140) return false;

  cv::Mat gray = grayIn;
  if (gray.empty() || gray.size() != img.size()) cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

  if (isDarkBackgroundTable(gray)) {
    cv::Mat invImg = cv::Scalar(255, 255, 255) - img;
    cv::Mat invGray = 255 - gray;
    const cv::Mat invGuard = buildTextAndGridGuard(invImg, invGray);
    if (!detectAndRemoveNonPeriodicWatermark(invImg, invGray, invGuard, scopeMask, probeOnly,
                                             wavesOnly)) {
      return false;
    }
    if (!probeOnly) img = cv::Scalar(255, 255, 255) - invImg;
    return true;
  }

  cv::Mat guard = guardIn;
  if (guard.empty() || guard.size() != img.size()) guard = buildTextAndGridGuard(img, gray);

  cv::Mat textAndStampExcl = guard.clone();
  cv::Mat stampCore = cv::Mat::zeros(h, w, CV_8U);
  cv::Mat stampSoft = cv::Mat::zeros(h, w, CV_8U);
  for (int y = 0; y < h; ++y) {
    const uchar* gp = gray.ptr<uchar>(y);
    const uchar* p = img.ptr<uchar>(y);
    uchar* tep = textAndStampExcl.ptr<uchar>(y);
    uchar* scp = stampCore.ptr<uchar>(y);
    uchar* ssp = stampSoft.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      if (gp[x] < 142) tep[x] = 255;
      const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
      const int mx = std::max({b, g, r}), mn = std::min({b, g, r});
      if (mx >= 135 && (mx - mn) >= 44 && mn <= 195) scp[x] = 255;
      if (mx >= 135 && (mx - mn) >= 12) ssp[x] = 255;
    }
  }
  cv::Mat textExclDil;
  cv::dilate(textAndStampExcl, textExclDil,
             cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
  if (cv::countNonZero(stampCore) >= 100) {
    cv::Mat stampReach;
    cv::dilate(stampCore, stampReach,
               cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(35, 35)));
    cv::Mat sealHalo = stampCore | (stampSoft & stampReach);
    cv::dilate(sealHalo, sealHalo,
               cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
    cv::bitwise_or(textExclDil, sealHalo, textExclDil);
  }

  const int rawNoise = probePaperGrainRange(gray, textExclDil);
  cv::Mat smooth;
  if (rawNoise >= 1) {
    cv::GaussianBlur(img, smooth, cv::Size(3, 3), 0.85);
  } else {
    smooth = img;
  }

  const cv::Mat rawRowBg = estimateWideRowPercentileBg(smooth, gray);

  const int nStepY = std::max(2, h / 120);
  const int nStepX = std::max(2, w / 120);
  int noiseBias = 0;
  if (rawNoise >= 1) {
    std::vector<int> bgDiffs;
    bgDiffs.reserve(4096);
    for (int y = 0; y < h; y += nStepY) {
      const uchar* sp = smooth.ptr<uchar>(y);
      const uchar* bp = rawRowBg.ptr<uchar>(y);
      const uchar* gp = gray.ptr<uchar>(y);
      const uchar* gdp = textExclDil.ptr<uchar>(y);
      for (int x = 0; x < w; x += nStepX) {
        if (gdp[x] != 0 || gp[x] < 150) continue;
        const int d = std::max({std::max(0, (int)bp[3 * x] - (int)sp[3 * x]),
                                std::max(0, (int)bp[3 * x + 1] - (int)sp[3 * x + 1]),
                                std::max(0, (int)bp[3 * x + 2] - (int)sp[3 * x + 2])});
        bgDiffs.push_back(d);
      }
    }
    if (bgDiffs.size() >= 32) {
      const size_t i50 = bgDiffs.size() / 2;
      std::nth_element(bgDiffs.begin(), bgDiffs.begin() + (std::ptrdiff_t)i50, bgDiffs.end());
      noiseBias = bgDiffs[i50];
    }
  }

  cv::Mat rowBg;
  if (noiseBias > 0) {
    cv::subtract(rawRowBg, cv::Scalar(noiseBias, noiseBias, noiseBias), rowBg);
  } else {
    rowBg = rawRowBg;
  }

  const double medGlyph = estimateBodyGlyphHeight(img, gray);
  const int minDiff = (rawNoise == 0) ? 6 : std::max(10, noiseBias * 3 + 6);
  const bool hasScope = !scopeMask.empty() && scopeMask.size() == img.size();

  cv::Mat wmCand = cv::Mat::zeros(h, w, CV_8U);
  for (int y = 0; y < h; ++y) {
    const uchar* sp = smooth.ptr<uchar>(y);
    const uchar* bp = rowBg.ptr<uchar>(y);
    const uchar* gdp = textExclDil.ptr<uchar>(y);
    const uchar* scp = hasScope ? scopeMask.ptr<uchar>(y) : nullptr;
    uchar* wp = wmCand.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      if (gdp[x] != 0 || (scp && scp[x] == 0)) continue;
      const int b = sp[3 * x], g = sp[3 * x + 1], r = sp[3 * x + 2];
      const int bb = bp[3 * x], bg = bp[3 * x + 1], br = bp[3 * x + 2];
      const int pxLum = (b + g * 2 + r) >> 2;
      const int bgLum = (bb + bg * 2 + br) >> 2;
      if (pxLum < 146 || bgLum < 182) continue;
      const int minCh = std::min({b, g, r});
      const int spread = std::max({b, g, r}) - minCh;
      if (spread >= 56 || (spread >= 44 && minCh <= 188)) continue;
      if (std::max({b - bb, g - bg, r - br}) >= 7) continue;
      const int dmax = std::max({bb - b, bg - g, br - r});
      if (dmax >= minDiff && dmax <= 130) wp[x] = 255;
    }
  }

  // Strip ONLY thin (<7x7) straight H/V rule fragments so thick solid watermark strokes (e.g.
  // 148pt "DRAFT" or filled geometric logo triangles) are never carved away by H/V rule opening.
  cv::Mat thickCand, thinCand, hSeg, vSeg;
  cv::morphologyEx(wmCand, thickCand, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
  cv::subtract(wmCand, thickCand, thinCand);
  cv::morphologyEx(thinCand, hSeg, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(31, 1)));
  cv::morphologyEx(thinCand, vSeg, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, 31)));
  wmCand.setTo(0, hSeg);
  wmCand.setTo(0, vSeg);
  if (rawNoise >= 1) {
    cv::morphologyEx(wmCand, wmCand, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2)));
  }
  if (cv::countNonZero(wmCand) < 160) return false;

  const double scaleLin = std::min(1.0, (double)std::min(h, w) / 720.0);
  cv::Mat accCore = cv::Mat::zeros(h, w, CV_8U);
  int accepted = 0;
  bool hasLargeArchetype = false;
  std::vector<cv::Point> pts;

  {
    cv::Mat waveClosed;
    cv::morphologyEx(wmCand, waveClosed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
    cv::Mat wLabels, wStats, wCentroids;
    const int wn =
        cv::connectedComponentsWithStats(waveClosed, wLabels, wStats, wCentroids, 8, CV_32S);
    const int minWaveW = std::max((int)std::lround(260.0 * scaleLin), w / 3);
    for (int i = 1; i < wn; ++i) {
      const int bx = wStats.at<int>(i, cv::CC_STAT_LEFT);
      const int by = wStats.at<int>(i, cv::CC_STAT_TOP);
      const int bw = wStats.at<int>(i, cv::CC_STAT_WIDTH);
      const int bh = wStats.at<int>(i, cv::CC_STAT_HEIGHT);
      if (bw < minWaveW || bh < (int)std::lround(18.0 * scaleLin)) continue;
      const cv::Rect box(bx, by, bw, bh);
      cv::Mat compRaw = (wmCand(box) > 0) & (wLabels(box) == i);
      const int wmPx = cv::countNonZero(compRaw);
      if (wmPx < (int)std::lround(200.0 * scaleLin)) continue;
      const double fill = (double)wmPx / (double)(bw * bh);
      if (fill > 0.28) continue;

      pts.clear();
      const int ptStep = (wmPx > 4000) ? 2 : 1;
      for (int ry = 0; ry < bh; ry += ptStep) {
        const uchar* cp = compRaw.ptr<uchar>(ry);
        for (int rx = 0; rx < bw; rx += ptStep) {
          if (cp[rx] != 0) pts.emplace_back(rx, ry);
        }
      }
      if (pts.size() < 24) continue;
      const cv::RotatedRect rr = cv::minAreaRect(pts);
      const double longS = std::max((double)rr.size.width, (double)rr.size.height);
      const double shortS = std::min((double)rr.size.width, (double)rr.size.height);
      const double rrFill = (double)wmPx / std::max(1.0, longS * shortS);
      if (longS >= (double)minWaveW && shortS >= 18.0 * scaleLin && rrFill <= 0.24) {
        accCore(box).setTo(255, compRaw);
        ++accepted;
      }
    }
  }

  if (!wavesOnly) {
    const int closeK = std::clamp((int)std::lround(medGlyph * 1.25) | 1, 13, 23);
    cv::Mat closed;
    cv::morphologyEx(wmCand, closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(closeK, closeK)));
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(closed, labels, stats, centroids, 8, CV_32S);
    const int minLargeH =
        std::max((int)std::lround(68.0 * scaleLin), (int)std::lround(3.4 * medGlyph));
    const int minLargeW =
        std::max((int)std::lround(56.0 * scaleLin), (int)std::lround(2.6 * medGlyph));

    for (int i = 1; i < n; ++i) {
      const int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
      const int by = stats.at<int>(i, cv::CC_STAT_TOP);
      const int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
      const int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
      if (bh < minLargeH || bw < minLargeW) continue;
      if (bw < (int)std::lround(105.0 * scaleLin) && bh < (int)std::lround(105.0 * scaleLin)) continue;
      if (bw > (w * 96) / 100 && bh > (h * 94) / 100) continue;

      const cv::Rect box(bx, by, bw, bh);
      cv::Mat compRaw = (wmCand(box) > 0) & (labels(box) == i);
      const int wmPx = cv::countNonZero(compRaw);
      if (wmPx < std::max(110, (int)std::lround(220.0 * scaleLin * scaleLin))) continue;

      const double fill = (double)wmPx / (double)(bw * bh);
      if (fill > 0.56) continue;

      pts.clear();
      const int ptStep = (wmPx > 4000) ? 2 : 1;
      for (int ry = 0; ry < bh; ry += ptStep) {
        const uchar* cp = compRaw.ptr<uchar>(ry);
        for (int rx = 0; rx < bw; rx += ptStep) {
          if (cp[rx] != 0) pts.emplace_back(rx, ry);
        }
      }
      if (pts.size() < 24) continue;
      const cv::RotatedRect rr = cv::minAreaRect(pts);
      const double shortS = std::min((double)rr.size.width, (double)rr.size.height);
      if (shortS < 22.0 * scaleLin) continue;

      accCore(box).setTo(255, compRaw);
      hasLargeArchetype = true;
      ++accepted;
    }
  }

  if (accepted == 0) return false;
  if (probeOnly) return true;

  // Expand accepted mask by 5x5 onto matching low-contrast antialiased fringes.
  cv::Mat guardDil3;
  cv::dilate(guard, guardDil3, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
  cv::Mat dil5;
  cv::dilate(accCore, dil5, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
  cv::Mat accMask = accCore.clone();
  const int fringeMin = (rawNoise == 0) ? 2 : std::max(3, noiseBias * 2 + 2);
  for (int y = 0; y < h; ++y) {
    const uchar* dp = dil5.ptr<uchar>(y);
    const uchar* gdp = guardDil3.ptr<uchar>(y);
    const uchar* scp = hasScope ? scopeMask.ptr<uchar>(y) : nullptr;
    const uchar* p = smooth.ptr<uchar>(y);
    const uchar* bp = rowBg.ptr<uchar>(y);
    uchar* ap = accMask.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      if (ap[x] != 0 || dp[x] == 0 || gdp[x] != 0 || (scp && scp[x] == 0)) continue;
      const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
      const int pxLum = (b + g * 2 + r) >> 2;
      if (pxLum < 140) continue;
      if (std::max({b, g, r}) - std::min({b, g, r}) >= 56) continue;
      const int dmax = std::max({(int)bp[3 * x] - b, (int)bp[3 * x + 1] - g,
                                 (int)bp[3 * x + 2] - r});
      if (dmax >= fringeMin) ap[x] = 255;
    }
  }
  if (!guard.empty()) accMask.setTo(0, guard);

  const cv::Rect bounds = cv::boundingRect(accMask);
  if (bounds.width <= 0 || bounds.height <= 0) return false;
  const cv::Mat& bgRefSrc = (rawNoise >= 1) ? smooth : img;
  const cv::Mat cleanBg = interpolateMaskedRowBg(bgRefSrc, gray, accMask, bounds);

  float peakD[3] = {0.0f, 0.0f, 0.0f};
  std::vector<int> dCh[3];
  if (hasLargeArchetype) {
    for (int c = 0; c < 3; ++c) dCh[c].reserve(4096);
    for (int ry = 0; ry < bounds.height; ++ry) {
      const uchar* cp = accCore.ptr<uchar>(bounds.y + ry) + bounds.x;
      const uchar* p = bgRefSrc.ptr<uchar>(bounds.y + ry) + bounds.x * 3;
      const uchar* bp = cleanBg.ptr<uchar>(ry);
      for (int rx = 0; rx < bounds.width; ++rx) {
        if (cp[rx] == 0) continue;
        for (int c = 0; c < 3; ++c) {
          dCh[c].push_back(std::max(0, (int)bp[3 * rx + c] - (int)p[3 * rx + c]));
        }
      }
    }
    if (dCh[0].size() >= 64) {
      const size_t i75 = (dCh[0].size() * 75) / 100;
      for (int c = 0; c < 3; ++c) {
        std::nth_element(dCh[c].begin(), dCh[c].begin() + (std::ptrdiff_t)i75, dCh[c].end());
        peakD[c] = (float)dCh[c][i75];
      }
    }
  }

  cv::Mat softSub;
  cv::GaussianBlur(accMask(bounds), softSub, cv::Size(3, 3), 0);
  cv::max(softSub, accCore(bounds), softSub);
  if (!guard.empty()) softSub.setTo(0, guard(bounds));

  for (int ry = 0; ry < bounds.height; ++ry) {
    uchar* p = img.ptr<uchar>(bounds.y + ry) + bounds.x * 3;
    const uchar* smp = smooth.ptr<uchar>(bounds.y + ry) + bounds.x * 3;
    const uchar* bgp = cleanBg.ptr<uchar>(ry);
    const uchar* mp = softSub.ptr<uchar>(ry);
    for (int rx = 0; rx < bounds.width; ++rx) {
      const int m = mp[rx];
      if (m == 0) continue;
      const float alpha = (float)m * (1.0f / 255.0f);
      for (int c = 0; c < 3; ++c) {
        const float orig = (float)p[3 * rx + c];
        const float grain = (rawNoise >= 1) ? (orig - (float)smp[3 * rx + c]) : 0.0f;
        const float target = std::clamp((float)bgp[3 * rx + c] + grain, 0.0f, 255.0f);
        p[3 * rx + c] =
            (uchar)std::clamp((int)std::lround(orig * (1.0f - alpha) + target * alpha), 0, 255);
      }
    }
  }

  if (hasLargeArchetype && std::max({peakD[0], peakD[1], peakD[2]}) >= 16.0f) {
    cv::Mat coreClosed;
    cv::morphologyEx(accCore(bounds), coreClosed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
    std::vector<uchar> inkIn, inkOut;
    inkIn.reserve(2048);
    inkOut.reserve(4096);
    for (int ry = 0; ry < bounds.height; ++ry) {
      const uchar* gp = gray.ptr<uchar>(bounds.y + ry) + bounds.x;
      const uchar* cp = coreClosed.ptr<uchar>(ry);
      const uchar* dp5 = dil5.ptr<uchar>(bounds.y + ry) + bounds.x;
      for (int rx = 0; rx < bounds.width; ++rx) {
        if (gp[rx] >= 85) continue;
        if (cp[rx] != 0)
          inkIn.push_back(gp[rx]);
        else if (dp5[rx] == 0)
          inkOut.push_back(gp[rx]);
      }
    }
    if (inkIn.size() >= 30 && inkOut.size() >= 30) {
      const size_t i20 = inkIn.size() / 5;
      const size_t o20 = inkOut.size() / 5;
      std::nth_element(inkIn.begin(), inkIn.begin() + (std::ptrdiff_t)i20, inkIn.end());
      std::nth_element(inkOut.begin(), inkOut.begin() + (std::ptrdiff_t)o20, inkOut.end());
      const float fIn = (float)inkIn[i20];
      const float fOut = (float)inkOut[o20];
      const float dInk = fIn - fOut;
      if (dInk >= 4.0f) {
        const float domPeakD = std::max({peakD[0], peakD[1], peakD[2]});
        const float aEst =
            std::clamp((domPeakD + dInk) / std::max(30.0f, 255.0f - fOut), 0.05f, 0.65f);
        float cWm[3];
        for (int c = 0; c < 3; ++c) {
          cWm[c] = std::clamp(255.0f - peakD[c] / aEst, 0.0f, 240.0f);
        }
        for (int ry = 0; ry < bounds.height; ++ry) {
          const uchar* cp = coreClosed.ptr<uchar>(ry);
          const uchar* gp = gray.ptr<uchar>(bounds.y + ry) + bounds.x;
          uchar* p = img.ptr<uchar>(bounds.y + ry) + bounds.x * 3;
          for (int rx = 0; rx < bounds.width; ++rx) {
            if (cp[rx] == 0 || gp[rx] >= 105) continue;
            for (int c = 0; c < 3; ++c) {
              const float orig = (float)p[3 * rx + c];
              if (orig >= cWm[c]) continue;
              const float rest = (orig - aEst * cWm[c]) / std::max(0.35f, 1.0f - aEst);
              p[3 * rx + c] =
                  (uchar)std::clamp((int)std::lround(std::clamp(rest, fOut * 0.5f, orig)), 0, 255);
            }
          }
        }
      }
    }
  }
  return true;
}

// Exact non-destructive removal of periodic watermarks — covering 2D axis-aligned tiles,
// brick-staggered grids, arbitrary rotated <canvas> 2D Bravais lattices, colored / heavy-alpha /
// gradient / multiply / dual-polarity / multi-layer / dark-mode watermarks, AND dual-regime
// scrolling screenshots (un-sliced top viewport + scroll-stitched 1D fixed-overlay strips).
inline bool detectAndRemovePeriodicWatermark(cv::Mat& img, const cv::Mat& /*bg*/,
                                             const cv::Mat& grayIn, const cv::Mat& /*lab*/,
                                             const cv::Mat& guardIn, bool probeOnly = false) {
  const int h = img.rows, w = img.cols;
  if (w < 180 || h < 180) return false;

  cv::Mat gray = grayIn;
  if (gray.empty() || gray.size() != img.size()) cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

  if (isDarkBackgroundTable(gray)) {
    cv::Mat invImg = cv::Scalar(255, 255, 255) - img;
    cv::Mat invGray = 255 - gray;
    const cv::Mat invGuard = buildTextAndGridGuard(invImg, invGray);
    if (!detectAndRemovePeriodicWatermark(invImg, cv::Mat(), invGray, cv::Mat(), invGuard,
                                          probeOnly)) {
      return false;
    }
    if (!probeOnly) img = cv::Scalar(255, 255, 255) - invImg;
    return true;
  }

  cv::Mat guard = guardIn;
  if (guard.empty() || guard.size() != img.size()) guard = buildTextAndGridGuard(img, gray);
  cv::Mat guardDil3, guardDil5;
  cv::dilate(guard, guardDil3, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
  cv::dilate(guard, guardDil5, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));

  auto prepareRowBgAndNoise = [&](const cv::Mat& curImg, const cv::Mat& curGray, cv::Mat* outSmooth,
                                  cv::Mat* outLocalBg, int* outRawNoise, int* outNoiseBias) {
    const int rawN = probePaperGrainRange(curGray, guardDil3);
    if (rawN >= 1) {
      cv::GaussianBlur(curImg, *outSmooth, cv::Size(3, 3), 0.85);
    } else {
      *outSmooth = curImg;
    }

    cv::Mat rawBg = buildInkBridgedRowBg(*outSmooth, curGray, 45);

    int nBias = 0;
    if (rawN >= 1) {
      std::vector<int> diffs;
      diffs.reserve(4096);
      const int sy = std::max(2, h / 128);
      const int sx = std::max(2, w / 128);
      for (int y = 0; y < h; y += sy) {
        const uchar* sp = outSmooth->ptr<uchar>(y);
        const uchar* bp = rawBg.ptr<uchar>(y);
        const uchar* gp = curGray.ptr<uchar>(y);
        const uchar* gdp = guardDil3.ptr<uchar>(y);
        for (int x = 0; x < w; x += sx) {
          if (gdp[x] != 0 || gp[x] < 150) continue;
          diffs.push_back(std::max({std::max(0, (int)bp[3 * x] - (int)sp[3 * x]),
                                    std::max(0, (int)bp[3 * x + 1] - (int)sp[3 * x + 1]),
                                    std::max(0, (int)bp[3 * x + 2] - (int)sp[3 * x + 2])}));
        }
      }
      if (diffs.size() >= 32) {
        const size_t i45 = (diffs.size() * 45) / 100;
        std::nth_element(diffs.begin(), diffs.begin() + (std::ptrdiff_t)i45, diffs.end());
        nBias = diffs[i45];
      }
    }
    if (nBias > 0) {
      cv::subtract(rawBg, cv::Scalar(nBias, nBias, nBias), *outLocalBg);
    } else {
      *outLocalBg = rawBg;
    }
    *outRawNoise = rawN;
    *outNoiseBias = nBias;
  };

  cv::Mat smooth, localBg;
  int rawNoise = 0, noiseBias = 0;
  prepareRowBgAndNoise(img, gray, &smooth, &localBg, &rawNoise, &noiseBias);

  struct AcPeak {
    float wScore = 0.0f;
    float rawScore = 0.0f;
    int dx = 0;
    int dy = 0;
    double fx = 0.0;
    double fy = 0.0;
  };

  auto computeAcPeaks = [&](const cv::Mat& srcDiffBgr, const cv::Mat& srcGray,
                            const cv::Mat& srcBg, int nBias, int rx0, int ry0, int rw, int rh,
                            int maxLX, int maxLY, int minLag, cv::Mat* outRawSc,
                            cv::Mat* outOvRatio, std::vector<AcPeak>* outPeaks) -> bool {
    outPeaks->clear();
    if (rw < 160 || rh < 160 || maxLX < minLag || maxLY < minLag) return false;

    // Exclude dark & mid-dark text characters (gp < 138, including gray subtitles) + 3px AA halo,
    // while leaving heavy translucent watermarks (gp ~ 158..250) completely visible.
    cv::Mat darkText = cv::Mat::zeros(rh, rw, CV_8U);
    for (int y = 0; y < rh; ++y) {
      const uchar* gp = srcGray.ptr<uchar>(ry0 + y) + rx0;
      uchar* dp = darkText.ptr<uchar>(y);
      for (int x = 0; x < rw; ++x) {
        if (gp[x] < 138) dp[x] = 255;
      }
    }
    cv::dilate(darkText, darkText, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));

    const int minRDelta = (nBias == 0) ? 2 : (nBias * 2 + 3);
    std::vector<int> candDeltas;
    candDeltas.reserve(32768);
    for (int y = 0; y < rh; y += 2) {
      const uchar* p = srcDiffBgr.ptr<uchar>(ry0 + y) + rx0 * 3;
      const uchar* bgp = srcBg.ptr<uchar>(ry0 + y) + rx0 * 3;
      const uchar* grd =
          (ry0 + y < guardDil5.rows) ? (guardDil5.ptr<uchar>(ry0 + y) + rx0) : nullptr;
      const uchar* dtp = darkText.ptr<uchar>(y);
      for (int x = 0; x < rw; x += 2) {
        if (dtp[x] != 0 || (grd && grd[x] != 0)) continue;
        const int dmax = std::max({std::max(0, (int)bgp[3 * x] - (int)p[3 * x]),
                                   std::max(0, (int)bgp[3 * x + 1] - (int)p[3 * x + 1]),
                                   std::max(0, (int)bgp[3 * x + 2] - (int)p[3 * x + 2])});
        if (dmax >= minRDelta && dmax <= 160) candDeltas.push_back(dmax);
      }
    }
    if (candDeltas.size() < 40) return false;
    const size_t i85 = (candDeltas.size() * 85) / 100;
    std::nth_element(candDeltas.begin(), candDeltas.begin() + (std::ptrdiff_t)i85,
                     candDeltas.end());
    // Adaptive saturation cap prevents a handful of high-contrast unmasked diagram/badge pixels
    // from dominating ac(0,0) when detecting ultra-faint watermarks (delta ~ 2..6).
    const float rCap = std::clamp((float)candDeltas[i85], 6.0f, 95.0f);

    cv::Mat R = cv::Mat::zeros(rh, rw, CV_32F);
    double sumR = 0.0;
    int candCount = 0;
    for (int y = 0; y < rh; ++y) {
      const uchar* p = srcDiffBgr.ptr<uchar>(ry0 + y) + rx0 * 3;
      const uchar* bgp = srcBg.ptr<uchar>(ry0 + y) + rx0 * 3;
      const uchar* grd =
          (ry0 + y < guardDil5.rows) ? (guardDil5.ptr<uchar>(ry0 + y) + rx0) : nullptr;
      const uchar* dtp = darkText.ptr<uchar>(y);
      float* rp = R.ptr<float>(y);
      for (int x = 0; x < rw; ++x) {
        if (dtp[x] != 0 || (grd && grd[x] != 0)) continue;
        const int db = std::max(0, (int)bgp[3 * x] - (int)p[3 * x]);
        const int dg = std::max(0, (int)bgp[3 * x + 1] - (int)p[3 * x + 1]);
        const int dr = std::max(0, (int)bgp[3 * x + 2] - (int)p[3 * x + 2]);
        const int dmax = std::max({db, dg, dr});
        if (dmax >= minRDelta && dmax <= 160) {
          const float rv = std::min(rCap, (float)dmax);
          rp[x] = rv;
          sumR += (double)rv;
          ++candCount;
        }
      }
    }
    if (candCount < 120) return false;
    R -= (float)(sumR / ((double)rw * (double)rh));

    const int dftW = cv::getOptimalDFTSize(rw + maxLX);
    const int dftH = cv::getOptimalDFTSize(rh + maxLY);
    cv::Mat padded = cv::Mat::zeros(dftH, dftW, CV_32F);
    R.copyTo(padded(cv::Rect(0, 0, rw, rh)));

    cv::Mat freq, power, ac;
    cv::dft(padded, freq, cv::DFT_COMPLEX_OUTPUT);
    cv::mulSpectrums(freq, freq, power, 0, true);
    cv::dft(power, ac, cv::DFT_INVERSE | cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);

    const float ac0 = ac.at<float>(0, 0);
    if (ac0 <= 1e-3f) return false;
    const float totalArea = (float)((double)rw * (double)rh);
    const float normBase = ac0 / totalArea;

    const int mapW = 2 * maxLX + 1;
    const int mapH = maxLY + 1;
    cv::Mat rawSc = cv::Mat::zeros(mapH, mapW, CV_32F);
    cv::Mat wSc = cv::Mat::zeros(mapH, mapW, CV_32F);
    cv::Mat ovRat = cv::Mat::zeros(mapH, mapW, CV_32F);
    const int minLagSq = minLag * minLag;

    for (int dy = 0; dy <= maxLY; ++dy) {
      float* rawRow = rawSc.ptr<float>(dy);
      float* wRow = wSc.ptr<float>(dy);
      float* ovRow = ovRat.ptr<float>(dy);
      const float* acRow = ac.ptr<float>(dy);
      for (int dx = -maxLX; dx <= maxLX; ++dx) {
        const int ix = dx + maxLX;
        const float ov = (float)(rw - std::abs(dx)) * (float)(rh - dy);
        const float ovr = ov / totalArea;
        ovRow[ix] = ovr;
        if (ovr < 0.14f) continue;
        const int rx = (dx >= 0) ? dx : (dftW + dx);
        const float rsc = (acRow[rx] / ov) / normBase;
        rawRow[ix] = rsc;
        // Avoid duplicate/edge peaks in the negative-dx strip near dy=0..2 (covered by dx > 0).
        if (dx * dx + dy * dy < minLagSq || (dy <= 2 && dx < minLag) || rsc <= 0.0f) continue;
        wRow[ix] = rsc * std::sqrt(std::clamp(ovr / 0.50f, 0.25f, 1.0f));
      }
    }

    cv::Mat dilW;
    cv::dilate(wSc, dilW, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(17, 17)));
    std::vector<AcPeak> rawPeaks;
    rawPeaks.reserve(128);
    for (int dy = 0; dy <= maxLY; ++dy) {
      const float* wRow = wSc.ptr<float>(dy);
      const float* dRow = dilW.ptr<float>(dy);
      const float* rRow = rawSc.ptr<float>(dy);
      for (int ix = 0; ix < mapW; ++ix) {
        const float ws = wRow[ix];
        if (ws >= 0.085f && ws >= dRow[ix] - 1e-7f) {
          const int dx = ix - maxLX;
          rawPeaks.push_back({ws, rRow[ix], dx, dy, (double)dx, (double)dy});
        }
      }
    }
    std::sort(rawPeaks.begin(), rawPeaks.end(),
              [](const AcPeak& a, const AcPeak& b) { return a.wScore > b.wScore; });

    for (const auto& cand : rawPeaks) {
      bool nearExisting = false;
      for (const auto& ex : *outPeaks) {
        if (std::abs(cand.dx - ex.dx) <= 8 && std::abs(cand.dy - ex.dy) <= 8) {
          nearExisting = true;
          break;
        }
      }
      if (nearExisting) continue;
      AcPeak pk = cand;
      const int ix = pk.dx + maxLX;
      const int iy = pk.dy;
      if (ix >= 1 && ix < mapW - 1) {
        const float sl = rawSc.at<float>(iy, ix - 1);
        const float sc = rawSc.at<float>(iy, ix);
        const float sr = rawSc.at<float>(iy, ix + 1);
        const float den = sl - 2.0f * sc + sr;
        if (std::fabs(den) > 1e-6f) {
          pk.fx += (double)std::clamp(0.5f * (sl - sr) / den, -0.5f, 0.5f);
        }
      }
      if (iy >= 1 && iy < mapH - 1) {
        const float su = rawSc.at<float>(iy - 1, ix);
        const float sc = rawSc.at<float>(iy, ix);
        const float sd = rawSc.at<float>(iy + 1, ix);
        const float den = su - 2.0f * sc + sd;
        if (std::fabs(den) > 1e-6f) {
          pk.fy += (double)std::clamp(0.5f * (su - sd) / den, -0.5f, 0.5f);
        }
      }
      outPeaks->push_back(pk);
      if (outPeaks->size() >= 40) break;
    }
    if (outRawSc) *outRawSc = rawSc;
    if (outOvRatio) *outOvRatio = ovRat;
    return !outPeaks->empty();
  };

  auto estimatePaintRgb = [](std::vector<uchar> darkIn[3], std::vector<uchar> darkOut[3],
                             const float peakD255[3], float outCWm[3], float outInkFloor[3]) {
    for (int c = 0; c < 3; ++c) {
      outCWm[c] = 0.0f;
      outInkFloor[c] = 0.0f;
    }
    if (darkOut[1].size() < 25) return;
    float fOut[3] = {0.0f, 0.0f, 0.0f};
    for (int c = 0; c < 3; ++c) {
      const size_t o20 = darkOut[c].size() / 5;
      std::nth_element(darkOut[c].begin(), darkOut[c].begin() + (std::ptrdiff_t)o20,
                       darkOut[c].end());
      fOut[c] = (float)darkOut[c][o20];
      outInkFloor[c] = fOut[c];
    }
    const float maxPeakD = std::max({peakD255[0], peakD255[1], peakD255[2]});
    if (darkIn[1].size() < 25 || maxPeakD < 5.0f) return;

    float fIn[3] = {0.0f, 0.0f, 0.0f};
    float maxDInk = 0.0f;
    for (int c = 0; c < 3; ++c) {
      const size_t i20 = darkIn[c].size() / 5;
      std::nth_element(darkIn[c].begin(), darkIn[c].begin() + (std::ptrdiff_t)i20,
                       darkIn[c].end());
      fIn[c] = (float)darkIn[c][i20];
      maxDInk = std::max(maxDInk, fIn[c] - fOut[c]);
    }
    if (maxDInk < 2.0f) return;

    float alphaPk = 0.0f;
    for (int c = 0; c < 3; ++c) {
      const float dInkC = std::max(0.0f, fIn[c] - fOut[c]);
      alphaPk = std::max(alphaPk, (peakD255[c] + dInkC) / std::max(30.0f, 255.0f - fOut[c]));
    }
    if (alphaPk < 0.03f || alphaPk > 0.80f) return;
    for (int c = 0; c < 3; ++c) {
      outCWm[c] = std::clamp(255.0f - peakD255[c] / alphaPk, 0.0f, 242.0f);
    }
  };

  const int detW = std::min(w, 1400);
  const int detH = std::min(h, 1400);
  const int ox = (w - detW) / 2;
  const int oy = (h > detH) ? std::min((h - detH) / 3, h - detH) : 0;
  const int maxLX = std::min((detW * 3) / 4, 960);
  const int maxLY = std::min((detH * 3) / 4, 680);
  // Keep minLag >= 46 on noisy/scanned images to reject single-row cell grid harmonics; allow 30
  // on clean digital images so fine diagonal hatch lines (step=24 -> period ~34) are captured.
  const int minLag0 = (rawNoise == 0) ? 30 : 48;

  cv::Mat rawSc1, ovRat1;
  std::vector<AcPeak> peaks1;
  const bool hasPeaks1 = computeAcPeaks(smooth, gray, localBg, noiseBias, ox, oy, detW, detH,
                                        maxLX, maxLY, minLag0, &rawSc1, &ovRat1, &peaks1);

  bool didStrip = false;
  int ySeam = h;
  int pyNom = 0;
  float cWmGlobal[3] = {0.0f, 0.0f, 0.0f};
  float inkFloorGlobal[3] = {0.0f, 0.0f, 0.0f};
  cv::Mat topOrigBgr, topOrigGray, topOrigSmooth, topOrigBg;

  // ---------------------------------------------------------------------------
  // Stage A: 1D Vertical Scroll-Stitched Fixed-Overlay Watermark Strip (0, Py)
  // ---------------------------------------------------------------------------
  if (hasPeaks1 && h >= 1600 && h * 5 >= w * 9) {
    auto col0Score = [&](int dy) -> float {
      if (dy < 50 || dy > maxLY) return 0.0f;
      float best = 0.0f;
      const float* rRow = rawSc1.ptr<float>(dy);
      const float* oRow = ovRat1.ptr<float>(dy);
      for (int dx = -2; dx <= 2; ++dx) {
        const int ix = dx + maxLX;
        if (ix >= 0 && ix < rawSc1.cols && oRow[ix] >= 0.14f) {
          best = std::max(best, rRow[ix]);
        }
      }
      return best;
    };

    float bestV0 = 0.0f;
    for (int dy = 50; dy <= maxLY; ++dy) bestV0 = std::max(bestV0, col0Score(dy));

    int pyInt = 0;
    if (bestV0 >= 0.24f) {
      for (int dy = 50; dy <= maxLY; ++dy) {
        if (col0Score(dy) >= bestV0 * 0.58f) {
          pyInt = dy;
          while (pyInt + 1 <= maxLY && col0Score(pyInt + 1) > col0Score(pyInt)) ++pyInt;
          break;
        }
      }
    }

    if (pyInt >= 50 && h >= pyInt * 10) {
      bool has2dH = false;
      for (const auto& pk : peaks1) {
        if (std::abs(pk.dy) <= 2 && pk.dx >= 50 && pk.rawScore >= bestV0 * 0.45f) {
          const int ix = pk.dx + maxLX;
          if (ix >= 0 && ix < rawSc1.cols && pyInt <= maxLY &&
              ovRat1.at<float>(pyInt, ix) >= 0.14f &&
              rawSc1.at<float>(pyInt, ix) >= bestV0 * 0.40f) {
            has2dH = true;
            break;
          }
        }
      }

      if (!has2dH) {
        double pyF = (double)pyInt;
        for (int k = std::max(1, maxLY / pyInt); k >= 1; --k) {
          const int yc = (int)std::lround(k * pyF);
          const int lo = std::max(50, yc - k - 2);
          const int hi = std::min(maxLY - 1, yc + k + 2);
          if (lo > hi) continue;
          int ym = lo;
          float bestH = col0Score(lo);
          for (int y = lo + 1; y <= hi; ++y) {
            const float s = col0Score(y);
            if (s > bestH) {
              bestH = s;
              ym = y;
            }
          }
          if (bestH >= bestV0 * 0.52f && ym >= 1 && ym < maxLY) {
            const float su = col0Score(ym - 1);
            const float sc = col0Score(ym);
            const float sd = col0Score(ym + 1);
            const float den = su - 2.0f * sc + sd;
            const double sub =
                (std::fabs(den) > 1e-6f)
                    ? (double)std::clamp(0.5f * (su - sd) / den, -0.5f, 0.5f)
                    : 0.0;
            pyF = ((double)ym + sub) / (double)k;
            if (std::fabs(pyF - std::round(pyF)) < 0.08) {
              pyF = std::round(pyF);
            }
            break;
          }
        }
        const bool fractionalPy = std::fabs(pyF - std::round(pyF)) >= 0.02;
        pyNom = std::max(50, (int)std::lround(pyF));
        const int tilesY = (int)std::floor((double)h / pyF);

        if (tilesY >= 10) {
          const int sStart = std::max(2, tilesY / 4);
          const int sEnd = tilesY - 2;
          std::vector<int> sampleTys;
          if (sEnd >= sStart) {
            const int targetN = std::min(29, sEnd - sStart + 1);
            for (int i = 0; i < targetN; ++i) {
              const int ty =
                  sStart + (targetN > 1 ? (i * (sEnd - sStart)) / (targetN - 1) : 0);
              if (sampleTys.empty() || sampleTys.back() != ty) sampleTys.push_back(ty);
            }
          }

          if (sampleTys.size() >= 6) {
            cv::Mat q25Mat = cv::Mat::zeros(pyNom, w, CV_8UC3);
            cv::Mat q45Mat = cv::Mat::zeros(pyNom, w, CV_8UC3);
            cv::Mat bgMedMat(pyNom, w, CV_8UC3, cv::Scalar(255, 255, 255));
            cv::Mat coreMask = cv::Mat::zeros(pyNom, w, CV_8U);
            const int minCoreA = std::max(4, noiseBias * 2 + 3);

            int bVals[32], gVals[32], rVals[32];
            uchar bgB[32], bgG[32], bgR[32];
            for (int v = 0; v < pyNom; ++v) {
              uchar* p25 = q25Mat.ptr<uchar>(v);
              uchar* p45 = q45Mat.ptr<uchar>(v);
              uchar* pBg = bgMedMat.ptr<uchar>(v);
              uchar* pCore = coreMask.ptr<uchar>(v);
              for (int u = 0; u < w; ++u) {
                int cnt = 0;
                int grdHits = 0;
                for (int ty : sampleTys) {
                  const int y = (int)std::lround((double)ty * pyF) + v;
                  if (y < 0 || y >= h) continue;
                  if (guard.at<uchar>(y, u) != 0) ++grdHits;
                  const uchar* p = smooth.ptr<uchar>(y) + 3 * u;
                  const uchar* bp = localBg.ptr<uchar>(y) + 3 * u;
                  bVals[cnt] = std::max(0, (int)bp[0] - (int)p[0]);
                  gVals[cnt] = std::max(0, (int)bp[1] - (int)p[1]);
                  rVals[cnt] = std::max(0, (int)bp[2] - (int)p[2]);
                  bgB[cnt] = bp[0];
                  bgG[cnt] = bp[1];
                  bgR[cnt] = bp[2];
                  if (++cnt >= 32) break;
                }
                if (cnt < 4 || grdHits * 2 >= cnt) continue;
                std::sort(bVals, bVals + cnt);
                std::sort(gVals, gVals + cnt);
                std::sort(rVals, rVals + cnt);
                const int q25 = cnt / 4;
                const int q45 = fractionalPy ? ((cnt * 68) / 100) : ((cnt * 45) / 100);
                const int db = bVals[q25], dg = gVals[q25], dr = rVals[q25];
                const int dmax = std::max({db, dg, dr});
                p25[3 * u] = (uchar)std::min(255, db);
                p25[3 * u + 1] = (uchar)std::min(255, dg);
                p25[3 * u + 2] = (uchar)std::min(255, dr);
                p45[3 * u] = (uchar)std::min(255, bVals[q45]);
                p45[3 * u + 1] = (uchar)std::min(255, gVals[q45]);
                p45[3 * u + 2] = (uchar)std::min(255, rVals[q45]);

                const int mid = cnt / 2;
                std::nth_element(bgB, bgB + mid, bgB + cnt);
                std::nth_element(bgG, bgG + mid, bgG + cnt);
                std::nth_element(bgR, bgR + mid, bgR + cnt);
                pBg[3 * u] = bgB[mid];
                pBg[3 * u + 1] = bgG[mid];
                pBg[3 * u + 2] = bgR[mid];

                if (dmax >= minCoreA && dmax <= 155) {
                  pCore[u] = 255;
                }
              }
            }

            for (int v = 0; v < pyNom; ++v) {
              uchar* pCore = coreMask.ptr<uchar>(v);
              int rNz = 0;
              for (int u = 0; u < w; ++u) {
                if (pCore[u] != 0) ++rNz;
              }
              if (rNz * 100 >= w * 82) std::fill(pCore, pCore + w, (uchar)0);
            }
            for (int u = 0; u < w; ++u) {
              int cNz = 0;
              for (int v = 0; v < pyNom; ++v) {
                if (coreMask.at<uchar>(v, u) != 0) ++cNz;
              }
              if (cNz * 100 >= pyNom * 82) {
                for (int v = 0; v < pyNom; ++v) coreMask.at<uchar>(v, u) = 0;
              }
            }

            std::vector<int> coreChA[3];
            for (int c = 0; c < 3; ++c) coreChA[c].reserve(4096);
            int maxCoreD = 0;
            for (int v = 0; v < pyNom; ++v) {
              const uchar* pCore = coreMask.ptr<uchar>(v);
              const uchar* p25 = q25Mat.ptr<uchar>(v);
              for (int u = 0; u < w; ++u) {
                if (pCore[u] == 0) continue;
                coreChA[0].push_back(p25[3 * u]);
                coreChA[1].push_back(p25[3 * u + 1]);
                coreChA[2].push_back(p25[3 * u + 2]);
                maxCoreD = std::max({maxCoreD, (int)p25[3 * u], (int)p25[3 * u + 1],
                                     (int)p25[3 * u + 2]});
              }
            }

            if (coreChA[0].size() >= 120 && maxCoreD >= std::max(6, noiseBias * 3 + 4) &&
                (double)coreChA[0].size() <= 0.40 * (double)w * (double)pyNom) {
              if (probeOnly) return true;

              float peakDA[3] = {0.0f, 0.0f, 0.0f};
              const size_t p90Idx = (coreChA[0].size() * 90) / 100;
              for (int c = 0; c < 3; ++c) {
                std::nth_element(coreChA[c].begin(), coreChA[c].begin() + (std::ptrdiff_t)p90Idx,
                                 coreChA[c].end());
                peakDA[c] = (float)coreChA[c][p90Idx];
              }

              cv::Mat coreDil3, coreDil7;
              cv::dilate(coreMask, coreDil3,
                         cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
              cv::dilate(coreMask, coreDil7,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));

              std::vector<uchar> darkIn[3], darkOut[3];
              for (int c = 0; c < 3; ++c) {
                darkIn[c].reserve(2048);
                darkOut[c].reserve(8192);
              }
              for (size_t si = 0; si < sampleTys.size(); ++si) {
                const int ty = sampleTys[si];
                for (int v = 0; v < pyNom; ++v) {
                  const int y = (int)std::lround((double)ty * pyF) + v;
                  if (y < 0 || y >= h) continue;
                  const uchar* gp = gray.ptr<uchar>(y);
                  const uchar* ip = img.ptr<uchar>(y);
                  const uchar* cp = coreMask.ptr<uchar>(v);
                  const uchar* dp7 = coreDil7.ptr<uchar>(v);
                  for (int u = 0; u < w; ++u) {
                    if (gp[u] >= 65) continue;
                    if (cp[u] != 0) {
                      for (int c = 0; c < 3; ++c) darkIn[c].push_back(ip[3 * u + c]);
                    } else if (si < 10 && dp7[u] == 0 && darkOut[0].size() < 8192) {
                      for (int c = 0; c < 3; ++c) darkOut[c].push_back(ip[3 * u + c]);
                    }
                  }
                }
              }
              estimatePaintRgb(darkIn, darkOut, peakDA, cWmGlobal, inkFloorGlobal);

              cv::Mat tmpl255 = cv::Mat::zeros(pyNom, w, CV_8UC3);
              cv::Mat subpxMask = cv::Mat::zeros(pyNom, w, CV_8U);
              for (int v = 0; v < pyNom; ++v) {
                const uchar* cp = coreMask.ptr<uchar>(v);
                const uchar* dp3 = coreDil3.ptr<uchar>(v);
                const uchar* dp7 = coreDil7.ptr<uchar>(v);
                const uchar* p25 = q25Mat.ptr<uchar>(v);
                const uchar* p45 = q45Mat.ptr<uchar>(v);
                const uchar* pBg = bgMedMat.ptr<uchar>(v);
                uchar* dst = tmpl255.ptr<uchar>(v);
                uchar* spm = subpxMask.ptr<uchar>(v);
                for (int u = 0; u < w; ++u) {
                  const uchar* srcD = nullptr;
                  if (cp[u] != 0) {
                    srcD = p25 + 3 * u;
                  } else if (dp7[u] != 0) {
                    const int f0 = p45[3 * u], f1 = p45[3 * u + 1], f2 = p45[3 * u + 2];
                    const int fmax = std::max({f0, f1, f2});
                    if (fractionalPy && dp3[u] != 0 && fmax >= 1 && fmax <= 155) {
                      srcD = p45 + 3 * u;
                      spm[u] = 255;
                    } else if (fmax >= 1 && fmax <= 12) {
                      srcD = p45 + 3 * u;
                      if (fractionalPy) spm[u] = 255;
                    }
                  }
                  if (!srcD) continue;
                  for (int c = 0; c < 3; ++c) {
                    const float sc =
                        (255.0f - cWmGlobal[c]) /
                        std::max(30.0f, (float)pBg[3 * u + c] - cWmGlobal[c]);
                    dst[3 * u + c] =
                        (uchar)std::clamp((int)std::lround((float)srcD[c] * sc), 0, 175);
                  }
                }
              }

              cv::Mat tmplDil3;
              cv::dilate(tmpl255, tmplDil3,
                         cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

              auto rowToStripV = [&](int y) -> int {
                int ty = (int)std::floor((double)y / pyF);
                int v = y - (int)std::lround((double)ty * pyF);
                if (v < 0) {
                  --ty;
                  v = y - (int)std::lround((double)ty * pyF);
                }
                return std::clamp(v, 0, pyNom - 1);
              };

              const int scanLen = std::min(h, std::max(pyNom * 16, 2000));
              std::vector<float> rowOk((size_t)scanLen, 1.0f);
              std::vector<uint8_t> rowHasCore((size_t)scanLen, 0);
              for (int y = 0; y < scanLen; ++y) {
                const int v = rowToStripV(y);
                const uchar* cp = coreMask.ptr<uchar>(v);
                const uchar* p25 = q25Mat.ptr<uchar>(v);
                const uchar* p = smooth.ptr<uchar>(y);
                const uchar* bp = localBg.ptr<uchar>(y);
                const uchar* gp = gray.ptr<uchar>(y);
                int tot = 0, hits = 0;
                for (int u = 0; u < w; ++u) {
                  if (cp[u] == 0) continue;
                  ++tot;
                  if (gp[u] < 135) {
                    ++hits;
                    continue;
                  }
                  const int act = std::max({std::max(0, (int)bp[3 * u] - (int)p[3 * u]),
                                            std::max(0, (int)bp[3 * u + 1] - (int)p[3 * u + 1]),
                                            std::max(0, (int)bp[3 * u + 2] - (int)p[3 * u + 2])});
                  const int ref =
                      std::max({(int)p25[3 * u], (int)p25[3 * u + 1], (int)p25[3 * u + 2]});
                  if (act >= ref - 8 && act <= ref + 22) ++hits;
                }
                if (tot > 0) {
                  rowHasCore[(size_t)y] = 1;
                  rowOk[(size_t)y] = (float)hits / (float)tot;
                }
              }

              ySeam = 0;
              for (int y = 0; y + pyNom <= scanLen; ++y) {
                float sumOk = 0.0f;
                int actRows = 0;
                for (int k = 0; k < pyNom; ++k) {
                  if (rowHasCore[(size_t)(y + k)]) {
                    sumOk += rowOk[(size_t)(y + k)];
                    ++actRows;
                  }
                }
                if (actRows > 0 && (sumOk / (float)actRows) >= 0.70f) {
                  ySeam = y;
                  while (ySeam < y + pyNom && rowHasCore[(size_t)ySeam] &&
                         rowOk[(size_t)ySeam] < 0.55f) {
                    ++ySeam;
                  }
                  break;
                }
              }

              if (ySeam > 0) {
                const int topSnapH = std::min(h, ySeam + pyNom);
                topOrigBgr = img(cv::Rect(0, 0, w, topSnapH)).clone();
                topOrigGray = gray(cv::Rect(0, 0, w, topSnapH)).clone();
                topOrigSmooth = smooth(cv::Rect(0, 0, w, topSnapH)).clone();
                topOrigBg = localBg(cv::Rect(0, 0, w, topSnapH)).clone();
              }

              cv::Mat stripDarkGuard;
              if (fractionalPy) {
                stripDarkGuard = cv::Mat::zeros(h, w, CV_8U);
                for (int y = ySeam; y < h; ++y) {
                  const uchar* gp = gray.ptr<uchar>(y);
                  uchar* dgp = stripDarkGuard.ptr<uchar>(y);
                  for (int x = 0; x < w; ++x) {
                    if (gp[x] < 140) dgp[x] = 255;
                  }
                }
                cv::dilate(stripDarkGuard, stripDarkGuard,
                           cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
              }

              int domAbsA = 0;
              for (int c = 1; c < 3; ++c) {
                if ((255.0f - cWmGlobal[c]) > (255.0f - cWmGlobal[domAbsA])) domAbsA = c;
              }
              const bool hasPaintA =
                  (cWmGlobal[0] > 1.0f || cWmGlobal[1] > 1.0f || cWmGlobal[2] > 1.0f);
              const float domDenomA = std::max(30.0f, 255.0f - cWmGlobal[domAbsA]);

              for (int y = ySeam; y < h; ++y) {
                const int v = rowToStripV(y);
                const uchar* tp = tmpl255.ptr<uchar>(v);
                const uchar* td3 = tmplDil3.ptr<uchar>(v);
                const uchar* spm = subpxMask.ptr<uchar>(v);
                const uchar* dgp = fractionalPy ? stripDarkGuard.ptr<uchar>(y) : nullptr;
                const uchar* gpRow = gray.ptr<uchar>(y);
                const uchar* grdpA = (y < guard.rows) ? guard.ptr<uchar>(y) : nullptr;
                uchar* p = img.ptr<uchar>(y);
                const uchar* bp = localBg.ptr<uchar>(y);
                for (int x = 0; x < w; ++x) {
                  if (grdpA && grdpA[x] != 0 && gpRow[x] >= 95) continue;
                  const uchar tb = tp[3 * x], tg = tp[3 * x + 1], tr = tp[3 * x + 2];
                  if ((tb | tg | tr) == 0) continue;
                  if (spm[x] != 0) {
                    if (dgp && dgp[x] != 0) continue;
                    const int ab = std::max(0, (int)bp[3 * x] - (int)p[3 * x]);
                    const int ag = std::max(0, (int)bp[3 * x + 1] - (int)p[3 * x + 1]);
                    const int ar = std::max(0, (int)bp[3 * x + 2] - (int)p[3 * x + 2]);
                    const int amx = std::max({ab, ag, ar});
                    const int dmx = std::max({(int)td3[3 * x], (int)td3[3 * x + 1],
                                              (int)td3[3 * x + 2]});
                    if (amx < 1 || amx > 155 || dmx == 0) continue;
                    const int aVec[3] = {ab, ag, ar};
                    bool hueOk = true;
                    for (int c = 0; c < 3; ++c) {
                      const float er = (float)td3[3 * x + c] / (float)dmx;
                      if (std::fabs((float)aVec[c] - (float)amx * er) >
                          std::max(4.0f, 0.30f * (float)amx)) {
                        hueOk = false;
                        break;
                      }
                    }
                    if (!hueOk) continue;
                  }
                  const uchar tArr[3] = {tb, tg, tr};
                  const float alphaDom = std::clamp((float)tArr[domAbsA] / domDenomA, 0.0f, 0.78f);
                  for (int c = 0; c < 3; ++c) {
                    if (!hasPaintA && tArr[c] == 0) continue;
                    const float orig = (float)p[3 * x + c];
                    const float bgC = (float)bp[3 * x + c];
                    const float denomC = std::max(30.0f, 255.0f - cWmGlobal[c]);
                    const float alpha =
                        (hasPaintA && denomC < 45.0f)
                            ? alphaDom
                            : std::clamp((float)tArr[c] / denomC, 0.0f, 0.78f);
                    if (alpha <= 1e-4f) continue;
                    const float cWmEff = cWmGlobal[c] * (bgC * (1.0f / 255.0f));
                    const bool isDarkInkPx = (gpRow[x] < 108 && orig < cWmEff);
                    const float rest =
                        (orig - alpha * cWmEff) / std::max(0.22f, 1.0f - alpha);
                    const float lo =
                        isDarkInkPx ? std::min(orig, inkFloorGlobal[c]) : orig;
                    const float hi =
                        isDarkInkPx ? orig : std::max(orig, bgC + (float)noiseBias);
                    p[3 * x + c] =
                        (uchar)std::clamp((int)std::lround(std::clamp(rest, lo, hi)), 0, 255);
                  }
                }
              }
              didStrip = true;
            }
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Stage B: Multi-Pass General Sub-Pixel 2D Bravais Lattice Removal (v1, v2)
  // ---------------------------------------------------------------------------
  if (didStrip && ySeam < 24) return true;

  bool any2dCleaned = false;
  const int maxPasses = (didStrip || probeOnly) ? 1 : 2;
  for (int passIdx = 0; passIdx < maxPasses; ++passIdx) {
    if (passIdx > 0) {
      cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
      prepareRowBgAndNoise(img, gray, &smooth, &localBg, &rawNoise, &noiseBias);
    }

    const cv::Mat s2Bgr = (didStrip && !topOrigBgr.empty()) ? topOrigBgr : img.clone();
    const cv::Mat s2Gray = (didStrip && !topOrigGray.empty()) ? topOrigGray : gray;
    const cv::Mat s2Smooth = (didStrip && !topOrigSmooth.empty()) ? topOrigSmooth : smooth;
    const cv::Mat s2Bg = (didStrip && !topOrigBg.empty()) ? topOrigBg : localBg;
    const int remH = s2Bgr.rows;
    const int applyH = didStrip ? remH : h;
    if (remH < 160 || applyH <= 0) break;

    cv::Mat rawSc2, ovRat2;
    std::vector<AcPeak> peaks2;
    int mlx2 = maxLX, mly2 = maxLY;
    bool ok2 = false;
    if (!didStrip && passIdx == 0) {
      rawSc2 = rawSc1;
      ovRat2 = ovRat1;
      peaks2 = peaks1;
      ok2 = hasPeaks1;
    } else {
      const int dw2 = std::min(w, 1600);
      const int dh2 = std::min(remH, 1400);
      const int ox2 = (w - dw2) / 2;
      const int oy2 = (remH - dh2) / 2;
      mlx2 = std::min((dw2 * 3) / 4, 1024);
      mly2 = std::min((dh2 * 3) / 4, 680);
      ok2 = computeAcPeaks(s2Smooth, s2Gray, s2Bg, noiseBias, ox2, oy2, dw2, dh2, mlx2, mly2,
                           minLag0, &rawSc2, &ovRat2, &peaks2);
    }
    if (!ok2 || peaks2.empty()) break;

    const float smax2 = peaks2.front().wScore;
    if (passIdx > 0 && smax2 < 0.20f) break;
    if (rawNoise >= 1 && smax2 < 0.14f) break;

    std::vector<AcPeak> cleanPks;
    cleanPks.reserve(peaks2.size());
    for (const auto& p : peaks2) {
      bool shadowed = false;
      for (const auto& po : peaks2) {
        const int ddx = p.dx - po.dx, ddy = p.dy - po.dy;
        if (po.wScore > p.wScore * 1.35f && ddx * ddx + ddy * ddy <= 48 * 48) {
          shadowed = true;
          break;
        }
      }
      if (!shadowed) cleanPks.push_back(p);
    }

    auto evalRawNeighborhood = [&](double qx, double qy, int rad) -> float {
      const int ix0 = (int)std::lround(qx);
      const int iy0 = (int)std::lround(qy);
      float best = -1.0f;
      for (int ky = -rad; ky <= rad; ++ky) {
        for (int kx = -rad; kx <= rad; ++kx) {
          int ix = ix0 + kx;
          int iy = iy0 + ky;
          if (iy < 0) {
            ix = -ix;
            iy = -iy;
          }
          if (iy > mly2 || std::abs(ix) > mlx2 || ix * ix + iy * iy < minLag0 * minLag0) continue;
          const float* oRow = ovRat2.ptr<float>(iy);
          if (oRow[ix + mlx2] < 0.14f) continue;
          best = std::max(best, rawSc2.ptr<float>(iy)[ix + mlx2]);
        }
      }
      return best;
    };

    std::vector<AcPeak> cand2;
    for (const auto& p : cleanPks) {
      if (p.wScore >= std::max(0.085f, smax2 * 0.32f)) cand2.push_back(p);
    }

    struct BasisCand {
      double score = 0.0;
      double v1x = 0.0, v1y = 0.0;
      double v2x = 0.0, v2y = 0.0;
    };
    std::vector<BasisCand> bases;
    auto tryPushBasis = [&](double x1, double y1, double x2, double y2) {
      const double det = std::fabs(x1 * y2 - y1 * x2);
      const double len1 = std::hypot(x1, y1), len2 = std::hypot(x2, y2);
      if (len1 < (double)minLag0 || len2 < (double)minLag0) return;
      const double minDetReq = (len1 < 48.0 || len2 < 48.0) ? 1024.0 : 4096.0;
      if (det < minDetReq || det > 450000.0 || det > 0.68 * (double)w * (double)remH) return;
      if (len1 > 1400.0 || len2 > 1400.0 || det < 0.22 * len1 * len2) return;

      const float s1 = std::max(0.0f, evalRawNeighborhood(x1, y1, 2));
      const float s2 = std::max(0.0f, evalRawNeighborhood(x2, y2, 2));
      if ((len1 < 48.0 || len2 < 48.0) && std::min(s1, s2) < 0.28f) return;
      const float h1 = evalRawNeighborhood(x1 + x2, y1 + y2, 3);
      const float h2 = evalRawNeighborhood(x1 - x2, y1 - y2, 3);
      const float h3 = evalRawNeighborhood(2.0 * x1, 2.0 * y1, 3);
      const float h4 = evalRawNeighborhood(2.0 * x2, 2.0 * y2, 3);
      const float maxH = std::max({h1, h2, h3, h4});
      if (maxH < std::max(0.085f, std::min(s1, s2) * 0.34f)) return;

      const double comb = ((double)s1 + (double)s2 + 0.5 * (double)maxH) /
                          (1.0 + 0.10 * std::log2(std::max(1.0, det / 8192.0)));
      for (auto& b : bases) {
        const double bdet = std::fabs(b.v1x * b.v2y - b.v1y * b.v2x);
        if (std::fabs(bdet - det) < det * 0.05 &&
            std::fabs(std::min(len1, len2) -
                      std::min(std::hypot(b.v1x, b.v1y), std::hypot(b.v2x, b.v2y))) < 6.0) {
          if (comb > b.score) b = {comb, x1, y1, x2, y2};
          return;
        }
      }
      bases.push_back({comb, x1, y1, x2, y2});
    };

    const float subPeakMin = std::max(0.14f, smax2 * 0.45f);
    for (size_t i = 0; i < cand2.size(); ++i) {
      for (size_t j = i + 1; j < cand2.size(); ++j) {
        double x1 = cand2[i].fx, y1 = cand2[i].fy;
        double x2 = cand2[j].fx, y2 = cand2[j].fy;
        for (int outer = 0; outer < 6; ++outer) {
          for (int it = 0; it < 12; ++it) {
            if (x2 * x2 + y2 * y2 < x1 * x1 + y1 * y1) {
              std::swap(x1, x2);
              std::swap(y1, y2);
            }
            const double l1 = x1 * x1 + y1 * y1;
            if (l1 < 1.0) break;
            const double k = std::round((x1 * x2 + y1 * y2) / l1);
            if (std::fabs(k) < 0.5) break;
            x2 -= k * x1;
            y2 -= k * y1;
          }
          tryPushBasis(x1, y1, x2, y2);

          const double subTests[6][4] = {
              {0.5 * (x1 + x2), 0.5 * (y1 + y2), x1, y1},
              {0.5 * (x1 - x2), 0.5 * (y1 - y2), x1, y1},
              {0.5 * x1, 0.5 * y1, x2, y2},
              {0.5 * x2, 0.5 * y2, x1, y1},
              {x1 / 3.0, y1 / 3.0, x2, y2},
              {x2 / 3.0, y2 / 3.0, x1, y1},
          };
          bool subdivided = false;
          for (const auto& st : subTests) {
            const double hx = st[0], hy = st[1], kx = st[2], ky = st[3];
            if (hx * hx + hy * hy < (double)(minLag0 * minLag0)) continue;
            if (std::fabs(hx * ky - hy * kx) < 1024.0) continue;
            if (evalRawNeighborhood(hx, hy, 3) < subPeakMin) continue;
            x1 = hx;
            y1 = hy;
            x2 = kx;
            y2 = ky;
            subdivided = true;
            break;
          }
          if (!subdivided) break;
        }
        tryPushBasis(x1, y1, x2, y2);
      }
    }
    std::sort(bases.begin(), bases.end(),
              [](const BasisCand& a, const BasisCand& b) { return a.score > b.score; });

    struct SelectedBasis2d {
      double energy = -1.0;
      double v1x = 0.0, v1y = 0.0, v2x = 0.0, v2y = 0.0, det = 0.0;
      double inv00 = 0.0, inv01 = 0.0, inv10 = 0.0, inv11 = 0.0;
      int minFx = 0, minFy = 0, tw = 0, th = 0;
      double xc = 0.0, yc = 0.0;
      std::vector<uint8_t> slotCnt;
      cv::Mat q25Mat, q70Mat, maxQ25Mat, maxQ70Mat, bgMedMat, core2d;
      std::vector<int> coreMaxVec, coreSingleChVec;
      std::vector<int> coreChVec[3];
    } bestB;

    const cv::Mat& sampleSrc = (rawNoise >= 1) ? s2Smooth : s2Bgr;
    const size_t maxTry = std::min<size_t>(probeOnly ? 4 : 6, bases.size());
    for (size_t bi = 0; bi < maxTry; ++bi) {
      double v1x = bases[bi].v1x, v1y = bases[bi].v1y;
      double v2x = bases[bi].v2x, v2y = bases[bi].v2y;
      double det = v1x * v2y - v1y * v2x;
      if (std::fabs(det) < 1024.0) continue;

      const double inv00_0 = v2y / det, inv01_0 = -v2x / det;
      const double inv10_0 = -v1y / det, inv11_0 = v1x / det;
      double s11 = 0.0, s12 = 0.0, s22 = 0.0;
      double bx1 = 0.0, by1 = 0.0, bx2 = 0.0, by2 = 0.0;
      int inliers = 0;
      for (const auto& pk : cleanPks) {
        for (int sgn = 1; sgn >= -1; sgn -= 2) {
          const double px = sgn * pk.fx, py = sgn * pk.fy;
          const double a = inv00_0 * px + inv01_0 * py;
          const double b = inv10_0 * px + inv11_0 * py;
          const int n1 = (int)std::lround(a);
          const int n2 = (int)std::lround(b);
          if ((n1 == 0 && n2 == 0) || std::abs(n1) > 4 || std::abs(n2) > 4) continue;
          const double ex = n1 * v1x + n2 * v2x;
          const double ey = n1 * v1y + n2 * v2y;
          if (std::hypot(ex - px, ey - py) <= 4.0) {
            const double wt = (double)pk.wScore * (double)pk.wScore;
            s11 += wt * n1 * n1;
            s12 += wt * n1 * n2;
            s22 += wt * n2 * n2;
            bx1 += wt * n1 * px;
            by1 += wt * n1 * py;
            bx2 += wt * n2 * px;
            by2 += wt * n2 * py;
            ++inliers;
            break;
          }
        }
      }
      const double lsDet = s11 * s22 - s12 * s12;
      if (inliers >= 3 && std::fabs(lsDet) > 1e-6) {
        v1x = (s22 * bx1 - s12 * bx2) / lsDet;
        v1y = (s22 * by1 - s12 * by2) / lsDet;
        v2x = (-s12 * bx1 + s11 * bx2) / lsDet;
        v2y = (-s12 * by1 + s11 * by2) / lsDet;
      }
      det = v1x * v2y - v1y * v2x;
      if (std::fabs(det) < 1024.0 || std::fabs(det) > 500000.0) continue;

      const double inv00 = v2y / det, inv01 = -v2x / det;
      const double inv10 = -v1y / det, inv11 = v1x / det;

      const int halfW = (int)std::ceil(0.5 * (std::fabs(v1x) + std::fabs(v2x))) + 2;
      const int halfH = (int)std::ceil(0.5 * (std::fabs(v1y) + std::fabs(v2y))) + 2;
      const int pad = 4;
      const int minFx = -halfW - pad;
      const int minFy = -halfH - pad;
      const int tw = 2 * (halfW + pad) + 1;
      const int th = 2 * (halfH + pad) + 1;
      if (tw <= 16 || th <= 16 || tw > 2200 || th > 2200 || (int64_t)tw * th > 1600000) continue;
      const int detSz = tw * th;

      const double xc = (double)w * 0.5;
      const double yc = (double)remH * 0.5;

      // Sample up to 16 occurrences per Wigner-Seitz cell (skipping only core 1-2px guard rules &
      // dark ink so small-count peripheral cells keep full tile counts).
      std::vector<uint8_t> slotCnt((size_t)detSz, 0);
      cv::Mat bufD(detSz, 16 * 3, CV_8U);
      cv::Mat bufBg(detSz, 16 * 3, CV_8U);

      const int sampleStepY = (remH > 2400) ? 2 : 1;
      for (int pass = 0; pass < sampleStepY; ++pass) {
        for (int y = pass; y < remH; y += sampleStepY) {
          const double dyc = (double)y - yc;
          double a = inv00 * (0.0 - xc) + inv01 * dyc;
          double b = inv10 * (0.0 - xc) + inv11 * dyc;
          const uchar* p = sampleSrc.ptr<uchar>(y);
          const uchar* bp = s2Bg.ptr<uchar>(y);
          const uchar* gp = s2Gray.ptr<uchar>(y);
          const uchar* gdp = (y < guard.rows) ? guard.ptr<uchar>(y) : nullptr;
          for (int x = 0; x < w; ++x, a += inv00, b += inv10) {
            if ((gdp && gdp[x] != 0) || gp[x] < 100) continue;
            const int bgLum = ((int)bp[3 * x] + (int)bp[3 * x + 1] * 2 + (int)bp[3 * x + 2]) >> 2;
            if (bgLum < 155) continue;
            const double n1 = std::floor(a + 0.5);
            const double n2 = std::floor(b + 0.5);
            const int fx = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x);
            const int fy = (int)std::lround(dyc - n1 * v1y - n2 * v2y);
            const int ux = fx - minFx;
            const int uy = fy - minFy;
            if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;
            const int idx = uy * tw + ux;
            const uint8_t sc = slotCnt[(size_t)idx];
            if (sc >= 16) continue;
            uchar* dp = bufD.ptr<uchar>(idx) + (int)sc * 3;
            uchar* bgp = bufBg.ptr<uchar>(idx) + (int)sc * 3;
            dp[0] = (uchar)std::max(0, (int)bp[3 * x] - (int)p[3 * x]);
            dp[1] = (uchar)std::max(0, (int)bp[3 * x + 1] - (int)p[3 * x + 1]);
            dp[2] = (uchar)std::max(0, (int)bp[3 * x + 2] - (int)p[3 * x + 2]);
            bgp[0] = bp[3 * x];
            bgp[1] = bp[3 * x + 1];
            bgp[2] = bp[3 * x + 2];
            slotCnt[(size_t)idx] = (uint8_t)(sc + 1);
          }
        }
      }

      cv::Mat q25Mat = cv::Mat::zeros(th, tw, CV_8UC3);
      cv::Mat q70Mat = cv::Mat::zeros(th, tw, CV_8UC3);
      cv::Mat maxQ25Mat = cv::Mat::zeros(th, tw, CV_8U);
      cv::Mat maxQ70Mat = cv::Mat::zeros(th, tw, CV_8U);
      cv::Mat bgMedMat(th, tw, CV_8UC3, cv::Scalar(255, 255, 255));
      cv::Mat core2d = cv::Mat::zeros(th, tw, CV_8U);

      uchar cB[16], cG[16], cR[16], cMx[16], mB[16], mG[16], mR[16];
      for (int uy = 0; uy < th; ++uy) {
        uchar* p25 = q25Mat.ptr<uchar>(uy);
        uchar* p70 = q70Mat.ptr<uchar>(uy);
        uchar* pm25 = maxQ25Mat.ptr<uchar>(uy);
        uchar* pm70 = maxQ70Mat.ptr<uchar>(uy);
        uchar* pBg = bgMedMat.ptr<uchar>(uy);
        uchar* pCore = core2d.ptr<uchar>(uy);
        for (int ux = 0; ux < tw; ++ux) {
          const int idx = uy * tw + ux;
          const int cnt = (int)slotCnt[(size_t)idx];
          if (cnt < 2) continue;
          const uchar* dp = bufD.ptr<uchar>(idx);
          const uchar* bgp = bufBg.ptr<uchar>(idx);
          for (int s = 0; s < cnt; ++s) {
            cB[s] = dp[3 * s];
            cG[s] = dp[3 * s + 1];
            cR[s] = dp[3 * s + 2];
            cMx[s] = std::max({cB[s], cG[s], cR[s]});
            mB[s] = bgp[3 * s];
            mG[s] = bgp[3 * s + 1];
            mR[s] = bgp[3 * s + 2];
          }
          std::sort(cB, cB + cnt);
          std::sort(cG, cG + cnt);
          std::sort(cR, cR + cnt);
          std::sort(cMx, cMx + cnt);
          const int qIdx = (cnt >= 4) ? (cnt / 4) : 0;
          const int db = cB[qIdx], dg = cG[qIdx], dr = cR[qIdx];
          const int dmxQ = cMx[qIdx];
          p25[3 * ux] = (uchar)db;
          p25[3 * ux + 1] = (uchar)dg;
          p25[3 * ux + 2] = (uchar)dr;
          pm25[ux] = (uchar)dmxQ;

          int nonInkCnt = 0;
          while (nonInkCnt < cnt && cMx[nonInkCnt] <= 155) ++nonInkCnt;
          const int useCnt = (nonInkCnt >= 2) ? nonInkCnt : cnt;
          const int q70 = std::min(useCnt - 1, (useCnt * 70) / 100);
          p70[3 * ux] = cB[q70];
          p70[3 * ux + 1] = cG[q70];
          p70[3 * ux + 2] = cR[q70];
          pm70[ux] = cMx[q70];

          const int mid = cnt / 2;
          std::nth_element(mB, mB + mid, mB + cnt);
          std::nth_element(mG, mG + mid, mG + cnt);
          std::nth_element(mR, mR + mid, mR + cnt);
          pBg[3 * ux] = mB[mid];
          pBg[3 * ux + 1] = mG[mid];
          pBg[3 * ux + 2] = mR[mid];

          int minReq = 4;
          if (rawNoise == 0 && noiseBias == 0) {
            minReq = (passIdx > 0) ? 4 : ((cnt <= 2) ? 4 : 2);
          } else {
            minReq = std::max(5, noiseBias * 2 + 3);
            if (cnt == 2) minReq += 4;
          }
          if (dmxQ >= minReq && dmxQ <= 160) {
            pCore[ux] = 255;
          }
        }
      }

      for (int uy = 0; uy < th; ++uy) {
        uchar* pCore = core2d.ptr<uchar>(uy);
        int rNz = 0, rVal = 0;
        for (int ux = 0; ux < tw; ++ux) {
          if (slotCnt[(size_t)(uy * tw + ux)] >= 2) ++rVal;
          if (pCore[ux] != 0) ++rNz;
        }
        if (rVal >= 24 && rNz * 100 >= rVal * 94) std::fill(pCore, pCore + tw, (uchar)0);
      }
      for (int ux = 0; ux < tw; ++ux) {
        int cNz = 0, cVal = 0;
        for (int uy = 0; uy < th; ++uy) {
          if (slotCnt[(size_t)(uy * tw + ux)] >= 2) ++cVal;
          if (core2d.at<uchar>(uy, ux) != 0) ++cNz;
        }
        if (cVal >= 24 && cNz * 100 >= cVal * 94) {
          for (int uy = 0; uy < th; ++uy) core2d.at<uchar>(uy, ux) = 0;
        }
      }

      std::vector<int> coreMaxVec, coreSingleChVec;
      std::vector<int> coreChVec[3];
      coreMaxVec.reserve(2048);
      coreSingleChVec.reserve(2048);
      for (int c = 0; c < 3; ++c) coreChVec[c].reserve(2048);
      int maxCoreD2 = 0;
      for (int uy = 0; uy < th; ++uy) {
        const uchar* pCore = core2d.ptr<uchar>(uy);
        const uchar* p25 = q25Mat.ptr<uchar>(uy);
        const uchar* pm25 = maxQ25Mat.ptr<uchar>(uy);
        for (int ux = 0; ux < tw; ++ux) {
          if (pCore[ux] == 0) continue;
          const int mAll = (int)pm25[ux];
          const int mSingle =
              std::max({(int)p25[3 * ux], (int)p25[3 * ux + 1], (int)p25[3 * ux + 2]});
          coreMaxVec.push_back(mAll);
          coreSingleChVec.push_back(mSingle);
          coreChVec[0].push_back(p25[3 * ux]);
          coreChVec[1].push_back(p25[3 * ux + 1]);
          coreChVec[2].push_back(p25[3 * ux + 2]);
          maxCoreD2 = std::max(maxCoreD2, mAll);
        }
      }
      int minPeakD2 = (rawNoise == 0 && noiseBias == 0) ? 4 : std::max(10, noiseBias * 3 + 6);
      if (passIdx > 0) minPeakD2 = std::max(minPeakD2, 9);
      const size_t minCoreCount =
          (rawNoise >= 1) ? 70 : ((std::fabs(det) < 8000.0) ? 14 : 24);
      if (coreMaxVec.size() < minCoreCount || maxCoreD2 < minPeakD2 ||
          (double)coreMaxVec.size() > 0.42 * std::fabs(det)) {
        continue;
      }

      {
        int xSectorHits[6] = {0, 0, 0, 0, 0, 0};
        int ySectorHits[6] = {0, 0, 0, 0, 0, 0};
        int predTot = 0, predHit = 0;
        const int vStep = 2;
        const int hitThr = (rawNoise == 0 && noiseBias == 0) ? 2 : std::max(4, noiseBias * 2 + 1);
        for (int y = 0; y < remH; y += vStep) {
          const double dyc = (double)y - yc;
          double a = inv00 * (0.0 - xc) + inv01 * dyc;
          double b = inv10 * (0.0 - xc) + inv11 * dyc;
          const uchar* p = sampleSrc.ptr<uchar>(y);
          const uchar* bp = s2Bg.ptr<uchar>(y);
          const uchar* gp = s2Gray.ptr<uchar>(y);
          const uchar* gdp = (y < guardDil3.rows) ? guardDil3.ptr<uchar>(y) : nullptr;
          const int sy = std::min(5, (y * 6) / remH);
          for (int x = 0; x < w; x += vStep, a += inv00 * vStep, b += inv10 * vStep) {
            if ((gdp && gdp[x] != 0) || gp[x] < 120) continue;
            const int bgLum = ((int)bp[3 * x] + (int)bp[3 * x + 1] * 2 + (int)bp[3 * x + 2]) >> 2;
            if (bgLum < 155) continue;
            const double n1 = std::floor(a + 0.5);
            const double n2 = std::floor(b + 0.5);
            const int ux = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x) - minFx;
            const int uy = (int)std::lround(dyc - n1 * v1y - n2 * v2y) - minFy;
            if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;
            if (core2d.at<uchar>(uy, ux) == 0) continue;
            ++predTot;
            const int actD = std::max({std::max(0, (int)bp[3 * x] - (int)p[3 * x]),
                                       std::max(0, (int)bp[3 * x + 1] - (int)p[3 * x + 1]),
                                       std::max(0, (int)bp[3 * x + 2] - (int)p[3 * x + 2])});
            if (actD >= hitThr) {
              ++predHit;
              ++xSectorHits[std::min(5, (x * 6) / w)];
              ++ySectorHits[sy];
            }
          }
        }
        int activeX = 0, activeY = 0;
        for (int s = 0; s < 6; ++s) {
          if (xSectorHits[s] >= 3) ++activeX;
          if (ySectorHits[s] >= 3) ++activeY;
        }
        if (predTot < 20 || (double)predHit / (double)predTot < 0.48 || activeX < 3 ||
            activeY < 3) {
          continue;
        }
        if (probeOnly) return true;

        double sumCoreDelta = 0.0;
        for (int mv : coreMaxVec) sumCoreDelta += (double)mv;
        const double hitRate = (double)predHit / (double)predTot;
        const double energy =
            (sumCoreDelta / std::fabs(det)) * hitRate * std::sqrt(hitRate) /
            (1.0 + 0.08 * std::log2(std::max(1.0, std::fabs(det) / 8192.0)));
        if (energy > bestB.energy) {
          bestB.energy = energy;
          bestB.v1x = v1x;
          bestB.v1y = v1y;
          bestB.v2x = v2x;
          bestB.v2y = v2y;
          bestB.det = det;
          bestB.inv00 = inv00;
          bestB.inv01 = inv01;
          bestB.inv10 = inv10;
          bestB.inv11 = inv11;
          bestB.minFx = minFx;
          bestB.minFy = minFy;
          bestB.tw = tw;
          bestB.th = th;
          bestB.xc = xc;
          bestB.yc = yc;
          bestB.slotCnt = std::move(slotCnt);
          bestB.q25Mat = q25Mat;
          bestB.q70Mat = q70Mat;
          bestB.maxQ25Mat = maxQ25Mat;
          bestB.maxQ70Mat = maxQ70Mat;
          bestB.bgMedMat = bgMedMat;
          bestB.core2d = core2d;
          bestB.coreMaxVec = std::move(coreMaxVec);
          bestB.coreSingleChVec = std::move(coreSingleChVec);
          for (int c = 0; c < 3; ++c) bestB.coreChVec[c] = std::move(coreChVec[c]);
        }
      }
    }
    if (bestB.energy <= 0.0) break;

    {
      const double v1x = bestB.v1x, v1y = bestB.v1y;
      const double v2x = bestB.v2x, v2y = bestB.v2y;
      const double inv00 = bestB.inv00, inv01 = bestB.inv01;
      const double inv10 = bestB.inv10, inv11 = bestB.inv11;
      const int minFx = bestB.minFx, minFy = bestB.minFy;
      const int tw = bestB.tw, th = bestB.th;
      const double xc = bestB.xc, yc = bestB.yc;
      const auto& slotCnt = bestB.slotCnt;
      const cv::Mat& q25Mat = bestB.q25Mat;
      const cv::Mat& q70Mat = bestB.q70Mat;
      const cv::Mat& maxQ25Mat = bestB.maxQ25Mat;
      const cv::Mat& maxQ70Mat = bestB.maxQ70Mat;
      const cv::Mat& bgMedMat = bestB.bgMedMat;
      cv::Mat core2d = bestB.core2d;
      auto& coreMaxVec = bestB.coreMaxVec;
      auto& coreSingleChVec = bestB.coreSingleChVec;
      auto* coreChVec = bestB.coreChVec;

      const size_t midCore = coreMaxVec.size() / 2;
      const size_t p90Core = (coreMaxVec.size() * 90) / 100;
      std::nth_element(coreMaxVec.begin(), coreMaxVec.begin() + (std::ptrdiff_t)midCore,
                       coreMaxVec.end());
      const int medMaxAll = coreMaxVec[midCore];
      std::nth_element(coreMaxVec.begin(), coreMaxVec.begin() + (std::ptrdiff_t)p90Core,
                       coreMaxVec.end());
      const float peakMaxD255 = std::max(4.0f, (float)coreMaxVec[p90Core]);

      std::nth_element(coreSingleChVec.begin(), coreSingleChVec.begin() + (std::ptrdiff_t)midCore,
                       coreSingleChVec.end());
      const int medMaxSingle = coreSingleChVec[midCore];
      const bool isGradientHue = (medMaxAll >= 8 && (float)medMaxAll > 1.28f * (float)medMaxSingle);

      float peakCh255[3] = {0.0f, 0.0f, 0.0f};
      for (int c = 0; c < 3; ++c) {
        std::nth_element(coreChVec[c].begin(), coreChVec[c].begin() + (std::ptrdiff_t)p90Core,
                         coreChVec[c].end());
        peakCh255[c] = (float)coreChVec[c][p90Core];
      }

      float cWm2[3] = {cWmGlobal[0], cWmGlobal[1], cWmGlobal[2]};
      float inkFloor2[3] = {inkFloorGlobal[0], inkFloorGlobal[1], inkFloorGlobal[2]};
      if (!didStrip && !isGradientHue) {
        cv::Mat preRing7;
        cv::dilate(core2d, preRing7, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
        std::vector<uchar> darkIn2[3], darkOut2[3];
        for (int c = 0; c < 3; ++c) {
          darkIn2[c].reserve(2048);
          darkOut2[c].reserve(8192);
        }
        const int probeH = std::min(remH, 1600);
        for (int y = 0; y < probeH; ++y) {
          const double dyc = (double)y - yc;
          double a = inv00 * (0.0 - xc) + inv01 * dyc;
          double b = inv10 * (0.0 - xc) + inv11 * dyc;
          const uchar* gp = s2Gray.ptr<uchar>(y);
          const uchar* ip = s2Bgr.ptr<uchar>(y);
          for (int x = 0; x < w; ++x, a += inv00, b += inv10) {
            if (gp[x] >= 65) continue;
            const double n1 = std::floor(a + 0.5);
            const double n2 = std::floor(b + 0.5);
            const int ux = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x) - minFx;
            const int uy = (int)std::lround(dyc - n1 * v1y - n2 * v2y) - minFy;
            if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;
            if (core2d.at<uchar>(uy, ux) != 0 && (int)maxQ25Mat.at<uchar>(uy, ux) >= medMaxAll) {
              for (int c = 0; c < 3; ++c) darkIn2[c].push_back(ip[3 * x + c]);
            } else if (preRing7.at<uchar>(uy, ux) == 0 && darkOut2[0].size() < 8192) {
              for (int c = 0; c < 3; ++c) darkOut2[c].push_back(ip[3 * x + c]);
            }
          }
        }
        estimatePaintRgb(darkIn2, darkOut2, peakCh255, cWm2, inkFloor2);
      } else if (isGradientHue) {
        cWm2[0] = cWm2[1] = cWm2[2] = 0.0f;
      }

      cv::Mat coreT255 = cv::Mat::zeros(th, tw, CV_8UC3);
      cv::Mat q70T255 = cv::Mat::zeros(th, tw, CV_8UC3);
      cv::Mat maxCoreT255 = cv::Mat::zeros(th, tw, CV_8U);
      cv::Mat maxQ70T255 = cv::Mat::zeros(th, tw, CV_8U);
      for (int uy = 0; uy < th; ++uy) {
        const uchar* pCore = core2d.ptr<uchar>(uy);
        const uchar* p25 = q25Mat.ptr<uchar>(uy);
        const uchar* p70 = q70Mat.ptr<uchar>(uy);
        const uchar* pm25 = maxQ25Mat.ptr<uchar>(uy);
        const uchar* pm70 = maxQ70Mat.ptr<uchar>(uy);
        const uchar* pBg = bgMedMat.ptr<uchar>(uy);
        uchar* dc = coreT255.ptr<uchar>(uy);
        uchar* dq = q70T255.ptr<uchar>(uy);
        uchar* dmc = maxCoreT255.ptr<uchar>(uy);
        uchar* dmq = maxQ70T255.ptr<uchar>(uy);
        for (int ux = 0; ux < tw; ++ux) {
          if (slotCnt[(size_t)(uy * tw + ux)] < 2) continue;
          const float bgMax =
              (float)std::max({(int)pBg[3 * ux], (int)pBg[3 * ux + 1], (int)pBg[3 * ux + 2]});
          const float scMax = 255.0f / std::max(30.0f, bgMax);
          if (pCore[ux] != 0) {
            dmc[ux] = (uchar)std::clamp((int)std::lround((float)pm25[ux] * scMax), 0, 175);
          }
          dmq[ux] = (uchar)std::clamp((int)std::lround((float)pm70[ux] * scMax), 0, 175);
          for (int c = 0; c < 3; ++c) {
            const float sc =
                (255.0f - cWm2[c]) / std::max(30.0f, (float)pBg[3 * ux + c] - cWm2[c]);
            if (pCore[ux] != 0) {
              dc[3 * ux + c] =
                  (uchar)std::clamp((int)std::lround((float)p25[3 * ux + c] * sc), 0, 175);
            }
            dq[3 * ux + c] =
                (uchar)std::clamp((int)std::lround((float)p70[3 * ux + c] * sc), 0, 175);
          }
        }
      }

      for (int uy = 0; uy < th; ++uy) {
        const double fy = (double)(uy + minFy);
        uchar* pCore = core2d.ptr<uchar>(uy);
        uchar* dc = coreT255.ptr<uchar>(uy);
        uchar* dq = q70T255.ptr<uchar>(uy);
        uchar* dmc = maxCoreT255.ptr<uchar>(uy);
        uchar* dmq = maxQ70T255.ptr<uchar>(uy);
        for (int ux = 0; ux < tw; ++ux) {
          if (slotCnt[(size_t)(uy * tw + ux)] >= 2) continue;
          const double fx = (double)(ux + minFx);
          const double a = inv00 * fx + inv01 * fy;
          const double b = inv10 * fx + inv11 * fy;
          const double n1 = std::floor(a + 0.5);
          const double n2 = std::floor(b + 0.5);
          if (n1 == 0.0 && n2 == 0.0) continue;
          const int wx = (int)std::lround(fx - n1 * v1x - n2 * v2x) - minFx;
          const int wy = (int)std::lround(fy - n1 * v1y - n2 * v2y) - minFy;
          if ((unsigned)wx < (unsigned)tw && (unsigned)wy < (unsigned)th &&
              slotCnt[(size_t)(wy * tw + wx)] >= 2) {
            pCore[ux] = core2d.at<uchar>(wy, wx);
            dmc[ux] = maxCoreT255.at<uchar>(wy, wx);
            dmq[ux] = maxQ70T255.at<uchar>(wy, wx);
            const uchar* scP = coreT255.ptr<uchar>(wy) + 3 * wx;
            const uchar* sqP = q70T255.ptr<uchar>(wy) + 3 * wx;
            for (int c = 0; c < 3; ++c) {
              dc[3 * ux + c] = scP[c];
              dq[3 * ux + c] = sqP[c];
            }
          }
        }
      }

      cv::Mat ring3, ring7, coreDil3T255, coreDil7T255, maxCoreDil3;
      cv::dilate(core2d, ring3, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
      cv::dilate(core2d, ring7, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
      cv::dilate(coreT255, coreDil3T255,
                 cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
      cv::dilate(coreT255, coreDil7T255,
                 cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
      cv::dilate(maxCoreT255, maxCoreDil3,
                 cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

      cv::Mat darkGuard = cv::Mat::zeros(applyH, w, CV_8U);
      for (int y = 0; y < applyH; ++y) {
        const uchar* gp = s2Gray.ptr<uchar>(y);
        uchar* dp = darkGuard.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
          if (gp[x] < 145) dp[x] = 255;
        }
      }
      cv::dilate(darkGuard, darkGuard, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

      constexpr int kGridN = 12;
      cv::Mat gradRatioField;
      if (isGradientHue) {
        cv::Mat gridSum = cv::Mat::zeros(kGridN, kGridN, CV_32FC3);
        cv::Mat gridWt = cv::Mat::zeros(kGridN, kGridN, CV_32F);
        for (int y = 0; y < applyH; y += 2) {
          const double dyc = (double)y - yc;
          double a = inv00 * (0.0 - xc) + inv01 * dyc;
          double b = inv10 * (0.0 - xc) + inv11 * dyc;
          const uchar* sp = sampleSrc.ptr<uchar>(y);
          const uchar* bp = s2Bg.ptr<uchar>(y);
          const uchar* dgp = darkGuard.ptr<uchar>(y);
          const int gy = std::min(kGridN - 1, (y * kGridN) / applyH);
          for (int x = 0; x < w; x += 2, a += inv00 * 2.0, b += inv10 * 2.0) {
            if (dgp[x] != 0) continue;
            const double n1 = std::floor(a + 0.5);
            const double n2 = std::floor(b + 0.5);
            const int ux = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x) - minFx;
            const int uy = (int)std::lround(dyc - n1 * v1y - n2 * v2y) - minFy;
            if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;
            if (core2d.at<uchar>(uy, ux) == 0) continue;
            const float db = (float)std::max(0, (int)bp[3 * x] - (int)sp[3 * x]);
            const float dg = (float)std::max(0, (int)bp[3 * x + 1] - (int)sp[3 * x + 1]);
            const float dr = (float)std::max(0, (int)bp[3 * x + 2] - (int)sp[3 * x + 2]);
            const float dm = std::max({db, dg, dr});
            if (dm < 4.0f) continue;
            const int gx = std::min(kGridN - 1, (x * kGridN) / w);
            gridSum.at<cv::Vec3f>(gy, gx) += cv::Vec3f(db, dg, dr);
            gridWt.at<float>(gy, gx) += 1.0f;
          }
        }
        cv::Vec3f globalSum(1.0f, 1.0f, 1.0f);
        for (int gy = 0; gy < kGridN; ++gy) {
          for (int gx = 0; gx < kGridN; ++gx) {
            if (gridWt.at<float>(gy, gx) > 0.0f) globalSum += gridSum.at<cv::Vec3f>(gy, gx);
          }
        }
        for (int it = 0; it < 3; ++it) {
          cv::Mat nextSum = gridSum.clone(), nextWt = gridWt.clone();
          for (int gy = 0; gy < kGridN; ++gy) {
            for (int gx = 0; gx < kGridN; ++gx) {
              if (gridWt.at<float>(gy, gx) > 0.0f) continue;
              cv::Vec3f ns(0, 0, 0);
              float nw = 0.0f;
              for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                  const int ny = std::clamp(gy + dy, 0, kGridN - 1);
                  const int nx = std::clamp(gx + dx, 0, kGridN - 1);
                  if (gridWt.at<float>(ny, nx) > 0.0f) {
                    ns += gridSum.at<cv::Vec3f>(ny, nx);
                    nw += gridWt.at<float>(ny, nx);
                  }
                }
              }
              if (nw > 0.0f) {
                nextSum.at<cv::Vec3f>(gy, gx) = ns;
                nextWt.at<float>(gy, gx) = nw;
              }
            }
          }
          gridSum = nextSum;
          gridWt = nextWt;
        }
        cv::GaussianBlur(gridSum, gridSum, cv::Size(3, 3), 0.8);
        gradRatioField = cv::Mat(kGridN, kGridN, CV_32FC3);
        for (int gy = 0; gy < kGridN; ++gy) {
          for (int gx = 0; gx < kGridN; ++gx) {
            cv::Vec3f v =
                (gridWt.at<float>(gy, gx) > 0.0f) ? gridSum.at<cv::Vec3f>(gy, gx) : globalSum;
            const float vm = std::max({1.0f, v[0], v[1], v[2]});
            gradRatioField.at<cv::Vec3f>(gy, gx) = cv::Vec3f(v[0] / vm, v[1] / vm, v[2] / vm);
          }
        }
        cv::resize(gradRatioField, gradRatioField, cv::Size(w, applyH), 0, 0, cv::INTER_LINEAR);
      }

      cv::Mat darkCellBg, whiteTextGuard;
      bool hasDarkHeaderWm = false;
      float whiteOnDarkScale = 0.0f;
      if (!didStrip) {
        cv::morphologyEx(s2Smooth(cv::Rect(0, 0, w, applyH)), darkCellBg, cv::MORPH_OPEN,
                         cv::getStructuringElement(cv::MORPH_RECT, cv::Size(55, 1)));
        whiteTextGuard = cv::Mat::zeros(applyH, w, CV_8U);
        int darkCellPx = 0;
        for (int y = 0; y < applyH; ++y) {
          const uchar* gp = s2Gray.ptr<uchar>(y);
          const uchar* dbp = darkCellBg.ptr<uchar>(y);
          uchar* wtp = whiteTextGuard.ptr<uchar>(y);
          for (int x = 0; x < w; ++x) {
            if (gp[x] >= 212) wtp[x] = 255;
            const int dLum = ((int)dbp[3 * x] + (int)dbp[3 * x + 1] * 2 + (int)dbp[3 * x + 2]) >> 2;
            if (dLum < 125) ++darkCellPx;
          }
        }
        if (darkCellPx >= 400) {
          cv::dilate(whiteTextGuard, whiteTextGuard,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
          std::vector<float> wAlphas;
          wAlphas.reserve(1024);
          for (int y = 0; y < applyH; ++y) {
            const double dyc = (double)y - yc;
            double a = inv00 * (0.0 - xc) + inv01 * dyc;
            double b = inv10 * (0.0 - xc) + inv11 * dyc;
            const uchar* sp = s2Bgr.ptr<uchar>(y);
            const uchar* dbp = darkCellBg.ptr<uchar>(y);
            const uchar* wtp = whiteTextGuard.ptr<uchar>(y);
            for (int x = 0; x < w; ++x, a += inv00, b += inv10) {
              if (wtp[x] != 0) continue;
              const int dLum =
                  ((int)dbp[3 * x] + (int)dbp[3 * x + 1] * 2 + (int)dbp[3 * x + 2]) >> 2;
              if (dLum >= 125) continue;
              const double n1 = std::floor(a + 0.5);
              const double n2 = std::floor(b + 0.5);
              const int ux = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x) - minFx;
              const int uy = (int)std::lround(dyc - n1 * v1y - n2 * v2y) - minFy;
              if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;
              const uchar mc = maxCoreT255.at<uchar>(uy, ux);
              if (mc < (uchar)(peakMaxD255 * 0.5f)) continue;
              const int sLum = ((int)sp[3 * x] + (int)sp[3 * x + 1] * 2 + (int)sp[3 * x + 2]) >> 2;
              if (sLum > dLum + 4) {
                const float wNorm = (float)mc / peakMaxD255;
                const float aObs =
                    (float)(sLum - dLum) / (std::max(30.0f, 255.0f - (float)dLum) * wNorm);
                wAlphas.push_back(std::clamp(aObs, 0.0f, 0.85f));
              }
            }
          }
          if (wAlphas.size() >= 24) {
            const size_t i60 = (wAlphas.size() * 60) / 100;
            std::nth_element(wAlphas.begin(), wAlphas.begin() + (std::ptrdiff_t)i60, wAlphas.end());
            if (wAlphas[i60] >= 0.05f) {
              hasDarkHeaderWm = true;
              whiteOnDarkScale = wAlphas[i60];
            }
          }
        }
      }

      int domAbs2 = 0;
      for (int c = 1; c < 3; ++c) {
        if ((255.0f - cWm2[c]) > (255.0f - cWm2[domAbs2])) domAbs2 = c;
      }
      const bool hasPaint2 = (cWm2[0] > 1.0f || cWm2[1] > 1.0f || cWm2[2] > 1.0f);
      const float domDenom2 = std::max(30.0f, 255.0f - cWm2[domAbs2]);

      for (int y = 0; y < applyH; ++y) {
        const double dyc = (double)y - yc;
        const bool inOverlap = didStrip && (y >= ySeam);
        double a = inv00 * (0.0 - xc) + inv01 * dyc;
        double b = inv10 * (0.0 - xc) + inv11 * dyc;
        uchar* p = img.ptr<uchar>(y);
        const uchar* sp = s2Bgr.ptr<uchar>(y);
        const uchar* smp = sampleSrc.ptr<uchar>(y);
        const uchar* sgp = s2Gray.ptr<uchar>(y);
        const uchar* bp = s2Bg.ptr<uchar>(y);
        const uchar* dgp = darkGuard.ptr<uchar>(y);
        const uchar* grdp = (y < guard.rows) ? guard.ptr<uchar>(y) : nullptr;
        const cv::Vec3f* grp = isGradientHue ? gradRatioField.ptr<cv::Vec3f>(y) : nullptr;
        const uchar* dbp = hasDarkHeaderWm ? darkCellBg.ptr<uchar>(y) : nullptr;
        const uchar* wtp = hasDarkHeaderWm ? whiteTextGuard.ptr<uchar>(y) : nullptr;

        for (int x = 0; x < w; ++x, a += inv00, b += inv10) {
          if (inOverlap &&
              (p[3 * x] != sp[3 * x] || p[3 * x + 1] != sp[3 * x + 1] ||
               p[3 * x + 2] != sp[3 * x + 2])) {
            continue;
          }
          if (grdp && grdp[x] != 0 && sgp[x] >= 95) continue;
          const double n1 = std::floor(a + 0.5);
          const double n2 = std::floor(b + 0.5);
          const int ux = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x) - minFx;
          const int uy = (int)std::lround(dyc - n1 * v1y - n2 * v2y) - minFy;
          if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;

          if (hasDarkHeaderWm && wtp[x] == 0) {
            const int dLum =
                ((int)dbp[3 * x] + (int)dbp[3 * x + 1] * 2 + (int)dbp[3 * x + 2]) >> 2;
            if (dLum < 125) {
              uchar mc = maxCoreT255.at<uchar>(uy, ux);
              if (mc == 0 && ring3.at<uchar>(uy, ux) != 0) {
                mc = std::min(maxQ70T255.at<uchar>(uy, ux), maxCoreDil3.at<uchar>(uy, ux));
              }
              if (mc > 0) {
                const float aW =
                    std::clamp(whiteOnDarkScale * ((float)mc / peakMaxD255), 0.0f, 0.78f);
                if (aW > 1e-3f) {
                  for (int c = 0; c < 3; ++c) {
                    const float orig = (float)sp[3 * x + c];
                    const float darkC = (float)dbp[3 * x + c];
                    if (orig <= darkC) continue;
                    const float rest = (orig - aW * 255.0f) / std::max(0.22f, 1.0f - aW);
                    p[3 * x + c] =
                        (uchar)std::clamp((int)std::lround(std::clamp(rest, darkC, orig)), 0, 255);
                  }
                }
              }
              continue;
            }
          }

          float tArr[3] = {0.0f, 0.0f, 0.0f};
          if (core2d.at<uchar>(uy, ux) != 0) {
            if (isGradientHue) {
              const float dm = (float)maxCoreT255.at<uchar>(uy, ux);
              tArr[0] = dm * grp[x][0];
              tArr[1] = dm * grp[x][1];
              tArr[2] = dm * grp[x][2];
            } else {
              const uchar* tc = coreT255.ptr<uchar>(uy) + 3 * ux;
              tArr[0] = (float)tc[0];
              tArr[1] = (float)tc[1];
              tArr[2] = (float)tc[2];
            }
          } else if (dgp[x] == 0 && ring7.at<uchar>(uy, ux) != 0) {
            const int ab = std::max(0, (int)bp[3 * x] - (int)smp[3 * x]);
            const int ag = std::max(0, (int)bp[3 * x + 1] - (int)smp[3 * x + 1]);
            const int ar = std::max(0, (int)bp[3 * x + 2] - (int)smp[3 * x + 2]);
            const int amx = std::max({ab, ag, ar});
            if (amx >= std::max(1, noiseBias + 1) && amx <= 160) {
              float er[3] = {1.0f, 1.0f, 1.0f};
              int dmxRef = 0;
              if (isGradientHue) {
                er[0] = grp[x][0];
                er[1] = grp[x][1];
                er[2] = grp[x][2];
                dmxRef = (int)maxCoreDil3.at<uchar>(uy, ux);
              } else {
                const uchar* td7 = coreDil7T255.ptr<uchar>(uy) + 3 * ux;
                dmxRef = std::max({(int)td7[0], (int)td7[1], (int)td7[2]});
                if (dmxRef > 0) {
                  er[0] = (float)td7[0] / (float)dmxRef;
                  er[1] = (float)td7[1] / (float)dmxRef;
                  er[2] = (float)td7[2] / (float)dmxRef;
                }
              }
              const int aVec[3] = {ab, ag, ar};
              bool hueOk = (dmxRef > 0);
              const float hueTol = std::max(4.0f, 0.32f * (float)amx + (float)noiseBias * 1.5f);
              for (int c = 0; c < 3 && hueOk; ++c) {
                if (std::fabs((float)aVec[c] - (float)amx * er[c]) > hueTol) hueOk = false;
              }
              if (hueOk) {
                if (isGradientHue) {
                  const int qm = (int)maxQ70T255.at<uchar>(uy, ux);
                  const int dm3 = (int)maxCoreDil3.at<uchar>(uy, ux);
                  float useM = 0.0f;
                  if (ring3.at<uchar>(uy, ux) != 0) {
                    if (qm >= 3) useM = (float)qm;
                    if (dm3 >= 4 && std::abs(amx - dm3) <= 10) useM = std::max(useM, (float)dm3);
                  } else if (qm >= 1 && qm <= 14) {
                    useM = (float)qm;
                  }
                  tArr[0] = useM * er[0];
                  tArr[1] = useM * er[1];
                  tArr[2] = useM * er[2];
                } else {
                  const uchar* tq = q70T255.ptr<uchar>(uy) + 3 * ux;
                  const int qmx = std::max({(int)tq[0], (int)tq[1], (int)tq[2]});
                  if (ring3.at<uchar>(uy, ux) != 0) {
                    const uchar* td3 = coreDil3T255.ptr<uchar>(uy) + 3 * ux;
                    const int dmx3 = std::max({(int)td3[0], (int)td3[1], (int)td3[2]});
                    if (qmx >= 3) {
                      tArr[0] = (float)tq[0];
                      tArr[1] = (float)tq[1];
                      tArr[2] = (float)tq[2];
                    }
                    if (dmx3 >= 4 && std::abs(amx - dmx3) <= 10) {
                      tArr[0] = std::max(tArr[0], (float)td3[0]);
                      tArr[1] = std::max(tArr[1], (float)td3[1]);
                      tArr[2] = std::max(tArr[2], (float)td3[2]);
                    }
                  } else if (qmx >= 1 && qmx <= 14) {
                    tArr[0] = (float)tq[0];
                    tArr[1] = (float)tq[1];
                    tArr[2] = (float)tq[2];
                  }
                }
              }
            }
          }

          if (tArr[0] <= 0.0f && tArr[1] <= 0.0f && tArr[2] <= 0.0f) continue;
          const float alphaDom = std::clamp(tArr[domAbs2] / domDenom2, 0.0f, 0.78f);
          for (int c = 0; c < 3; ++c) {
            if (!hasPaint2 && tArr[c] <= 0.0f) continue;
            const float orig = (float)sp[3 * x + c];
            const float bgC = (float)bp[3 * x + c];
            const float denomC = std::max(30.0f, 255.0f - cWm2[c]);
            const float alpha = (hasPaint2 && denomC < 45.0f)
                                    ? alphaDom
                                    : std::clamp(tArr[c] / denomC, 0.0f, 0.78f);
            if (alpha <= 1e-4f) continue;
            const float cWmEff = cWm2[c] * (bgC * (1.0f / 255.0f));
            const bool isDarkInkPx = (sgp[x] < 108 && orig < cWmEff);
            const float rest = (orig - alpha * cWmEff) / std::max(0.22f, 1.0f - alpha);
            const float lo = isDarkInkPx ? std::min(orig, inkFloor2[c]) : orig;
            const float hi = isDarkInkPx ? orig : std::max(orig, bgC + (float)noiseBias);
            p[3 * x + c] =
                (uchar)std::clamp((int)std::lround(std::clamp(rest, lo, hi)), 0, 255);
          }
        }
      }
      any2dCleaned = true;
    }
  }

  return didStrip || any2dCleaned;
}

}  // namespace editor_detail

// Builds or refreshes the precomputed cleanup cache.
// Pass maxLongEdge = 0 for full-resolution recognition; for GUI preview, pass the GPU max
// texture edge (e.g. 16384) and a total pixel budget so super-long screenshots stay razor sharp
// instead of being crushed down to a tiny width.
inline bool buildCleanupCache(const cv::Mat& srcBgr, int rotateQuarter, int maxLongEdge,
                              CleanupPrecompCache* cache, int64_t maxPixels = 20000000) {
  if (!cache || srcBgr.empty()) return false;
  const int q = ((rotateQuarter % 4) + 4) % 4;
  if (cache->valid() && cache->rotateQuarter == q && cache->maxLongEdge == maxLongEdge) {
    return true;
  }
  cv::Mat rot = editor_detail::applyQuarterRotation(srcBgr, q);
  if (rot.empty() || rot.rows < 8 || rot.cols < 8) return false;

  double s = 1.0;
  if (maxLongEdge > 0) {
    if (std::max(rot.rows, rot.cols) > maxLongEdge) {
      s = std::min(s, (double)maxLongEdge / (double)std::max(rot.rows, rot.cols));
    }
    const int64_t totalPx = (int64_t)rot.rows * (int64_t)rot.cols;
    if (maxPixels > 0 && totalPx > maxPixels) {
      s = std::min(s, std::sqrt((double)maxPixels / (double)totalPx));
    }
  }
  if (s < 0.999) {
    cv::resize(rot, cache->workBgr,
               cv::Size(std::max(8, (int)std::lround(rot.cols * s)),
                        std::max(8, (int)std::lround(rot.rows * s))),
               0, 0, cv::INTER_AREA);
  } else {
    cache->workBgr = rot.clone();
  }
  cache->rotateQuarter = q;
  cache->maxLongEdge = maxLongEdge;
  cache->bg = editor_detail::estimateLocalPaperBg(cache->workBgr);
  cv::cvtColor(cache->workBgr, cache->gray, cv::COLOR_BGR2GRAY);
  cv::cvtColor(cache->workBgr, cache->lab, cv::COLOR_BGR2Lab);
  cache->guard = editor_detail::buildTextAndGridGuard(cache->workBgr, cache->gray);
  cache->redBorderGuard = editor_detail::buildRedBorderGuard(cache->workBgr);
  cache->periodicWmTried = false;
  cache->periodicWmOk = false;
  cache->nonPeriodicWmOk = false;
  cache->periodicWmCleaned.release();
  cache->stampDetectTried = false;
  cache->stampFoundRed = false;
  cache->stampFoundBlue = false;
  cache->autoRedStampMask.release();
  cache->autoBlueStampMask.release();
  return true;
}

// Samples a representative 5x5 median color at normalized (normX, normY).
// Sets `*isNearPaperBg = true` when the clicked pixel is almost identical to paper white.
inline bool sampleColorFromCache(const CleanupPrecompCache& cache, float normX, float normY,
                                 ColorSample* out, bool* isNearPaperBg = nullptr) {
  if (!cache.valid() || !out) return false;
  const cv::Mat& rot = cache.workBgr;
  const int h = rot.rows, w = rot.cols;
  const float nx = std::clamp(normX, 0.0f, 1.0f);
  const float ny = std::clamp(normY, 0.0f, 1.0f);
  const int cx = std::clamp((int)std::lround(nx * (float)(w - 1)), 0, w - 1);
  const int cy = std::clamp((int)std::lround(ny * (float)(h - 1)), 0, h - 1);

  std::vector<uchar> bs, gs, rs;
  bs.reserve(25);
  gs.reserve(25);
  rs.reserve(25);
  for (int dy = -2; dy <= 2; ++dy) {
    const int y = std::clamp(cy + dy, 0, h - 1);
    const uchar* p = rot.ptr<uchar>(y);
    for (int dx = -2; dx <= 2; ++dx) {
      const int x = std::clamp(cx + dx, 0, w - 1);
      bs.push_back(p[3 * x]);
      gs.push_back(p[3 * x + 1]);
      rs.push_back(p[3 * x + 2]);
    }
  }
  auto med = [](std::vector<uchar>& v) -> uchar {
    const size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t)mid, v.end());
    return v[mid];
  };
  const uchar b = med(bs), g = med(gs), r = med(rs);
  *out = editor_detail::makeColorSampleFromBgr(b, g, r, nx, ny);
  if (isNearPaperBg) {
    const cv::Vec3b bgPx = cache.bg.at<cv::Vec3b>(cy, cx);
    const int diff = std::abs((int)b - (int)bgPx[0]) + std::abs((int)g - (int)bgPx[1]) +
                     std::abs((int)r - (int)bgPx[2]);
    *isNearPaperBg = (diff < 18);
  }
  return true;
}

inline bool sampleColorAtNorm(const cv::Mat& srcBgr, int rotateQuarter, float normX, float normY,
                              ColorSample* out) {
  CleanupPrecompCache tmp;
  if (!buildCleanupCache(srcBgr, rotateQuarter, 0, &tmp)) return false;
  return sampleColorFromCache(tmp, normX, normY, out);
}

// Intelligent interference scan for red official seals, blue/purple seals, and watermarks
// (periodic 2D/scrolled lattices, colored/gradient/dark-mode watermarks, and large single stamps).
// Populates cache buffers so one-click Smart Banner execution is instantaneous (<1 ms) and
// never false-triggers on zebra stripes, status badges, red negative numbers, or scan paper noise.
inline SmartCleanupSuggestion autoDetectInterference(const CleanupPrecompCache& cache) {
  SmartCleanupSuggestion res;
  if (!cache.valid()) return res;

  if (!cache.periodicWmTried) {
    cache.periodicWmTried = true;
    cv::Mat tmp = cache.workBgr.clone();
    cache.periodicWmOk = editor_detail::detectAndRemovePeriodicWatermark(
        tmp, cache.bg, cache.gray, cache.lab, cache.guard);
    cv::Mat tmpGray;
    if (cache.periodicWmOk) {
      cv::cvtColor(tmp, tmpGray, cv::COLOR_BGR2GRAY);
    } else {
      tmpGray = cache.gray;
    }
    if (!cache.periodicWmOk || (tmp.rows < 2000 && tmp.cols < 2000)) {
      cache.nonPeriodicWmOk = editor_detail::detectAndRemoveNonPeriodicWatermark(
          tmp, tmpGray, cache.guard, cv::Mat(), /*probeOnly=*/false,
          /*wavesOnly=*/cache.periodicWmOk);
    }
    if (cache.periodicWmOk || cache.nonPeriodicWmOk) {
      cache.periodicWmCleaned = tmp;
    }
  }

  if (!cache.stampDetectTried) {
    cache.stampDetectTried = true;
    const cv::Mat& stampSrc =
        !cache.periodicWmCleaned.empty() ? cache.periodicWmCleaned : cache.workBgr;
    editor_detail::detectChromaStamps(stampSrc, cache.redBorderGuard, &cache.autoRedStampMask,
                                      &cache.autoBlueStampMask, &cache.stampBlueSample);
    cache.stampFoundRed = !cache.autoRedStampMask.empty();
    cache.stampFoundBlue = !cache.autoBlueStampMask.empty();
  }

  res.foundRedStamp = cache.stampFoundRed;
  res.foundBlueStamp = cache.stampFoundBlue;
  res.foundWatermark = cache.periodicWmOk || cache.nonPeriodicWmOk;
  if (res.foundBlueStamp) {
    res.blueStampSample = cache.stampBlueSample;
  }

  if (res.foundRedStamp) res.summaryZh += L"红章";
  if (res.foundBlueStamp) {
    if (!res.summaryZh.empty()) res.summaryZh += L" + ";
    res.summaryZh += L"蓝章";
  }
  if (res.foundWatermark) {
    if (!res.summaryZh.empty()) res.summaryZh += L" + ";
    res.summaryZh += L"水印";
  }
  return res;
}

// Fast O(N_pts) bounding box for a single stroke (padded by stroke radius + 2px).
inline cv::Rect strokeBoundingRect(const CleanupStroke& st, int w, int h) {
  if (st.pts.empty() || w <= 0 || h <= 0) return cv::Rect();
  const int rad = std::max(2, (int)std::lround(st.radiusNorm * (float)std::min(w, h))) + 2;
  int x0 = w, y0 = h, x1 = 0, y1 = 0;
  for (const auto& pt : st.pts) {
    const int px = (int)std::lround(std::clamp(pt.x, 0.0f, 1.0f) * (float)(w - 1));
    const int py = (int)std::lround(std::clamp(pt.y, 0.0f, 1.0f) * (float)(h - 1));
    x0 = std::min(x0, px - rad);
    y0 = std::min(y0, py - rad);
    x1 = std::max(x1, px + rad + 1);
    y1 = std::max(y1, py + rad + 1);
  }
  x0 = std::clamp(x0, 0, w);
  y0 = std::clamp(y0, 0, h);
  x1 = std::clamp(x1, x0, w);
  y1 = std::clamp(y1, y0, h);
  return cv::Rect(x0, y0, x1 - x0, y1 - y0);
}

// Analyze pixels under a single SmartErase stroke to auto-classify what the user painted over
// (red stamp, colored stamp/watermark, light gray watermark, or dark smudge/annotation).
inline SmartStrokeType analyzeSmartStroke(const CleanupPrecompCache& cache,
                                          CleanupStroke* stroke) {
  if (!cache.valid() || !stroke || stroke->pts.empty()) return SmartStrokeType::HardErase;
  const int h = cache.workBgr.rows, w = cache.workBgr.cols;
  std::vector<CleanupStroke> one{*stroke};
  cv::Mat mask = editor_detail::rasterizeStrokesMask(one, CleanupStrokeKind::SmartErase, w, h);
  cv::Rect bb = strokeBoundingRect(*stroke, w, h);
  if (bb.width <= 0 || bb.height <= 0) {
    stroke->smartType = SmartStrokeType::HardErase;
    return stroke->smartType;
  }

  int redCount = 0;
  int colorCount = 0;
  int wmCount = 0;
  int darkCount = 0;
  int64_t sumB = 0, sumG = 0, sumR = 0;
  for (int y = bb.y; y < bb.y + bb.height; ++y) {
    const uchar* mp = mask.ptr<uchar>(y);
    const uchar* p = cache.workBgr.ptr<uchar>(y);
    const uchar* bgp = cache.bg.ptr<uchar>(y);
    const uchar* gp = cache.gray.ptr<uchar>(y);
    const uchar* lp = cache.lab.ptr<uchar>(y);
    const uchar* gdp = cache.guard.ptr<uchar>(y);
    for (int x = bb.x; x < bb.x + bb.width; ++x) {
      if (mp[x] == 0) continue;
      const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
      const int bgDiff = std::abs(b - (int)bgp[3 * x]) + std::abs(g - (int)bgp[3 * x + 1]) +
                         std::abs(r - (int)bgp[3 * x + 2]);
      if (bgDiff < 20) continue;
      const int maxGB = std::max(g, b);
      const float ca = (float)lp[3 * x + 1] - 128.0f;
      const float cb = (float)lp[3 * x + 2] - 128.0f;
      const float chromaSq = ca * ca + cb * cb;
      if (r >= 115 && (r - maxGB) >= 34 && maxGB <= 232) {
        ++redCount;
      } else if (chromaSq >= 18.0f * 18.0f && gp[x] >= 55) {
        ++colorCount;
        sumB += b;
        sumG += g;
        sumR += r;
      } else if (gdp[x] == 0 && gp[x] >= 130 &&
                 gp[x] <= ((bgp[3 * x] + bgp[3 * x + 1] * 2 + bgp[3 * x + 2]) >> 2) - 8) {
        ++wmCount;
      } else if (gp[x] < 130) {
        ++darkCount;
      }
    }
  }

  if (redCount >= 18 && redCount * 2 >= colorCount) {
    stroke->smartType = SmartStrokeType::RedStamp;
  } else if (colorCount >= 18) {
    stroke->smartType = SmartStrokeType::ColorSample;
    stroke->smartSample = editor_detail::makeColorSampleFromBgr(
        (uint8_t)std::clamp<int64_t>(sumB / colorCount, 0, 255),
        (uint8_t)std::clamp<int64_t>(sumG / colorCount, 0, 255),
        (uint8_t)std::clamp<int64_t>(sumR / colorCount, 0, 255), stroke->pts.front().x,
        stroke->pts.front().y);
  } else if (wmCount >= 24 && wmCount >= darkCount / 2) {
    stroke->smartType = SmartStrokeType::Watermark;
  } else {
    stroke->smartType = SmartStrokeType::HardErase;
  }
  return stroke->smartType;
}

// Fast cleanup execution using precomputed cache (runs in ~3..10 ms on 1280px preview).
inline cv::Mat applyImageCleanupFast(const CleanupPrecompCache& cache,
                                     const ImageCleanupConfig& cfg, bool applyCrop) {
  if (!cache.valid()) return cv::Mat();
  cv::Mat img = cache.workBgr.clone();
  if (!cfg.isActive()) return img;

  const int h = img.rows, w = img.cols;
  const bool needColorPass = !cfg.colorSamples.empty() || cfg.autoRedStamp || cfg.autoWatermark;
  const bool needSmartPass = cfg.hasSmartEraseStrokes();
  const bool needErasePass = cfg.hasEraseStrokes();
  const bool needProtectPass = cfg.hasProtectStrokes();
  const bool hasScope = cfg.hasScopeStrokes();

  cv::Mat scopeMask;
  if (needColorPass && hasScope) {
    scopeMask = editor_detail::rasterizeStrokesMask(cfg.strokes, CleanupStrokeKind::Scope, w, h);
  }

  const float tol = std::clamp(cfg.tolerance, 8.0f, 80.0f);

  if (needColorPass) {
    const cv::Mat& guard = cfg.protectText ? cache.guard : cv::Mat();
    cv::Mat curGray = cache.gray;
    cv::Mat curLab = cache.lab;
    bool refreshed = false;

    // 1) Intelligent periodic & non-periodic watermark removal (runs first so cached clean buffer
    // is reused in <1 ms even when combined with red/blue stamp cleanup, and colored periodic
    // watermarks are decomposited cleanly before any stamp recovery pass).
    if (cfg.autoWatermark) {
      if (!hasScope && cfg.protectText) {
        if (!cache.periodicWmTried) {
          cache.periodicWmTried = true;
          cv::Mat tmp = cache.workBgr.clone();
          cache.periodicWmOk = editor_detail::detectAndRemovePeriodicWatermark(
              tmp, cache.bg, cache.gray, cache.lab, cache.guard);
          cv::Mat tmpGray;
          if (cache.periodicWmOk) {
            cv::cvtColor(tmp, tmpGray, cv::COLOR_BGR2GRAY);
          } else {
            tmpGray = cache.gray;
          }
          if (!cache.periodicWmOk || (tmp.rows < 2000 && tmp.cols < 2000)) {
            cache.nonPeriodicWmOk = editor_detail::detectAndRemoveNonPeriodicWatermark(
                tmp, tmpGray, cache.guard, cv::Mat(), /*probeOnly=*/false,
                /*wavesOnly=*/cache.periodicWmOk);
          }
          if (cache.periodicWmOk || cache.nonPeriodicWmOk) {
            cache.periodicWmCleaned = tmp;
          }
        }
        if ((cache.periodicWmOk || cache.nonPeriodicWmOk) && !cache.periodicWmCleaned.empty()) {
          img = cache.periodicWmCleaned.clone();
          refreshed = true;
        }
      } else {
        bool wmChanged = false;
        if (!hasScope) {
          wmChanged = editor_detail::detectAndRemovePeriodicWatermark(img, cache.bg, curGray,
                                                                      curLab, guard);
          if (wmChanged) cv::cvtColor(img, curGray, cv::COLOR_BGR2GRAY);
        }
        if (editor_detail::detectAndRemoveNonPeriodicWatermark(
                img, curGray, guard, scopeMask, /*probeOnly=*/false, /*wavesOnly=*/wmChanged)) {
          wmChanged = true;
        }
        if (wmChanged) refreshed = true;
      }
    }

    // 2) Intelligent red-stamp removal (uses structural multi-row seal mask when auto-detected so
    // legitimate red negative numbers in table cells stay untouched; exact transmittance recovery
    // preserves dark text underneath).
    if (cfg.autoRedStamp) {
      cv::Mat redMask;
      if (!hasScope) {
        if (!cache.stampDetectTried) {
          cache.stampDetectTried = true;
          const cv::Mat& stampSrc =
              !cache.periodicWmCleaned.empty() ? cache.periodicWmCleaned : cache.workBgr;
          editor_detail::detectChromaStamps(stampSrc, cache.redBorderGuard, &cache.autoRedStampMask,
                                            &cache.autoBlueStampMask, &cache.stampBlueSample);
          cache.stampFoundRed = !cache.autoRedStampMask.empty();
          cache.stampFoundBlue = !cache.autoBlueStampMask.empty();
        }
        if (cache.stampFoundRed && !cache.autoRedStampMask.empty()) {
          redMask = cache.autoRedStampMask.clone();
        }
      }
      if (redMask.empty()) {
        redMask = cv::Mat::zeros(h, w, CV_8U);
        const int minRedDiff = std::clamp((int)std::lround(46.0f - (tol - 28.0f) * 0.6f), 16, 55);
        const int minR = std::clamp((int)std::lround(125.0f - (tol - 28.0f) * 0.7f), 85, 150);
        const bool useRedBorder = !hasScope && !cache.redBorderGuard.empty();
        for (int y = 0; y < h; ++y) {
          const uchar* p = img.ptr<uchar>(y);
          const uchar* sp = hasScope ? scopeMask.ptr<uchar>(y) : nullptr;
          const uchar* rb = useRedBorder ? cache.redBorderGuard.ptr<uchar>(y) : nullptr;
          uchar* dst = redMask.ptr<uchar>(y);
          for (int x = 0; x < w; ++x) {
            if (sp && sp[x] == 0) continue;
            if (rb && rb[x] != 0) continue;
            const int b = p[3 * x];
            const int g = p[3 * x + 1];
            const int r = p[3 * x + 2];
            const int maxGB = std::max(g, b);
            if (r >= minR && (r - maxGB) >= minRedDiff && maxGB <= 232) {
              dst[x] = 255;
            }
          }
        }
      }
      if (cv::countNonZero(redMask) > 0) {
        cv::dilate(redMask, redMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
        if (hasScope) cv::bitwise_and(redMask, scopeMask, redMask);
        editor_detail::cleanChromaStampChannelRecovery(img, cache.bg, redMask, /*bestChannel=*/2);
        refreshed = true;
      }
    }

    // 3) User eyedropper & Smart Banner color samples (handles blue/purple seals & custom hues).
    for (const auto& sample : cfg.colorSamples) {
      const bool isChromaStamp = sample.chroma >= 16.0f;
      if (sample.normX < 0.0f && !hasScope && isChromaStamp && sample.bestChannel == 0) {
        if (!cache.stampDetectTried) {
          cache.stampDetectTried = true;
          const cv::Mat& stampSrc =
              !cache.periodicWmCleaned.empty() ? cache.periodicWmCleaned : cache.workBgr;
          editor_detail::detectChromaStamps(stampSrc, cache.redBorderGuard, &cache.autoRedStampMask,
                                            &cache.autoBlueStampMask, &cache.stampBlueSample);
          cache.stampFoundRed = !cache.autoRedStampMask.empty();
          cache.stampFoundBlue = !cache.autoBlueStampMask.empty();
        }
        if (cache.stampFoundBlue && !cache.autoBlueStampMask.empty()) {
          cv::Mat bMask = cache.autoBlueStampMask.clone();
          cv::dilate(bMask, bMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
          editor_detail::cleanChromaStampChannelRecovery(img, cache.bg, bMask, /*bestChannel=*/0);
          refreshed = true;
          continue;
        }
      }
      if (refreshed) {
        cv::cvtColor(img, curLab, cv::COLOR_BGR2Lab);
        refreshed = false;
      }
      cv::Mat sampleMask = cv::Mat::zeros(h, w, CV_8U);
      const float maxDist = isChromaStamp ? (tol * 1.15f) : (tol * 0.85f);
      const float maxDistSq = maxDist * maxDist;
      const float lWeight = isChromaStamp ? 0.50f : 0.90f;
      const float abWeight = isChromaStamp ? 1.35f : 1.15f;
      const float minPxChromaSq = std::pow(std::min(10.0f, sample.chroma * 0.35f), 2.0f);

      for (int y = 0; y < h; ++y) {
        const uchar* lp = curLab.ptr<uchar>(y);
        const uchar* bgp = cache.bg.ptr<uchar>(y);
        const uchar* p = img.ptr<uchar>(y);
        const uchar* sp = hasScope ? scopeMask.ptr<uchar>(y) : nullptr;
        uchar* dst = sampleMask.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
          if (sp && sp[x] == 0) continue;
          const int bgDiff = std::abs((int)p[3 * x] - (int)bgp[3 * x]) +
                             std::abs((int)p[3 * x + 1] - (int)bgp[3 * x + 1]) +
                             std::abs((int)p[3 * x + 2] - (int)bgp[3 * x + 2]);
          if (bgDiff < 18) continue;

          const float dL = ((float)lp[3 * x] - sample.labL) * lWeight;
          const float dA = ((float)lp[3 * x + 1] - sample.labA) * abWeight;
          const float dB = ((float)lp[3 * x + 2] - sample.labB) * abWeight;
          if (dL * dL + dA * dA + dB * dB <= maxDistSq) {
            if (isChromaStamp) {
              const float ca = (float)lp[3 * x + 1] - 128.0f;
              const float cb = (float)lp[3 * x + 2] - 128.0f;
              if (ca * ca + cb * cb < minPxChromaSq) continue;
            }
            dst[x] = 255;
          }
        }
      }

      if (cv::countNonZero(sampleMask) > 0) {
        cv::dilate(sampleMask, sampleMask,
                   cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
        if (hasScope) cv::bitwise_and(sampleMask, scopeMask, sampleMask);
        if (isChromaStamp) {
          editor_detail::cleanChromaStampChannelRecovery(img, cache.bg, sampleMask,
                                                         sample.bestChannel);
        } else {
          editor_detail::cleanNeutralWatermarkBlend(img, cache.bg, sampleMask, guard);
        }
        refreshed = true;
      }
    }
  }

  // 3.5) SmartErase brush strokes: locally clean only the detected interference under each stroke
  // while automatically preserving dark text & table borders.
  if (needSmartPass) {
    const cv::Mat& guard = cfg.protectText ? cache.guard : cv::Mat();
    cv::Mat curGray, curLab;
    cv::cvtColor(img, curGray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(img, curLab, cv::COLOR_BGR2Lab);
    for (const auto& stRaw : cfg.strokes) {
      if (stRaw.kind != CleanupStrokeKind::SmartErase || stRaw.pts.empty()) continue;
      CleanupStroke st = stRaw;
      if (st.smartType == SmartStrokeType::Auto) {
        analyzeSmartStroke(cache, &st);
      }
      std::vector<CleanupStroke> one{st};
      cv::Mat sMask = editor_detail::rasterizeStrokesMask(one, CleanupStrokeKind::SmartErase, w, h);
      cv::Rect bb = strokeBoundingRect(st, w, h);
      if (bb.width <= 0 || bb.height <= 0) continue;
      const int x0 = bb.x, y0 = bb.y, x1 = bb.x + bb.width, y1 = bb.y + bb.height;

      if (st.smartType == SmartStrokeType::RedStamp) {
        cv::Mat redMask = cv::Mat::zeros(h, w, CV_8U);
        const int minRedDiff = std::clamp((int)std::lround(42.0f - (tol - 28.0f) * 0.55f), 14, 52);
        const int minR = std::clamp((int)std::lround(120.0f - (tol - 28.0f) * 0.65f), 80, 145);
        for (int y = y0; y < y1; ++y) {
          const uchar* mp = sMask.ptr<uchar>(y);
          const uchar* p = img.ptr<uchar>(y);
          uchar* dst = redMask.ptr<uchar>(y);
          for (int x = x0; x < x1; ++x) {
            if (mp[x] == 0) continue;
            const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
            const int maxGB = std::max(g, b);
            if (r >= minR && (r - maxGB) >= minRedDiff && maxGB <= 235) dst[x] = 255;
          }
        }
        if (cv::countNonZero(redMask) > 0) {
          cv::dilate(redMask, redMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
          cv::bitwise_and(redMask, sMask, redMask);
          editor_detail::cleanChromaStampChannelRecovery(img, cache.bg, redMask, 2);
        }
      } else if (st.smartType == SmartStrokeType::ColorSample) {
        cv::Mat cMask = cv::Mat::zeros(h, w, CV_8U);
        const float maxDist = tol * 1.25f;
        const float maxDistSq = maxDist * maxDist;
        const float minPxChromaSq = std::pow(std::min(10.0f, st.smartSample.chroma * 0.35f), 2.0f);
        for (int y = y0; y < y1; ++y) {
          const uchar* mp = sMask.ptr<uchar>(y);
          const uchar* lp = curLab.ptr<uchar>(y);
          const uchar* bgp = cache.bg.ptr<uchar>(y);
          const uchar* p = img.ptr<uchar>(y);
          uchar* dst = cMask.ptr<uchar>(y);
          for (int x = x0; x < x1; ++x) {
            if (mp[x] == 0) continue;
            const int bgDiff = std::abs((int)p[3 * x] - (int)bgp[3 * x]) +
                               std::abs((int)p[3 * x + 1] - (int)bgp[3 * x + 1]) +
                               std::abs((int)p[3 * x + 2] - (int)bgp[3 * x + 2]);
            if (bgDiff < 18) continue;
            const float dL = ((float)lp[3 * x] - st.smartSample.labL) * 0.50f;
            const float dA = ((float)lp[3 * x + 1] - st.smartSample.labA) * 1.35f;
            const float dB = ((float)lp[3 * x + 2] - st.smartSample.labB) * 1.35f;
            if (dL * dL + dA * dA + dB * dB <= maxDistSq) {
              const float ca = (float)lp[3 * x + 1] - 128.0f;
              const float cb = (float)lp[3 * x + 2] - 128.0f;
              if (ca * ca + cb * cb >= minPxChromaSq) dst[x] = 255;
            }
          }
        }
        if (cv::countNonZero(cMask) > 0) {
          cv::dilate(cMask, cMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
          cv::bitwise_and(cMask, sMask, cMask);
          editor_detail::cleanChromaStampChannelRecovery(img, cache.bg, cMask,
                                                         st.smartSample.bestChannel);
        }
      } else if (st.smartType == SmartStrokeType::Watermark) {
        cv::Mat wmMask = cv::Mat::zeros(h, w, CV_8U);
        const int minGray = std::clamp((int)std::lround(170.0f - (tol - 20.0f) * 1.15f), 105, 195);
        for (int y = y0; y < y1; ++y) {
          const uchar* mp = sMask.ptr<uchar>(y);
          const uchar* gp = curGray.ptr<uchar>(y);
          const uchar* bgp = cache.bg.ptr<uchar>(y);
          uchar* dst = wmMask.ptr<uchar>(y);
          for (int x = x0; x < x1; ++x) {
            if (mp[x] == 0) continue;
            const int bgLum = (bgp[3 * x] + bgp[3 * x + 1] * 2 + bgp[3 * x + 2]) >> 2;
            if (gp[x] >= minGray && gp[x] <= bgLum - 6) dst[x] = 255;
          }
        }
        if (cv::countNonZero(wmMask) > 0) {
          cv::dilate(wmMask, wmMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
          cv::bitwise_and(wmMask, sMask, wmMask);
          editor_detail::cleanNeutralWatermarkBlend(img, cache.bg, wmMask, guard);
        }
      } else {
        cv::Mat softMask;
        cv::GaussianBlur(sMask, softMask, cv::Size(3, 3), 0);
        for (int y = y0; y < y1; ++y) {
          uchar* p = img.ptr<uchar>(y);
          const uchar* bgp = cache.bg.ptr<uchar>(y);
          const uchar* mp = softMask.ptr<uchar>(y);
          for (int x = x0; x < x1; ++x) {
            if (mp[x] == 0) continue;
            const float alpha = (float)mp[x] * (1.0f / 255.0f);
            for (int c = 0; c < 3; ++c) {
              const float orig = (float)p[3 * x + c];
              const float target = (float)bgp[3 * x + c];
              p[3 * x + c] =
                  (uchar)std::clamp((int)std::lround(orig * (1.0f - alpha) + target * alpha), 0, 255);
            }
          }
        }
      }
    }
  }

  // 4) Direct erase brush strokes (cover annotations / logos / stray marks with local paper bg).
  if (needErasePass) {
    cv::Mat eraseMask =
        editor_detail::rasterizeStrokesMask(cfg.strokes, CleanupStrokeKind::Erase, w, h);
    if (cv::countNonZero(eraseMask) > 0) {
      cv::Mat softMask;
      cv::GaussianBlur(eraseMask, softMask, cv::Size(3, 3), 0);
      for (int y = 0; y < h; ++y) {
        uchar* p = img.ptr<uchar>(y);
        const uchar* bgp = cache.bg.ptr<uchar>(y);
        const uchar* mp = softMask.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
          const int m = mp[x];
          if (m == 0) continue;
          const float alpha = (float)m * (1.0f / 255.0f);
          for (int c = 0; c < 3; ++c) {
            const float orig = (float)p[3 * x + c];
            const float target = (float)bgp[3 * x + c];
            p[3 * x + c] =
                (uchar)std::clamp((int)std::lround(orig * (1.0f - alpha) + target * alpha), 0, 255);
          }
        }
      }
    }
  }

  // 5) Protect / restore brush strokes (unconditionally bring back original pixels).
  if (needProtectPass) {
    cv::Mat protectMask =
        editor_detail::rasterizeStrokesMask(cfg.strokes, CleanupStrokeKind::Protect, w, h);
    if (cv::countNonZero(protectMask) > 0) {
      cv::Mat softMask;
      cv::GaussianBlur(protectMask, softMask, cv::Size(3, 3), 0);
      for (int y = 0; y < h; ++y) {
        uchar* p = img.ptr<uchar>(y);
        const uchar* origp = cache.workBgr.ptr<uchar>(y);
        const uchar* mp = softMask.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
          const int m = mp[x];
          if (m == 0) continue;
          const float alpha = (float)m * (1.0f / 255.0f);
          for (int c = 0; c < 3; ++c) {
            const float cur = (float)p[3 * x + c];
            const float orig = (float)origp[3 * x + c];
            p[3 * x + c] =
                (uchar)std::clamp((int)std::lround(cur * (1.0f - alpha) + orig * alpha), 0, 255);
          }
        }
      }
    }
  }

  // 6) Optional ROI crop (applied for recognition output).
  if (applyCrop && cfg.hasValidCrop()) {
    const int x0 = std::clamp((int)std::lround(cfg.cropX0 * (float)w), 0, w - 1);
    const int y0 = std::clamp((int)std::lround(cfg.cropY0 * (float)h), 0, h - 1);
    const int x1 = std::clamp((int)std::lround(cfg.cropX1 * (float)w), x0 + 1, w);
    const int y1 = std::clamp((int)std::lround(cfg.cropY1 * (float)h), y0 + 1, h);
    if ((x1 - x0) >= 16 && (y1 - y0) >= 16) {
      img = img(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();
    }
  }

  return img;
}

// Full-resolution convenience entry point used by Recognizer::run().
inline cv::Mat applyImageCleanup(const cv::Mat& srcBgr, const ImageCleanupConfig& cfg,
                                 bool applyCrop) {
  if (srcBgr.empty() || !cfg.isActive()) return srcBgr;
  CleanupPrecompCache fullCache;
  if (!buildCleanupCache(srcBgr, cfg.rotateQuarter, /*maxLongEdge=*/0, &fullCache)) {
    return srcBgr;
  }
  return applyImageCleanupFast(fullCache, cfg, applyCrop);
}

}  // namespace tr
