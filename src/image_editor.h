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
  mutable cv::Mat periodicWmCleaned;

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
    periodicWmCleaned.release();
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
  cv::threshold(invGray, lineBin, 22, 255, cv::THRESH_BINARY);
  cv::Mat thickBlobs, thinOnly;
  cv::morphologyEx(lineBin, thickBlobs, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
  cv::subtract(lineBin, thickBlobs, thinOnly);

  const int hk = std::clamp(w / 16, 28, 120);
  const int vk = std::clamp(h / 14, 28, 120);
  cv::Mat hLines, vLines;
  cv::morphologyEx(thinOnly, hLines, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
  cv::morphologyEx(thinOnly, vLines, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
  cv::bitwise_or(guard, hLines, guard);
  cv::bitwise_or(guard, vLines, guard);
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

inline void cleanChromaStampChannelRecovery(cv::Mat& img, const cv::Mat& bg, const cv::Mat& mask,
                                            int bestChannel) {
  if (cv::countNonZero(mask) == 0) return;
  const int h = img.rows, w = img.cols;
  cv::Mat softMask;
  cv::GaussianBlur(mask, softMask, cv::Size(3, 3), 0);

  for (int y = 0; y < h; ++y) {
    uchar* p = img.ptr<uchar>(y);
    const uchar* bgp = bg.ptr<uchar>(y);
    const uchar* mp = softMask.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      const int m = mp[x];
      if (m == 0) continue;
      const float alpha = (float)m * (1.0f / 255.0f);
      const int chVal = p[3 * x + bestChannel];
      const int bgCh = std::max(1, (int)bgp[3 * x + bestChannel]);
      const float ratio = std::clamp((float)chVal / (float)bgCh, 0.0f, 1.0f);
      const float lifted =
          (ratio > 0.72f) ? std::min(1.0f, ratio + (ratio - 0.72f) * 0.85f) : ratio;
      for (int c = 0; c < 3; ++c) {
        const float target = std::clamp(lifted * (float)bgp[3 * x + c], 0.0f, 255.0f);
        const float orig = (float)p[3 * x + c];
        p[3 * x + c] =
            (uchar)std::clamp((int)std::lround(orig * (1.0f - alpha) + target * alpha), 0, 255);
      }
    }
  }
}

inline void cleanNeutralWatermarkBlend(cv::Mat& img, const cv::Mat& bg, const cv::Mat& mask,
                                       const cv::Mat& guard) {
  cv::Mat effective = mask.clone();
  if (!guard.empty()) effective.setTo(0, guard);
  if (cv::countNonZero(effective) == 0) return;

  cv::Mat softMask;
  cv::GaussianBlur(effective, softMask, cv::Size(3, 3), 0);
  const int h = img.rows, w = img.cols;
  for (int y = 0; y < h; ++y) {
    uchar* p = img.ptr<uchar>(y);
    const uchar* bgp = bg.ptr<uchar>(y);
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

// Exact non-destructive removal of periodic watermarks — covering 2D axis-aligned tiles,
// brick-staggered grids, arbitrary rotated <canvas> 2D Bravais lattices, AND dual-regime
// scrolling screenshots (un-sliced top viewport + scroll-stitched 1D fixed-overlay strips).
// Uses sub-pixel 2D FFT autocorrelation, neutral-chroma template extraction, physical
// watermark luminance estimation (C_wm & alpha) for exact alpha decompositing over both
// paper/shaded cells and dark text/AA strokes, and leaves non-watermark pixels untouched.
inline bool detectAndRemovePeriodicWatermark(cv::Mat& img, const cv::Mat& /*bg*/,
                                             const cv::Mat& gray, const cv::Mat& /*lab*/,
                                             const cv::Mat& guard) {
  const int h = img.rows, w = img.cols;
  if (w < 180 || h < 180) return false;

  // Horizontal 25x1 dilation estimates exact per-row cell background without vertical bleed
  // across zebra rows or table borders, while spanning across wide horizontal glyph strokes.
  cv::Mat localBg;
  cv::dilate(img, localBg, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(25, 1)));

  struct AcPeak {
    float wScore = 0.0f;
    float rawScore = 0.0f;
    int dx = 0;
    int dy = 0;
    double fx = 0.0;
    double fy = 0.0;
  };

  auto computeAcPeaks = [&](const cv::Mat& srcBgr, const cv::Mat& srcGray, const cv::Mat& srcBg,
                            int rx0, int ry0, int rw, int rh, int maxLX, int maxLY,
                            int guardYOffset, cv::Mat* outRawSc, cv::Mat* outOvRatio,
                            std::vector<AcPeak>* outPeaks) -> bool {
    outPeaks->clear();
    if (rw < 160 || rh < 160 || maxLX < 50 || maxLY < 50) return false;

    cv::Mat darkText = cv::Mat::zeros(rh, rw, CV_8U);
    for (int y = 0; y < rh; ++y) {
      const uchar* gp = srcGray.ptr<uchar>(ry0 + y) + rx0;
      uchar* dp = darkText.ptr<uchar>(y);
      for (int x = 0; x < rw; ++x) {
        if (gp[x] < 165) dp[x] = 255;
      }
    }
    cv::dilate(darkText, darkText, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));

    // Neutral-gray residual R: excludes dark text + AA halo, gridlines, and chromatic cell/pill
    // edges (where channel deltas diverge strongly, e.g. light-blue status badges).
    cv::Mat R = cv::Mat::zeros(rh, rw, CV_32F);
    double sumR = 0.0;
    int candCount = 0;
    for (int y = 0; y < rh; ++y) {
      const uchar* p = srcBgr.ptr<uchar>(ry0 + y) + rx0 * 3;
      const uchar* bgp = srcBg.ptr<uchar>(ry0 + y) + rx0 * 3;
      const uchar* grd =
          (guard.empty() || guardYOffset + ry0 + y >= guard.rows)
              ? nullptr
              : (guard.ptr<uchar>(guardYOffset + ry0 + y) + rx0);
      const uchar* dtp = darkText.ptr<uchar>(y);
      float* rp = R.ptr<float>(y);
      for (int x = 0; x < rw; ++x) {
        if (dtp[x] != 0 || (grd && grd[x] != 0)) continue;
        const int db = std::max(0, (int)bgp[3 * x] - (int)p[3 * x]);
        const int dg = std::max(0, (int)bgp[3 * x + 1] - (int)p[3 * x + 1]);
        const int dr = std::max(0, (int)bgp[3 * x + 2] - (int)p[3 * x + 2]);
        const int dmax = std::max({db, dg, dr});
        const int dmin = std::min({db, dg, dr});
        if (dmax >= 3 && dmax <= 72 && (dmax - dmin) <= std::max(5, (dmax * 3) / 10)) {
          const float rv = (float)std::min(25, dmax);
          rp[x] = rv;
          sumR += (double)rv;
          ++candCount;
        }
      }
    }
    if (candCount < 150) return false;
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
    const int minLagSq = 50 * 50;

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
        if (dx * dx + dy * dy < minLagSq || (dy == 0 && dx < 50) || rsc <= 0.0f) continue;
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

  auto estimateWatermarkPaintLum = [](std::vector<uchar>& darkIn, std::vector<uchar>& darkOut,
                                      std::vector<int>& coreDeltas, float* outInkFloor) -> float {
    if (outInkFloor) *outInkFloor = 0.0f;
    if (coreDeltas.size() < 20) return 0.0f;
    const size_t p90Idx = (coreDeltas.size() * 90) / 100;
    std::nth_element(coreDeltas.begin(), coreDeltas.begin() + (std::ptrdiff_t)p90Idx,
                     coreDeltas.end());
    const float peakD = (float)coreDeltas[p90Idx];
    if (darkOut.size() >= 25) {
      const size_t o20 = darkOut.size() / 5;
      std::nth_element(darkOut.begin(), darkOut.begin() + (std::ptrdiff_t)o20, darkOut.end());
      if (outInkFloor) *outInkFloor = (float)darkOut[o20];
    }
    if (darkIn.size() < 25 || darkOut.size() < 25 || peakD < 6.0f) return 0.0f;
    const size_t i20 = darkIn.size() / 5;
    const size_t o20 = darkOut.size() / 5;
    std::nth_element(darkIn.begin(), darkIn.begin() + (std::ptrdiff_t)i20, darkIn.end());
    const float fIn = (float)darkIn[i20];
    const float fOut = (float)darkOut[o20];
    const float dInk = fIn - fOut;
    if (dInk < 2.0f) return 0.0f;
    const float alphaPk = (peakD + dInk) / std::max(1.0f, 255.0f - fOut);
    if (alphaPk < 0.03f || alphaPk > 0.60f) return 0.0f;
    return std::clamp(fOut + dInk / alphaPk, 0.0f, 180.0f);
  };

  // 1) Probe native-resolution window (positioned 1/3 down on tall scrolling captures).
  const int detW = std::min(w, 1400);
  const int detH = std::min(h, 1400);
  const int ox = (w - detW) / 2;
  const int oy = (h > detH) ? std::min((h - detH) / 3, h - detH) : 0;
  const int maxLX = std::min((detW * 3) / 4, 960);
  const int maxLY = std::min((detH * 3) / 4, 680);

  cv::Mat rawSc1, ovRat1;
  std::vector<AcPeak> peaks1;
  const bool hasPeaks1 = computeAcPeaks(img, gray, localBg, ox, oy, detW, detH, maxLX, maxLY,
                                        /*guardYOffset=*/0, &rawSc1, &ovRat1, &peaks1);

  bool didStrip = false;
  int ySeam = h;
  int pyNom = 0;
  float cWmGlobal = 0.0f;
  float inkFloorGlobal = 0.0f;
  cv::Mat topOrigBgr, topOrigGray, topOrigBg;

  // ---------------------------------------------------------------------------
  // Stage A: 1D Vertical Scroll-Stitched Fixed-Overlay Watermark Strip (0, Py)
  // Handles scrolling captures where a `position: fixed` watermark repeats every
  // scroll step across `[ySeam, h)`, leaving `[0, ySeam)` for Stage B's 2D lattice.
  // ---------------------------------------------------------------------------
  if (hasPeaks1 && h >= 500) {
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

    if (pyInt >= 50 && h >= pyInt * 5) {
      // Check if an equally strong horizontal period (Px, 0) also correlates at (Px, pyInt);
      // if so, this is an ordinary 2D axis-aligned grid handled uniformly by Stage B.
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
        // Sub-pixel harmonic refinement of vertical period pyF (accurate to ~0.002 px even on
        // downscaled preview buffers so phase never drifts across 10,000+ rows).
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

        if (tilesY >= 5) {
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

          if (sampleTys.size() >= 4) {
            cv::Mat q25Mat = cv::Mat::zeros(pyNom, w, CV_8UC3);
            cv::Mat q45Mat = cv::Mat::zeros(pyNom, w, CV_8UC3);
            cv::Mat bgMedMat(pyNom, w, CV_8UC3, cv::Scalar(255, 255, 255));
            cv::Mat coreMask = cv::Mat::zeros(pyNom, w, CV_8U);

            int bVals[32], gVals[32], rVals[32];
            uchar bgB[32], bgG[32], bgR[32];
            for (int v = 0; v < pyNom; ++v) {
              uchar* p25 = q25Mat.ptr<uchar>(v);
              uchar* p45 = q45Mat.ptr<uchar>(v);
              uchar* pBg = bgMedMat.ptr<uchar>(v);
              uchar* pCore = coreMask.ptr<uchar>(v);
              for (int u = 0; u < w; ++u) {
                int cnt = 0;
                for (int ty : sampleTys) {
                  const int y = (int)std::lround((double)ty * pyF) + v;
                  if (y < 0 || y >= h) continue;
                  const uchar* p = img.ptr<uchar>(y) + 3 * u;
                  const uchar* bp = localBg.ptr<uchar>(y) + 3 * u;
                  bVals[cnt] = std::max(0, (int)bp[0] - (int)p[0]);
                  gVals[cnt] = std::max(0, (int)bp[1] - (int)p[1]);
                  rVals[cnt] = std::max(0, (int)bp[2] - (int)p[2]);
                  bgB[cnt] = bp[0];
                  bgG[cnt] = bp[1];
                  bgR[cnt] = bp[2];
                  if (++cnt >= 32) break;
                }
                if (cnt < 4) continue;
                std::sort(bVals, bVals + cnt);
                std::sort(gVals, gVals + cnt);
                std::sort(rVals, rVals + cnt);
                const int q25 = cnt / 4;
                const int q45 = fractionalPy ? ((cnt * 68) / 100) : ((cnt * 45) / 100);
                const int db = bVals[q25], dg = gVals[q25], dr = rVals[q25];
                const int dmax = std::max({db, dg, dr});
                const int dmin = std::min({db, dg, dr});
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

                if (dmax >= 4 && dmax <= 75 &&
                    (dmax - dmin) <= std::max(4, (dmax * 3) / 10)) {
                  pCore[u] = 255;
                }
              }
            }

            // Reject full-width horizontal rules or full-height vertical column borders.
            for (int v = 0; v < pyNom; ++v) {
              uchar* pCore = coreMask.ptr<uchar>(v);
              int rNz = 0;
              for (int u = 0; u < w; ++u) {
                if (pCore[u] != 0) ++rNz;
              }
              if (rNz * 100 >= w * 85) std::fill(pCore, pCore + w, (uchar)0);
            }
            for (int u = 0; u < w; ++u) {
              int cNz = 0;
              for (int v = 0; v < pyNom; ++v) {
                if (coreMask.at<uchar>(v, u) != 0) ++cNz;
              }
              if (cNz * 100 >= pyNom * 85) {
                for (int v = 0; v < pyNom; ++v) coreMask.at<uchar>(v, u) = 0;
              }
            }

            std::vector<int> coreDeltas;
            coreDeltas.reserve(4096);
            int maxCoreD = 0;
            for (int v = 0; v < pyNom; ++v) {
              const uchar* pCore = coreMask.ptr<uchar>(v);
              const uchar* p25 = q25Mat.ptr<uchar>(v);
              for (int u = 0; u < w; ++u) {
                if (pCore[u] == 0) continue;
                const int m = std::max({(int)p25[3 * u], (int)p25[3 * u + 1], (int)p25[3 * u + 2]});
                coreDeltas.push_back(m);
                maxCoreD = std::max(maxCoreD, m);
              }
            }

            if (coreDeltas.size() >= 30 && maxCoreD >= 6 &&
                (double)coreDeltas.size() <= 0.40 * (double)w * (double)pyNom) {
              cv::Mat coreDil3, coreDil7;
              cv::dilate(coreMask, coreDil3,
                         cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
              cv::dilate(coreMask, coreDil7,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));

              std::vector<uchar> darkIn, darkOut;
              darkIn.reserve(2048);
              darkOut.reserve(8192);
              for (size_t si = 0; si < sampleTys.size(); ++si) {
                const int ty = sampleTys[si];
                for (int v = 0; v < pyNom; ++v) {
                  const int y = (int)std::lround((double)ty * pyF) + v;
                  if (y < 0 || y >= h) continue;
                  const uchar* gp = gray.ptr<uchar>(y);
                  const uchar* cp = coreMask.ptr<uchar>(v);
                  const uchar* dp7 = coreDil7.ptr<uchar>(v);
                  for (int u = 0; u < w; ++u) {
                    const uchar gv = gp[u];
                    if (gv >= 55) continue;
                    if (cp[u] != 0) {
                      darkIn.push_back(gv);
                    } else if (si < 10 && dp7[u] == 0) {
                      darkOut.push_back(gv);
                    }
                  }
                }
              }
              cWmGlobal =
                  estimateWatermarkPaintLum(darkIn, darkOut, coreDeltas, &inkFloorGlobal);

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
                    const int fmin = std::min({f0, f1, f2});
                    if (fractionalPy && dp3[u] != 0 && fmax >= 1 && fmax <= 75 &&
                        (fmax - fmin) <= std::max(4, (fmax * 3) / 10)) {
                      srcD = p45 + 3 * u;
                      spm[u] = 255;
                    } else if (fmax >= 1 && fmax <= 10 && (fmax - fmin) <= 3) {
                      srcD = p45 + 3 * u;
                      if (fractionalPy) spm[u] = 255;
                    }
                  }
                  if (!srcD) continue;
                  for (int c = 0; c < 3; ++c) {
                    const float sc =
                        (255.0f - cWmGlobal) /
                        std::max(30.0f, (float)pBg[3 * u + c] - cWmGlobal);
                    dst[3 * u + c] =
                        (uchar)std::clamp((int)std::lround((float)srcD[c] * sc), 0, 110);
                  }
                }
              }

              auto rowToStripV = [&](int y) -> int {
                int ty = (int)std::floor((double)y / pyF);
                int v = y - (int)std::lround((double)ty * pyF);
                if (v < 0) {
                  --ty;
                  v = y - (int)std::lround((double)ty * pyF);
                }
                return std::clamp(v, 0, pyNom - 1);
              };

              // Find exact row ySeam where the scrolled strip repetition begins (Separates
              // un-scrolled top viewport [0, ySeam) from scrolled strips [ySeam, h)).
              const int scanLen = std::min(h, std::max(pyNom * 16, 2000));
              std::vector<float> rowOk((size_t)scanLen, 1.0f);
              std::vector<uint8_t> rowHasCore((size_t)scanLen, 0);
              for (int y = 0; y < scanLen; ++y) {
                const int v = rowToStripV(y);
                const uchar* cp = coreMask.ptr<uchar>(v);
                const uchar* p25 = q25Mat.ptr<uchar>(v);
                const uchar* p = img.ptr<uchar>(y);
                const uchar* bp = localBg.ptr<uchar>(y);
                const uchar* gp = gray.ptr<uchar>(y);
                int tot = 0, hits = 0;
                for (int u = 0; u < w; ++u) {
                  if (cp[u] == 0) continue;
                  ++tot;
                  if (gp[u] < 155) {
                    ++hits;
                    continue;
                  }
                  const int act = std::max({std::max(0, (int)bp[3 * u] - (int)p[3 * u]),
                                            std::max(0, (int)bp[3 * u + 1] - (int)p[3 * u + 1]),
                                            std::max(0, (int)bp[3 * u + 2] - (int)p[3 * u + 2])});
                  const int ref =
                      std::max({(int)p25[3 * u], (int)p25[3 * u + 1], (int)p25[3 * u + 2]});
                  if (act >= ref - 7 && act <= ref + 18) ++hits;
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

              // Snapshot the untouched top viewport [0, min(h, ySeam + pyNom)) BEFORE modifying
              // [ySeam, h) so Stage B can extract its 2D lattice on the full un-sliced first screen.
              if (ySeam > 0) {
                const int topSnapH = std::min(h, ySeam + pyNom);
                topOrigBgr = img(cv::Rect(0, 0, w, topSnapH)).clone();
                topOrigGray = gray(cv::Rect(0, 0, w, topSnapH)).clone();
                topOrigBg = localBg(cv::Rect(0, 0, w, topSnapH)).clone();
              }

              cv::Mat stripDarkGuard;
              if (fractionalPy) {
                stripDarkGuard = cv::Mat::zeros(h, w, CV_8U);
                for (int y = ySeam; y < h; ++y) {
                  const uchar* gp = gray.ptr<uchar>(y);
                  uchar* dgp = stripDarkGuard.ptr<uchar>(y);
                  for (int x = 0; x < w; ++x) {
                    if (gp[x] < 150) dgp[x] = 255;
                  }
                }
                cv::dilate(stripDarkGuard, stripDarkGuard,
                           cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
              }

              const float denomC = std::max(30.0f, 255.0f - cWmGlobal);
              for (int y = ySeam; y < h; ++y) {
                const int v = rowToStripV(y);
                const uchar* tp = tmpl255.ptr<uchar>(v);
                const uchar* spm = subpxMask.ptr<uchar>(v);
                const uchar* dgp = fractionalPy ? stripDarkGuard.ptr<uchar>(y) : nullptr;
                uchar* p = img.ptr<uchar>(y);
                const uchar* bp = localBg.ptr<uchar>(y);
                for (int x = 0; x < w; ++x) {
                  const uchar tb = tp[3 * x], tg = tp[3 * x + 1], tr = tp[3 * x + 2];
                  if ((tb | tg | tr) == 0) continue;
                  if (spm[x] != 0) {
                    if (dgp && dgp[x] != 0) continue;
                    const int ab = std::max(0, (int)bp[3 * x] - (int)p[3 * x]);
                    const int ag = std::max(0, (int)bp[3 * x + 1] - (int)p[3 * x + 1]);
                    const int ar = std::max(0, (int)bp[3 * x + 2] - (int)p[3 * x + 2]);
                    const int amx = std::max({ab, ag, ar});
                    const int amn = std::min({ab, ag, ar});
                    if (amx < 1 || amx > 75 || (amx - amn) > std::max(4, amx / 4)) continue;
                  }
                  const uchar tArr[3] = {tb, tg, tr};
                  for (int c = 0; c < 3; ++c) {
                    if (tArr[c] == 0) continue;
                    const float orig = (float)p[3 * x + c];
                    const float bgC = (float)bp[3 * x + c];
                    const float alpha = std::clamp((float)tArr[c] / denomC, 0.0f, 0.65f);
                    const float rest = (orig - alpha * cWmGlobal) / std::max(0.35f, 1.0f - alpha);
                    const float lo = (orig < cWmGlobal) ? std::min(orig, inkFloorGlobal) : 0.0f;
                    const float hi = std::max(orig, bgC);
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
  // Stage B: General Sub-Pixel 2D Bravais Lattice Removal (v1, v2)
  // Handles axis-aligned tiles, brick-staggered watermarks, arbitrarily rotated <canvas>
  // watermark lattices, AND the un-scrolled top viewport [0, ySeam) of scrolling captures.
  // ---------------------------------------------------------------------------
  if (didStrip && ySeam < 24) return true;

  const cv::Mat& s2Bgr = (didStrip && !topOrigBgr.empty()) ? topOrigBgr : img;
  const cv::Mat& s2Gray = (didStrip && !topOrigGray.empty()) ? topOrigGray : gray;
  const cv::Mat& s2Bg = (didStrip && !topOrigBg.empty()) ? topOrigBg : localBg;
  const int remH = s2Bgr.rows;
  const int applyH = didStrip ? remH : h;

  if (remH >= 160 && applyH > 0) {
    cv::Mat rawSc2, ovRat2;
    std::vector<AcPeak> peaks2;
    int mlx2 = maxLX, mly2 = maxLY;
    bool ok2 = false;
    if (!didStrip) {
      rawSc2 = rawSc1;
      ovRat2 = ovRat1;
      peaks2 = peaks1;
      ok2 = hasPeaks1;
    } else {
      const int dw2 = std::min(w, 1800);
      const int dh2 = std::min(remH, 1400);
      const int ox2 = (w - dw2) / 2;
      const int oy2 = (remH - dh2) / 2;
      mlx2 = std::min((dw2 * 3) / 4, 1024);
      mly2 = std::min((dh2 * 3) / 4, 640);
      ok2 = computeAcPeaks(s2Bgr, s2Gray, s2Bg, ox2, oy2, dw2, dh2, mlx2, mly2,
                           /*guardYOffset=*/0, &rawSc2, &ovRat2, &peaks2);
    }

    // Fallback for 1D horizontal-only or 1D vertical-only narrow strips when <2 independent vectors
    if (ok2 && !peaks2.empty()) {
      const float smax2 = peaks2.front().wScore;
      // Suppress weak character-shift sidelobes within 64px of a >1.35x stronger lattice peak.
      std::vector<AcPeak> cleanPks;
      cleanPks.reserve(peaks2.size());
      for (const auto& p : peaks2) {
        bool shadowed = false;
        for (const auto& po : peaks2) {
          const int ddx = p.dx - po.dx, ddy = p.dy - po.dy;
          if (po.wScore > p.wScore * 1.35f && ddx * ddx + ddy * ddy <= 64 * 64) {
            shadowed = true;
            break;
          }
        }
        if (!shadowed) cleanPks.push_back(p);
      }

      auto evalRawNeighborhood = [&](double qx, double qy, int rad) -> float {
        int ix0 = (int)std::lround(qx);
        int iy0 = (int)std::lround(qy);
        if (iy0 < 0) {
          ix0 = -ix0;
          iy0 = -iy0;
        }
        float best = -1.0f;
        for (int ky = -rad; ky <= rad; ++ky) {
          const int iy = iy0 + ky;
          if (iy < 0 || iy > mly2) continue;
          const float* rRow = rawSc2.ptr<float>(iy);
          const float* oRow = ovRat2.ptr<float>(iy);
          for (int kx = -rad; kx <= rad; ++kx) {
            const int ix = ix0 + kx;
            if (std::abs(ix) > mlx2 || ix * ix + iy * iy < 50 * 50) continue;
            if (oRow[ix + mlx2] < 0.14f) continue;
            best = std::max(best, rRow[ix + mlx2]);
          }
        }
        return best;
      };

      std::vector<AcPeak> cand2;
      for (const auto& p : cleanPks) {
        if (p.wScore >= std::max(0.095f, smax2 * 0.40f)) cand2.push_back(p);
      }

      struct BasisCand {
        double score = 0.0;
        double v1x = 0.0, v1y = 0.0;
        double v2x = 0.0, v2y = 0.0;
      };
      std::vector<BasisCand> bases;
      for (size_t i = 0; i < cand2.size(); ++i) {
        for (size_t j = i + 1; j < cand2.size(); ++j) {
          double x1 = cand2[i].fx, y1 = cand2[i].fy;
          double x2 = cand2[j].fx, y2 = cand2[j].fy;
          // 2D Gauss lattice reduction + centered/sub-harmonic primitivization.
          for (int outer = 0; outer < 4; ++outer) {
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
              if (hx * hx + hy * hy < 50.0 * 50.0) continue;
              if (std::fabs(hx * ky - hy * kx) < 4096.0) continue;
              if (evalRawNeighborhood(hx, hy, 3) >= 0.18f) {
                x1 = hx;
                y1 = hy;
                x2 = kx;
                y2 = ky;
                subdivided = true;
                break;
              }
            }
            if (!subdivided) break;
          }

          const double det = std::fabs(x1 * y2 - y1 * x2);
          const double len1 = std::hypot(x1, y1), len2 = std::hypot(x2, y2);
          if (det < 4096.0 || det > 450000.0 || det > 0.68 * (double)w * (double)remH) continue;
          if (len1 > 1400.0 || len2 > 1400.0 || det < 0.25 * len1 * len2) continue;

          const float s1 = std::max(0.0f, evalRawNeighborhood(x1, y1, 2));
          const float s2 = std::max(0.0f, evalRawNeighborhood(x2, y2, 2));
          const float h1 = evalRawNeighborhood(x1 + x2, y1 + y2, 3);
          const float h2 = evalRawNeighborhood(x1 - x2, y1 - y2, 3);
          const float h3 = evalRawNeighborhood(2.0 * x1, 2.0 * y1, 3);
          const float h4 = evalRawNeighborhood(2.0 * x2, 2.0 * y2, 3);
          const float maxH = std::max({h1, h2, h3, h4});
          if (maxH < std::max(0.09f, std::min(s1, s2) * 0.40f)) continue;

          bool dup = false;
          for (const auto& b : bases) {
            const double bdet = std::fabs(b.v1x * b.v2y - b.v1y * b.v2x);
            if (std::fabs(bdet - det) < det * 0.04 &&
                std::fabs( std::min(len1, len2) - std::min(std::hypot(b.v1x, b.v1y), std::hypot(b.v2x, b.v2y)) ) < 6.0) {
              dup = true;
              break;
            }
          }
          if (dup) continue;

          const double comb = ((double)s1 + (double)s2 + 0.5 * (double)maxH) /
                              (1.0 + 0.25 * std::log2(std::max(1.0, det / 8192.0)));
          bases.push_back({comb, x1, y1, x2, y2});
        }
      }
      std::sort(bases.begin(), bases.end(),
                [](const BasisCand& a, const BasisCand& b) { return a.score > b.score; });

      const size_t maxTry = std::min<size_t>(2, bases.size());
      for (size_t bi = 0; bi < maxTry; ++bi) {
        double v1x = bases[bi].v1x, v1y = bases[bi].v1y;
        double v2x = bases[bi].v2x, v2y = bases[bi].v2y;
        double det = v1x * v2y - v1y * v2x;
        if (std::fabs(det) < 4096.0) continue;

        // Weighted 2x2 least-squares refinement of (v1, v2) over all matching lattice peaks.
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
        if (std::fabs(det) < 4096.0 || std::fabs(det) > 500000.0) continue;

        const double inv00 = v2y / det, inv01 = -v2x / det;
        const double inv10 = -v1y / det, inv11 = v1x / det;

        // Bounding box of the Wigner-Seitz cell [-0.5, 0.5]^2 plus 4-pixel periodic halo.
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

        // Sample up to 16 occurrences per Wigner-Seitz cell (uninitialized cv::Mat avoids
        // zero-fill overhead; slotCnt tracks occupied slots).
        std::vector<uint8_t> slotCnt((size_t)detSz, 0);
        cv::Mat bufD(detSz, 16 * 3, CV_8U);
        cv::Mat bufBg(detSz, 16 * 3, CV_8U);

        const int sampleStepY = (remH > 2400) ? 2 : 1;
        for (int pass = 0; pass < sampleStepY; ++pass) {
          for (int y = pass; y < remH; y += sampleStepY) {
            const double dyc = (double)y - yc;
            double a = inv00 * (0.0 - xc) + inv01 * dyc;
            double b = inv10 * (0.0 - xc) + inv11 * dyc;
            const uchar* p = s2Bgr.ptr<uchar>(y);
            const uchar* bp = s2Bg.ptr<uchar>(y);
            for (int x = 0; x < w; ++x, a += inv00, b += inv10) {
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
        cv::Mat bgMedMat(th, tw, CV_8UC3, cv::Scalar(255, 255, 255));
        cv::Mat core2d = cv::Mat::zeros(th, tw, CV_8U);

        uchar cB[16], cG[16], cR[16], mB[16], mG[16], mR[16];
        for (int uy = 0; uy < th; ++uy) {
          uchar* p25 = q25Mat.ptr<uchar>(uy);
          uchar* p70 = q70Mat.ptr<uchar>(uy);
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
              mB[s] = bgp[3 * s];
              mG[s] = bgp[3 * s + 1];
              mR[s] = bgp[3 * s + 2];
            }
            std::sort(cB, cB + cnt);
            std::sort(cG, cG + cnt);
            std::sort(cR, cR + cnt);
            const int q25 = (cnt >= 4) ? (cnt / 4) : 0;
            const int db = cB[q25], dg = cG[q25], dr = cR[q25];
            p25[3 * ux] = (uchar)db;
            p25[3 * ux + 1] = (uchar)dg;
            p25[3 * ux + 2] = (uchar)dr;

            int nonInkCnt = 0;
            while (nonInkCnt < cnt && cG[nonInkCnt] <= 75) ++nonInkCnt;
            if (nonInkCnt >= 2) {
              const int q70 = std::min(nonInkCnt - 1, (nonInkCnt * 70) / 100);
              p70[3 * ux] = cB[q70];
              p70[3 * ux + 1] = cG[q70];
              p70[3 * ux + 2] = cR[q70];
            }

            const int mid = cnt / 2;
            std::nth_element(mB, mB + mid, mB + cnt);
            std::nth_element(mG, mG + mid, mG + cnt);
            std::nth_element(mR, mR + mid, mR + cnt);
            pBg[3 * ux] = mB[mid];
            pBg[3 * ux + 1] = mG[mid];
            pBg[3 * ux + 2] = mR[mid];

            const int dmax = std::max({db, dg, dr});
            const int dmin = std::min({db, dg, dr});
            const int minReq = (cnt == 2) ? 8 : 4;
            if (dmax >= minReq && dmax <= 75 &&
                (dmax - dmin) <= std::max(4, (dmax * 3) / 10)) {
              pCore[ux] = 255;
            }
          }
        }

        // Guard against axis-aligned zebra stripes or repeating gridlines inside the cell.
        const int effSpanW = std::max(16, (int)std::lround(std::max(std::fabs(v1x), std::fabs(v2x))));
        const int effSpanH = std::max(16, (int)std::lround(std::max(std::fabs(v1y), std::fabs(v2y))));
        for (int uy = 0; uy < th; ++uy) {
          uchar* pCore = core2d.ptr<uchar>(uy);
          int rNz = 0;
          for (int ux = 0; ux < tw; ++ux) {
            if (pCore[ux] != 0) ++rNz;
          }
          if (rNz * 100 >= effSpanW * 88) std::fill(pCore, pCore + tw, (uchar)0);
        }
        for (int ux = 0; ux < tw; ++ux) {
          int cNz = 0;
          for (int uy = 0; uy < th; ++uy) {
            if (core2d.at<uchar>(uy, ux) != 0) ++cNz;
          }
          if (cNz * 100 >= effSpanH * 88) {
            for (int uy = 0; uy < th; ++uy) core2d.at<uchar>(uy, ux) = 0;
          }
        }

        std::vector<int> coreDeltas2;
        coreDeltas2.reserve(2048);
        int maxCoreD2 = 0;
        for (int uy = 0; uy < th; ++uy) {
          const uchar* pCore = core2d.ptr<uchar>(uy);
          const uchar* p25 = q25Mat.ptr<uchar>(uy);
          for (int ux = 0; ux < tw; ++ux) {
            if (pCore[ux] == 0) continue;
            const int m = std::max({(int)p25[3 * ux], (int)p25[3 * ux + 1], (int)p25[3 * ux + 2]});
            coreDeltas2.push_back(m);
            maxCoreD2 = std::max(maxCoreD2, m);
          }
        }
        if (coreDeltas2.size() < 20 || maxCoreD2 < 6 ||
            (double)coreDeltas2.size() > 0.40 * std::fabs(det)) {
          continue;
        }

        // Estimate cWm2 (inherits Stage A's high-sample measurement when available, or measures
        // directly from dark ink under vs. outside the 2D lattice core).
        float cWm2 = cWmGlobal;
        float inkFloor2 = inkFloorGlobal;
        if (!didStrip) {
          std::vector<uchar> darkIn2, darkOut2;
          darkIn2.reserve(2048);
          darkOut2.reserve(8192);
          const int probeH = std::min(remH, 1600);
          for (int y = 0; y < probeH; ++y) {
            const double dyc = (double)y - yc;
            double a = inv00 * (0.0 - xc) + inv01 * dyc;
            double b = inv10 * (0.0 - xc) + inv11 * dyc;
            const uchar* gp = s2Gray.ptr<uchar>(y);
            for (int x = 0; x < w; ++x, a += inv00, b += inv10) {
              const uchar gv = gp[x];
              if (gv >= 55) continue;
              const double n1 = std::floor(a + 0.5);
              const double n2 = std::floor(b + 0.5);
              const int ux = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x) - minFx;
              const int uy = (int)std::lround(dyc - n1 * v1y - n2 * v2y) - minFy;
              if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;
              if (core2d.at<uchar>(uy, ux) != 0) {
                darkIn2.push_back(gv);
              } else if (darkOut2.size() < 8192) {
                darkOut2.push_back(gv);
              }
            }
          }
          cWm2 = estimateWatermarkPaintLum(darkIn2, darkOut2, coreDeltas2, &inkFloor2);
        }

        // Normalize core & q70 templates to 255-equivalent delta.
        cv::Mat coreT255 = cv::Mat::zeros(th, tw, CV_8UC3);
        cv::Mat q70T255 = cv::Mat::zeros(th, tw, CV_8UC3);
        for (int uy = 0; uy < th; ++uy) {
          const uchar* pCore = core2d.ptr<uchar>(uy);
          const uchar* p25 = q25Mat.ptr<uchar>(uy);
          const uchar* p70 = q70Mat.ptr<uchar>(uy);
          const uchar* pBg = bgMedMat.ptr<uchar>(uy);
          uchar* dc = coreT255.ptr<uchar>(uy);
          uchar* dq = q70T255.ptr<uchar>(uy);
          for (int ux = 0; ux < tw; ++ux) {
            if (slotCnt[(size_t)(uy * tw + ux)] < 2) continue;
            for (int c = 0; c < 3; ++c) {
              const float sc =
                  (255.0f - cWm2) / std::max(30.0f, (float)pBg[3 * ux + c] - cWm2);
              if (pCore[ux] != 0) {
                dc[3 * ux + c] =
                    (uchar)std::clamp((int)std::lround((float)p25[3 * ux + c] * sc), 0, 110);
              }
              dq[3 * ux + c] =
                  (uchar)std::clamp((int)std::lround((float)p70[3 * ux + c] * sc), 0, 110);
            }
          }
        }

        // Populate the 4-pixel periodic halo around the Wigner-Seitz boundary so 3x3/7x7
        // morphological dilations wrap seamlessly across tile borders with O(1) memory.
        for (int uy = 0; uy < th; ++uy) {
          const double fy = (double)(uy + minFy);
          uchar* pCore = core2d.ptr<uchar>(uy);
          uchar* dc = coreT255.ptr<uchar>(uy);
          uchar* dq = q70T255.ptr<uchar>(uy);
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
              const uchar* scP = coreT255.ptr<uchar>(wy) + 3 * wx;
              const uchar* sqP = q70T255.ptr<uchar>(wy) + 3 * wx;
              dc[3 * ux] = scP[0];
              dc[3 * ux + 1] = scP[1];
              dc[3 * ux + 2] = scP[2];
              dq[3 * ux] = sqP[0];
              dq[3 * ux + 1] = sqP[1];
              dq[3 * ux + 2] = sqP[2];
            }
          }
        }

        cv::Mat ring3, ring7, coreDil3T255;
        cv::dilate(core2d, ring3, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
        cv::dilate(core2d, ring7, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
        cv::dilate(coreT255, coreDil3T255,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

        // Tight 3x3 dark-ink guard on [0, applyH) protects text AA fringes from 1px subpixel
        // edge expansion while allowing verified 75%-consensus core decompositing everywhere.
        cv::Mat darkGuard = cv::Mat::zeros(applyH, w, CV_8U);
        for (int y = 0; y < applyH; ++y) {
          const uchar* gp = s2Gray.ptr<uchar>(y);
          uchar* dp = darkGuard.ptr<uchar>(y);
          for (int x = 0; x < w; ++x) {
            if (gp[x] < 150) dp[x] = 255;
          }
        }
        cv::dilate(darkGuard, darkGuard,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

        const float denom2 = std::max(30.0f, 255.0f - cWm2);
        for (int y = 0; y < applyH; ++y) {
          const double dyc = (double)y - yc;
          const bool inOverlap = didStrip && (y >= ySeam);
          double a = inv00 * (0.0 - xc) + inv01 * dyc;
          double b = inv10 * (0.0 - xc) + inv11 * dyc;
          uchar* p = img.ptr<uchar>(y);
          const uchar* sp = s2Bgr.ptr<uchar>(y);
          const uchar* bp = s2Bg.ptr<uchar>(y);
          const uchar* dgp = darkGuard.ptr<uchar>(y);
          for (int x = 0; x < w; ++x, a += inv00, b += inv10) {
            if (inOverlap &&
                (p[3 * x] != sp[3 * x] || p[3 * x + 1] != sp[3 * x + 1] ||
                 p[3 * x + 2] != sp[3 * x + 2])) {
              continue;
            }
            const double n1 = std::floor(a + 0.5);
            const double n2 = std::floor(b + 0.5);
            const int ux = (int)std::lround(((double)x - xc) - n1 * v1x - n2 * v2x) - minFx;
            const int uy = (int)std::lround(dyc - n1 * v1y - n2 * v2y) - minFy;
            if ((unsigned)ux >= (unsigned)tw || (unsigned)uy >= (unsigned)th) continue;

            uchar tArr[3] = {0, 0, 0};
            if (core2d.at<uchar>(uy, ux) != 0) {
              const uchar* tc = coreT255.ptr<uchar>(uy) + 3 * ux;
              tArr[0] = tc[0];
              tArr[1] = tc[1];
              tArr[2] = tc[2];
            } else if (dgp[x] == 0 && ring7.at<uchar>(uy, ux) != 0) {
              const int ab = std::max(0, (int)bp[3 * x] - (int)sp[3 * x]);
              const int ag = std::max(0, (int)bp[3 * x + 1] - (int)sp[3 * x + 1]);
              const int ar = std::max(0, (int)bp[3 * x + 2] - (int)sp[3 * x + 2]);
              const int amx = std::max({ab, ag, ar});
              const int amn = std::min({ab, ag, ar});
              if (amx >= 1 && amx <= 75 && (amx - amn) <= std::max(4, amx / 4)) {
                const uchar* tq = q70T255.ptr<uchar>(uy) + 3 * ux;
                const int qmx = std::max({(int)tq[0], (int)tq[1], (int)tq[2]});
                const int qmn = std::min({(int)tq[0], (int)tq[1], (int)tq[2]});
                const bool qNeutral = (qmx - qmn) <= std::max(4, (qmx * 3) / 10);
                if (ring3.at<uchar>(uy, ux) != 0) {
                  const uchar* td = coreDil3T255.ptr<uchar>(uy) + 3 * ux;
                  const int dmx = std::max({(int)td[0], (int)td[1], (int)td[2]});
                  if (qNeutral && qmx >= 4) {
                    tArr[0] = tq[0];
                    tArr[1] = tq[1];
                    tArr[2] = tq[2];
                  }
                  if (dmx >= 4 && std::abs(amx - dmx) <= 8) {
                    tArr[0] = std::max(tArr[0], td[0]);
                    tArr[1] = std::max(tArr[1], td[1]);
                    tArr[2] = std::max(tArr[2], td[2]);
                  }
                } else if (qNeutral && qmx >= 1 && qmx <= 12) {
                  tArr[0] = tq[0];
                  tArr[1] = tq[1];
                  tArr[2] = tq[2];
                }
              }
            }

            if ((tArr[0] | tArr[1] | tArr[2]) == 0) continue;
            for (int c = 0; c < 3; ++c) {
              if (tArr[c] == 0) continue;
              const float orig = (float)sp[3 * x + c];
              const float bgC = (float)bp[3 * x + c];
              const float alpha = std::clamp((float)tArr[c] / denom2, 0.0f, 0.65f);
              const float rest = (orig - alpha * cWm2) / std::max(0.35f, 1.0f - alpha);
              const float lo = (orig < cWm2) ? std::min(orig, inkFloor2) : 0.0f;
              const float hi = std::max(orig, bgC);
              p[3 * x + c] =
                  (uchar)std::clamp((int)std::lround(std::clamp(rest, lo, hi)), 0, 255);
            }
          }
        }
        return true;
      }
    }
  }

  return didStrip;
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
  cache->periodicWmCleaned.release();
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

// Fast (~3 ms) intelligent scan for red stamps, blue/purple stamps, and light gray watermarks.
inline SmartCleanupSuggestion autoDetectInterference(const CleanupPrecompCache& cache) {
  SmartCleanupSuggestion res;
  if (!cache.valid()) return res;
  const int h = cache.workBgr.rows, w = cache.workBgr.cols;
  const int totalPx = std::max(1, h * w);
  const int step = (std::max(h, w) > 700) ? 2 : 1;
  const int sampledTotal = std::max(1, totalPx / (step * step));

  int redCount = 0;
  int blueCount = 0;
  int wmCount = 0;
  int64_t blueSumB = 0, blueSumG = 0, blueSumR = 0;
  const bool hasRedBorder = !cache.redBorderGuard.empty();

  for (int y = 0; y < h; y += step) {
    const uchar* p = cache.workBgr.ptr<uchar>(y);
    const uchar* bgp = cache.bg.ptr<uchar>(y);
    const uchar* gp = cache.gray.ptr<uchar>(y);
    const uchar* lp = cache.lab.ptr<uchar>(y);
    const uchar* grd = cache.guard.ptr<uchar>(y);
    const uchar* rb = hasRedBorder ? cache.redBorderGuard.ptr<uchar>(y) : nullptr;
    for (int x = 0; x < w; x += step) {
      const int b = p[3 * x];
      const int g = p[3 * x + 1];
      const int r = p[3 * x + 2];
      if ((!rb || rb[x] == 0) && r >= 130 && (r - std::max(g, b)) >= 40 &&
          std::max(g, b) <= 225) {
        ++redCount;
      } else if (b >= 130 && (b - std::max(r, g)) >= 38 && std::max(r, g) <= 220) {
        ++blueCount;
        blueSumB += b;
        blueSumG += g;
        blueSumR += r;
      } else if (grd[x] == 0) {
        const int bgLum = (bgp[3 * x] + bgp[3 * x + 1] * 2 + bgp[3 * x + 2]) >> 2;
        if (gp[x] >= 145 && gp[x] <= bgLum - 10) {
          const float chroma =
              std::hypot((float)lp[3 * x + 1] - 128.0f, (float)lp[3 * x + 2] - 128.0f);
          if (chroma <= 22.0f) ++wmCount;
        }
      }
    }
  }

  const double redRatio = (double)redCount / (double)sampledTotal;
  const double blueRatio = (double)blueCount / (double)sampledTotal;
  const double wmRatio = (double)wmCount / (double)sampledTotal;

  res.foundRedStamp = (redCount >= 120 && redRatio >= 0.0018);
  res.foundBlueStamp = (blueCount >= 120 && blueRatio >= 0.0022);
  res.foundWatermark = (wmCount >= 600 && wmRatio >= 0.012);

  if (res.foundBlueStamp && blueCount > 0) {
    res.blueStampSample = editor_detail::makeColorSampleFromBgr(
        (uint8_t)std::clamp<int64_t>(blueSumB / blueCount, 0, 255),
        (uint8_t)std::clamp<int64_t>(blueSumG / blueCount, 0, 255),
        (uint8_t)std::clamp<int64_t>(blueSumR / blueCount, 0, 255), -1.0f, -1.0f);
  }

  if (res.foundRedStamp) res.summaryZh += L"红章";
  if (res.foundBlueStamp) {
    if (!res.summaryZh.empty()) res.summaryZh += L" + ";
    res.summaryZh += L"蓝章";
  }
  if (res.foundWatermark) {
    if (!res.summaryZh.empty()) res.summaryZh += L" + ";
    res.summaryZh += L"浅色水印";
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

    // 1) Quick intelligent red-stamp removal (channel recovery preserves dark text underneath).
    if (cfg.autoRedStamp) {
      cv::Mat redMask = cv::Mat::zeros(h, w, CV_8U);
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
      if (cv::countNonZero(redMask) > 0) {
        cv::dilate(redMask, redMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
        if (hasScope) cv::bitwise_and(redMask, scopeMask, redMask);
        editor_detail::cleanChromaStampChannelRecovery(img, cache.bg, redMask, /*bestChannel=*/2);
        refreshed = true;
      }
    }

    // 2) User eyedropper color samples (handles arbitrary watermark & seal colors).
    for (const auto& sample : cfg.colorSamples) {
      if (refreshed) {
        cv::cvtColor(img, curLab, cv::COLOR_BGR2Lab);
        refreshed = false;
      }
      cv::Mat sampleMask = cv::Mat::zeros(h, w, CV_8U);
      const bool isChromaStamp = sample.chroma >= 16.0f;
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

    // 3) Quick intelligent light/gray watermark removal (controlled by tolerance & scope).
    if (cfg.autoWatermark) {
      if (refreshed) {
        cv::cvtColor(img, curGray, cv::COLOR_BGR2GRAY);
        cv::cvtColor(img, curLab, cv::COLOR_BGR2Lab);
      }
      // First attempt exact periodic (tiled/staggered/rotated/scrolled) watermark extraction &
      // decompositing so non-watermark pixels stay 100% untouched. Cache the un-scoped result so
      // interactive brush/slider drags run in <10 ms even on 18MP scrolling screenshots.
      bool periodicDone = false;
      if (!hasScope) {
        if (!refreshed && cfg.protectText) {
          if (!cache.periodicWmTried) {
            cache.periodicWmTried = true;
            cv::Mat tmp = cache.workBgr.clone();
            cache.periodicWmOk = editor_detail::detectAndRemovePeriodicWatermark(
                tmp, cache.bg, cache.gray, cache.lab, cache.guard);
            if (cache.periodicWmOk) cache.periodicWmCleaned = tmp;
          }
          if (cache.periodicWmOk && !cache.periodicWmCleaned.empty()) {
            img = cache.periodicWmCleaned.clone();
            periodicDone = true;
          }
        } else {
          periodicDone =
              editor_detail::detectAndRemovePeriodicWatermark(img, cache.bg, curGray, curLab, guard);
        }
      }
      if (!periodicDone) {
        // Non-periodic fallback: protect dark text + AA halo (3x3 dilated) and H/V gridlines.
        cv::Mat safeGuard = guard.empty() ? cv::Mat::zeros(h, w, CV_8U) : guard.clone();
        if (cfg.protectText) {
          cv::Mat darkCore = cv::Mat::zeros(h, w, CV_8U);
          for (int y = 0; y < h; ++y) {
            const uchar* gp = curGray.ptr<uchar>(y);
            uchar* dp = darkCore.ptr<uchar>(y);
            for (int x = 0; x < w; ++x) {
              if (gp[x] < 105) dp[x] = 255;
            }
          }
          cv::dilate(darkCore, darkCore,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
          cv::bitwise_or(safeGuard, darkCore, safeGuard);
        }
        cv::Mat wmMask = cv::Mat::zeros(h, w, CV_8U);
        cv::Mat fringeCand = cv::Mat::zeros(h, w, CV_8U);
        const int minGray = std::clamp((int)std::lround(188.0f - (tol - 20.0f) * 1.0f), 140, 210);
        const float maxChromaSq = std::pow(std::clamp(16.0f + tol * 0.20f, 14.0f, 34.0f), 2.0f);
        for (int y = 0; y < h; ++y) {
          const uchar* gp = curGray.ptr<uchar>(y);
          const uchar* lp = curLab.ptr<uchar>(y);
          const uchar* bgp = cache.bg.ptr<uchar>(y);
          const uchar* sp = hasScope ? scopeMask.ptr<uchar>(y) : nullptr;
          uchar* dst = wmMask.ptr<uchar>(y);
          uchar* fdst = fringeCand.ptr<uchar>(y);
          for (int x = 0; x < w; ++x) {
            if (sp && sp[x] == 0) continue;
            const int gVal = gp[x];
            const int bgLum = (bgp[3 * x] + bgp[3 * x + 1] * 2 + bgp[3 * x + 2]) >> 2;
            if (gVal >= minGray && gVal <= bgLum - 1) {
              const float ca = (float)lp[3 * x + 1] - 128.0f;
              const float cb = (float)lp[3 * x + 2] - 128.0f;
              if (ca * ca + cb * cb <= maxChromaSq) {
                fdst[x] = 255;
                if (gVal <= bgLum - 6) dst[x] = 255;
              }
            }
          }
        }
        if (cv::countNonZero(wmMask) > 0) {
          cv::Mat expanded;
          cv::dilate(wmMask, expanded,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
          cv::bitwise_and(expanded, fringeCand, expanded);
          cv::bitwise_or(wmMask, expanded, wmMask);
          if (hasScope) cv::bitwise_and(wmMask, scopeMask, wmMask);
          editor_detail::cleanNeutralWatermarkBlend(img, cache.bg, wmMask, safeGuard);
        }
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
