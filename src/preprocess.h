#pragma once
// Lightweight pure-CV preprocessing for diverse table captures (photos, dark-mode
// screenshots, and captures with wide solid margins).
//
// Every step is gated so ordinary, tight, axis-aligned light-mode screenshots pass
// through untouched (zero Golden Test drift and near-zero latency).
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "dl_models.h"
#include "recognizer.h"

namespace tr {

struct PreprocessOptions {
  bool cropMargins = true;
  bool invertDarkMode = true;
  bool deskew = true;
  bool removeWatermark = true;
  bool removeRedStamp = false;
  bool normalizeScan = false;
  bool denoiseSpeckle = false;
  bool boostFadedInk = false;
  bool sharpenBlurry = false;
  bool stripWindowChrome = false;
  bool dewarpPerspective = false;
  bool cropTableRoi = false;
  bool userExplicitWatermark = false;
  bool any() const {
    return cropMargins || invertDarkMode || deskew || removeWatermark ||
           removeRedStamp || normalizeScan || denoiseSpeckle || boostFadedInk ||
           sharpenBlurry || stripWindowChrome || dewarpPerspective || cropTableRoi;
  }
};

struct PreprocessDetectionResult {
  PreprocessMode detectedMode = PreprocessMode::Auto;
  PreprocessOptions preprocessOpt{false, false, false, false, false, false};
  bool enableRefineLowConf = false;
  bool enableColorRules = false;
  GridSensitivity gridSensitivity = GridSensitivity::Auto;
  double skewAngleDeg = 0.0;
  int bgLuminanceP85 = 255;
  int bgUnevenness = 0;
  bool hasDarkBackground = false;
  bool hasWideMargins = false;
  bool hasWatermark = false;
  bool hasRedStamp = false;
  bool hasColorRules = false;
  bool hasSpeckleNoise = false;
  bool hasFadedInk = false;
  bool hasBlur = false;
  bool hasWindowChrome = false;
  bool hasPerspectiveSkew = false;
  bool hasTableRoiClutter = false;
  int inkFloorP02 = 0;
  double sharpnessRatio = 1.0;
  std::string modeKey;
  std::string modeNameZh;
  std::string reasonZh;
};

struct PreprocessInfo {
  bool cropped = false;
  bool invertedDarkMode = false;
  bool deskewed = false;
  bool watermarkRemoved = false;
  bool redStampRemoved = false;
  bool scanNormalized = false;
  bool speckleDenoised = false;
  bool fadedInkBoosted = false;
  bool blurSharpened = false;
  bool windowChromeStripped = false;
  bool perspectiveDewarped = false;
  bool tableRoiCropped = false;
  double deskewAngleDeg = 0.0;
  int cropX = 0;
  int cropY = 0;
};

namespace preprocess_detail {

inline int medianByte(std::vector<uchar>& v) {
  if (v.empty()) return 255;
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t)mid, v.end());
  return (int)v[mid];
}

// Crops uniform solid margins around a screenshot (e.g. desktop wallpaper or wide page
// whitespace) so SLANet_plus (488 px) and RT-DETR (640 px) keep maximum table resolution.
// Only triggers when margins account for at least 8% of width or height.
inline cv::Mat autoCropSolidMargins(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 120 || w < 120) return bgr;

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  // Estimate border background intensity from the 4 outer edges.
  std::vector<uchar> borderSamples;
  borderSamples.reserve((size_t)(2 * w + 2 * h));
  const uchar* topRow = gray.ptr<uchar>(0);
  const uchar* botRow = gray.ptr<uchar>(h - 1);
  for (int x = 0; x < w; x += 2) {
    borderSamples.push_back(topRow[x]);
    borderSamples.push_back(botRow[x]);
  }
  for (int y = 0; y < h; y += 2) {
    borderSamples.push_back(gray.at<uchar>(y, 0));
    borderSamples.push_back(gray.at<uchar>(y, w - 1));
  }
  const int bg = medianByte(borderSamples);
  const int diffTol = 10;

  auto rowIsUniform = [&](int y) {
    const uchar* p = gray.ptr<uchar>(y);
    int nonBg = 0;
    const int maxAllow = std::max(2, w / 200);
    for (int x = 0; x < w; ++x) {
      if (std::abs((int)p[x] - bg) > diffTol) {
        if (++nonBg > maxAllow) return false;
      }
    }
    return true;
  };
  auto colIsUniform = [&](int x, int y0, int y1) {
    int nonBg = 0;
    const int maxAllow = std::max(2, (y1 - y0) / 200);
    for (int y = y0; y < y1; ++y) {
      if (std::abs((int)gray.at<uchar>(y, x) - bg) > diffTol) {
        if (++nonBg > maxAllow) return false;
      }
    }
    return true;
  };

  int top = 0;
  while (top < h - 1 && rowIsUniform(top)) ++top;
  int bottom = h - 1;
  while (bottom > top && rowIsUniform(bottom)) --bottom;
  int left = 0;
  while (left < w - 1 && colIsUniform(left, top, bottom + 1)) ++left;
  int right = w - 1;
  while (right > left && colIsUniform(right, top, bottom + 1)) --right;

  const int pad = 12;
  const int x0 = std::max(0, left - pad);
  const int y0 = std::max(0, top - pad);
  const int x1 = std::min(w, right + 1 + pad);
  const int y1 = std::min(h, bottom + 1 + pad);
  const int newW = x1 - x0;
  const int newH = y1 - y0;
  if (newW < 64 || newH < 64) return bgr;

  const double savedW = 1.0 - (double)newW / (double)w;
  const double savedH = 1.0 - (double)newH / (double)h;
  if (savedW < 0.08 && savedH < 0.08) return bgr;

  if (info) {
    info->cropped = true;
    info->cropX = x0;
    info->cropY = y0;
  }
  return bgr(cv::Rect(x0, y0, newW, newH)).clone();
}

// Detects dark-mode tables (dark background + light text/rules, e.g. dark IDE/browser)
// and inverts them so PP-OCRv6, SLANet_plus, and wired_grid operate in their native
// light-background domain.
inline cv::Mat maybeInvertDarkMode(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 32 || w < 32) return bgr;

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  // Strided sample for speed (< 1 ms even on 4K images).
  const int stepY = std::max(1, h / 128);
  const int stepX = std::max(1, w / 128);
  std::vector<uchar> samples;
  samples.reserve(128 * 128);
  int brightCount = 0;
  int totalCount = 0;
  for (int y = 0; y < h; y += stepY) {
    const uchar* p = gray.ptr<uchar>(y);
    for (int x = 0; x < w; x += stepX) {
      const uchar v = p[x];
      samples.push_back(v);
      if (v > 150) ++brightCount;
      ++totalCount;
    }
  }
  const int med = medianByte(samples);
  const double brightRatio = totalCount > 0 ? (double)brightCount / (double)totalCount : 1.0;

  // Require both a clearly dark background median and a minority of bright pixels.
  if (med >= 105 || brightRatio >= 0.35) return bgr;

  cv::Mat inv;
  cv::bitwise_not(bgr, inv);
  if (info) info->invertedDarkMode = true;
  return inv;
}

// Removes non-periodic large translucent watermarks/logos (e.g. centered "DRAFT", hollow
// outline text, corporate logos, "第1页") and wide security wave / hatch underprints using
// row-preserving clean background interpolation so zebra rows and dark text stay crisp.
inline cv::Mat maybeRemoveWatermark(const cv::Mat& bgr, PreprocessInfo* info,
                                    bool userExplicit = false) {
  const int h = bgr.rows, w = bgr.cols;
  if (bgr.empty() || h < 140 || w < 140) return bgr;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  const bool wavesOnly = (info && info->watermarkRemoved);

  // Fast isolated page-stamp pass (e.g. large translucent "第1页" on high-res white forms where
  // dark ink occupancy inside the stamp box is <= 6%): preserves exact baseline behavior on
  // sparse-ink page stamps while rejecting shaded/zebra cells and text-dense regions.
  if (!wavesOnly && std::max(h, w) >= 2000) {
    cv::Mat hsv, sat, dark;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::extractChannel(hsv, sat, 1);
    cv::threshold(gray, dark, 100, 255, cv::THRESH_BINARY_INV);
    cv::Mat labels, stats, centroids;
    const int darkCount =
        cv::connectedComponentsWithStats(dark, labels, stats, centroids, 8, CV_32S);
    std::vector<int> glyphHeights;
    glyphHeights.reserve(512);
    for (int i = 1; i < darkCount; ++i) {
      const int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
      const int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
      const int area = stats.at<int>(i, cv::CC_STAT_AREA);
      if (area >= 20 && bh >= 6 && bh < 200 && bw < 300) glyphHeights.push_back(bh);
    }
    if (glyphHeights.size() >= 30) {
      std::nth_element(glyphHeights.begin(),
                       glyphHeights.begin() + (std::ptrdiff_t)(glyphHeights.size() / 2),
                       glyphHeights.end());
      const double medGlyph = (double)glyphHeights[glyphHeights.size() / 2];
      cv::Mat band, satMask, closed;
      cv::inRange(bgr, cv::Scalar(110, 110, 110), cv::Scalar(245, 245, 245), band);
      cv::threshold(sat, satMask, 45, 255, cv::THRESH_BINARY_INV);
      cv::bitwise_and(band, satMask, band);
      const int closeK = std::max(5, (int)std::lround(medGlyph * 0.9) | 1);
      cv::morphologyEx(band, closed, cv::MORPH_CLOSE,
                       cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(closeK, closeK)));
      cv::Mat clLabels, clStats, clCentroids;
      const int clCount =
          cv::connectedComponentsWithStats(closed, clLabels, clStats, clCentroids, 8, CV_32S);
      cv::Mat mask = cv::Mat::zeros(h, w, CV_8U);
      int accepted = 0;
      for (int i = 1; i < clCount; ++i) {
        const int bx = clStats.at<int>(i, cv::CC_STAT_LEFT);
        const int by = clStats.at<int>(i, cv::CC_STAT_TOP);
        const int bw = clStats.at<int>(i, cv::CC_STAT_WIDTH);
        const int bh = clStats.at<int>(i, cv::CC_STAT_HEIGHT);
        const int area = clStats.at<int>(i, cv::CC_STAT_AREA);
        if (area < 400 || bw > w * 9 / 10 || bh > h * 3 / 5) continue;
        if (bh < 2.5 * medGlyph || bw < 0.4 * bh) continue;
        const cv::Rect box(bx, by, bw, bh);
        const int bandPx = cv::countNonZero((band(box) > 0) & (clLabels(box) == i));
        if (bandPx < 100) continue;
        if ((double)cv::countNonZero(dark(box)) / (double)(bw * bh) > 0.06) continue;
        if ((double)bandPx / (double)(bw * bh) > 0.55) continue;
        mask(box) |= band(box);
        ++accepted;
      }
      if (accepted > 0) {
        const cv::Mat gridAndTextGuard = editor_detail::buildTextAndGridGuard(bgr, gray);
        cv::Mat dGuard;
        cv::dilate(gridAndTextGuard, dGuard,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
        mask.setTo(0, dGuard);
        if (cv::countNonZero(mask) >= 120) {
          cv::Rect bounds = cv::boundingRect(mask);
          const int pad = closeK + 2;
          bounds.x = std::max(0, bounds.x - pad);
          bounds.y = std::max(0, bounds.y - pad);
          bounds.width = std::min(w - bounds.x, bounds.width + 2 * pad);
          bounds.height = std::min(h - bounds.y, bounds.height + 2 * pad);
          cv::Mat bg;
          cv::dilate(bgr(bounds), bg,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(closeK, closeK)));
          cv::Mat out = bgr.clone();
          bg.copyTo(out(bounds), mask(bounds));
          if (info) info->watermarkRemoved = true;
          return out;
        }
      }
    }
  }

  cv::Mat out = bgr.clone();
  bool removedAny = false;

  // Neural watermark / logo detection (WatermarkDet_YOLO11) + LaMa Fourier inpainting:
  // targets compact opaque logos and stamp-like graphics while protecting live dark text.
  if (!wavesOnly && hasNeuralInpaintModel()) {
    std::vector<WatermarkBox> wmBoxes;
    if (tryNeuralDetectWatermarks(out, wmBoxes, userExplicit ? 0.45 : 0.58) && !wmBoxes.empty()) {
      const cv::Mat textGuard = editor_detail::buildTextAndGridGuard(out, gray);
      const cv::Mat localBg = editor_detail::estimateLocalPaperBg(out);
      cv::Mat neuralMask = cv::Mat::zeros(h, w, CV_8U);
      const double imgArea = static_cast<double>(w) * static_cast<double>(h);
      for (const auto& wb : wmBoxes) {
        const cv::Rect rc = wb.rect & cv::Rect(0, 0, w, h);
        const double areaFrac = imgArea > 0.0 ? (static_cast<double>(rc.area()) / imgArea) : 1.0;
        if (rc.width < 16 || rc.height < 16 || areaFrac > 0.30) continue;
        // Build mask of non-bg, non-text pixels inside the detected watermark box.
        int maskedPx = 0;
        for (int y = rc.y; y < rc.y + rc.height; ++y) {
          const uchar* p = out.ptr<uchar>(y);
          const uchar* bp = localBg.ptr<uchar>(y);
          const uchar* gp = textGuard.ptr<uchar>(y);
          uchar* mp = neuralMask.ptr<uchar>(y);
          for (int x = rc.x; x < rc.x + rc.width; ++x) {
            if (gp[x] > 0) continue;
            const int diff = std::abs((int)p[3 * x] - (int)bp[3 * x]) +
                             std::abs((int)p[3 * x + 1] - (int)bp[3 * x + 1]) +
                             std::abs((int)p[3 * x + 2] - (int)bp[3 * x + 2]);
            if (diff >= 24) {
              mp[x] = 255;
              ++maskedPx;
            }
          }
        }
        // Reject boxes that are almost empty of watermark pixels.
        if (maskedPx < 48) neuralMask(rc).setTo(0);
      }
      if (cv::countNonZero(neuralMask) >= 64) {
        cv::Mat inpainted;
        if (tryNeuralInpaint(out, neuralMask, inpainted) && !inpainted.empty()) {
          out = std::move(inpainted);
          cv::cvtColor(out, gray, cv::COLOR_BGR2GRAY);
          removedAny = true;
        }
      }
    }
  }

  const cv::Mat guard = editor_detail::buildTextAndGridGuard(out, gray);
  if (editor_detail::detectAndRemoveNonPeriodicWatermark(out, gray, guard, cv::Mat(),
                                                         /*probeOnly=*/false, wavesOnly,
                                                         userExplicit)) {
    removedAny = true;
  }
  if (removedAny) {
    if (info) info->watermarkRemoved = true;
    return out;
  }
  return bgr;
}

// Estimates small rotation angles (-15..+15 deg) from long straight segments using
// probabilistic Hough transform on a downscaled copy. Rotates only when >= 4 segments
// strongly agree on an angle >= 0.6 degrees.
// Detects a genuinely perspective-warped (non-rectangular convex quadrilateral) outer
// table or document frame. Returns ordered corners {TL, TR, BR, BL} in original image
// coordinates only when opposite edges exhibit clear perspective convergence or taper,
// ensuring clean axis-aligned screenshots never trigger a homography warp.
inline bool probePerspectiveQuad(const cv::Mat& bgr, std::array<cv::Point2f, 4>* outQuad) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 160 || w < 160) return false;

  const int maxDim = std::max(h, w);
  const double scale = maxDim > 800 ? (800.0 / (double)maxDim) : 1.0;
  cv::Mat scaled;
  if (scale < 1.0) {
    cv::resize(bgr, scaled,
               cv::Size(std::max(1, (int)std::lround(w * scale)),
                        std::max(1, (int)std::lround(h * scale))),
               0, 0, cv::INTER_AREA);
  } else {
    scaled = bgr;
  }
  const int sh = scaled.rows, sw = scaled.cols;
  const double imgArea = (double)sh * (double)sw;

  cv::Mat gray, blurred;
  cv::cvtColor(scaled, gray, cv::COLOR_BGR2GRAY);
  cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);

  auto tryMask = [&](const cv::Mat& binMask) -> bool {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) return false;
    std::sort(contours.begin(), contours.end(),
              [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
                return cv::contourArea(a) > cv::contourArea(b);
              });
    const size_t limit = std::min<size_t>(5, contours.size());
    for (size_t i = 0; i < limit; ++i) {
      const double area = cv::contourArea(contours[i]);
      if (area < imgArea * 0.22 || area > imgArea * 0.96) continue;
      const double peri = cv::arcLength(contours[i], true);
      if (peri < 100.0) continue;
      std::vector<cv::Point> approx;
      cv::approxPolyDP(contours[i], approx, 0.02 * peri, true);
      if (approx.size() != 4 || !cv::isContourConvex(approx)) continue;

      // Order corners: TL (min x+y), BR (max x+y), TR (min y-x), BL (max y-x).
      std::array<cv::Point2f, 4> q;
      int idxTL = 0, idxBR = 0, idxTR = 0, idxBL = 0;
      int minSum = approx[0].x + approx[0].y, maxSum = minSum;
      int minDiff = approx[0].y - approx[0].x, maxDiff = minDiff;
      for (int k = 1; k < 4; ++k) {
        const int s = approx[k].x + approx[k].y;
        const int d = approx[k].y - approx[k].x;
        if (s < minSum) { minSum = s; idxTL = k; }
        if (s > maxSum) { maxSum = s; idxBR = k; }
        if (d < minDiff) { minDiff = d; idxTR = k; }
        if (d > maxDiff) { maxDiff = d; idxBL = k; }
      }
      if (idxTL == idxTR || idxTL == idxBL || idxTL == idxBR ||
          idxTR == idxBL || idxTR == idxBR || idxBL == idxBR)
        continue;
      q[0] = approx[idxTL];
      q[1] = approx[idxTR];
      q[2] = approx[idxBR];
      q[3] = approx[idxBL];

      auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
        return std::hypot((double)(b.x - a.x), (double)(b.y - a.y));
      };
      const double topL = dist(q[0], q[1]);
      const double botL = dist(q[3], q[2]);
      const double leftL = dist(q[0], q[3]);
      const double rightL = dist(q[1], q[2]);
      if (std::min(topL, botL) < sw * 0.20 || std::min(leftL, rightL) < sh * 0.20) continue;

      const double horizRatio = std::min(topL, botL) / std::max(topL, botL);
      const double vertRatio = std::min(leftL, rightL) / std::max(leftL, rightL);
      if (horizRatio < 0.65 || vertRatio < 0.65) continue;

      // Verify all 4 interior angles are plausible (60..120 deg).
      auto cornerAngleDeg = [](const cv::Point2f& prev, const cv::Point2f& cur,
                               const cv::Point2f& next) {
        const double ux = prev.x - cur.x, uy = prev.y - cur.y;
        const double vx = next.x - cur.x, vy = next.y - cur.y;
        const double den = std::hypot(ux, uy) * std::hypot(vx, vy);
        if (den < 1e-6) return 0.0;
        const double c = std::clamp((ux * vx + uy * vy) / den, -1.0, 1.0);
        return std::acos(c) * (180.0 / CV_PI);
      };
      bool anglesOk = true;
      for (int k = 0; k < 4; ++k) {
        const double ang = cornerAngleDeg(q[(k + 3) % 4], q[k], q[(k + 1) % 4]);
        if (ang < 60.0 || ang > 120.0) {
          anglesOk = false;
          break;
        }
      }
      if (!anglesOk) continue;

      // Reject quads with two opposite edges clamped flush to the image boundary:
      // a genuine perspective-skewed page cannot span flush edge-to-edge along an
      // axis-aligned frame; such quads arise from full-width screenshots with
      // uneven header/footer steps.
      const bool leftFlush = (q[0].x <= 2.5f && q[3].x <= 2.5f);
      const bool rightFlush = (q[1].x >= (float)(sw - 3) && q[2].x >= (float)(sw - 3));
      const bool topFlush = (q[0].y <= 2.5f && q[1].y <= 2.5f);
      const bool botFlush = (q[2].y >= (float)(sh - 3) && q[3].y >= (float)(sh - 3));
      if ((leftFlush && rightFlush) || (topFlush && botFlush)) continue;

      // Require genuine perspective convergence or trapezoidal taper (not a clean rectangle).
      const double topAng = std::atan2(q[1].y - q[0].y, q[1].x - q[0].x) * (180.0 / CV_PI);
      const double botAng = std::atan2(q[2].y - q[3].y, q[2].x - q[3].x) * (180.0 / CV_PI);
      const double leftAng = std::atan2(q[3].y - q[0].y, q[3].x - q[0].x) * (180.0 / CV_PI);
      const double rightAng = std::atan2(q[2].y - q[1].y, q[2].x - q[1].x) * (180.0 / CV_PI);
      const double hDiff = std::fabs(topAng - botAng);
      const double vDiff = std::fabs(leftAng - rightAng);
      const bool hasTaper = (horizRatio <= 0.96 || vertRatio <= 0.96);
      const bool hasConvergence = (hDiff >= 2.0 || vDiff >= 2.0);
      if (!hasTaper && !hasConvergence) continue;

      if (outQuad) {
        const float invS = (float)(1.0 / scale);
        for (int k = 0; k < 4; ++k) {
          (*outQuad)[k] = cv::Point2f(std::clamp(q[k].x * invS, 0.0f, (float)(w - 1)),
                                      std::clamp(q[k].y * invS, 0.0f, (float)(h - 1)));
        }
      }
      return true;
    }
    return false;
  };

  // Pass 1: Canny edges + morphological closing to connect outer table/page frame.
  cv::Mat edges, closed;
  cv::Canny(blurred, edges, 40, 120, 3);
  cv::morphologyEx(edges, closed, cv::MORPH_CLOSE,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
  if (tryMask(closed)) return true;

  // Pass 2: Adaptive threshold fallback for low-contrast / shadowed phone photos.
  cv::Mat adapt;
  cv::adaptiveThreshold(blurred, adapt, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv::THRESH_BINARY_INV, 25, 10);
  cv::morphologyEx(adapt, closed, cv::MORPH_CLOSE,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
  return tryMask(closed);
}

inline cv::Mat maybeDewarpPerspective(const cv::Mat& bgr, PreprocessInfo* info) {
  // Deep-learning-first document geometric & curved unwarping (UVDoc): handles both
  // 4-point perspective tilt and curved/folded paper photos without requiring a closed
  // rectangular page border. Falls back to CV homography when UVDoc is absent.
  if (hasNeuralUnwarpModel()) {
    cv::Mat unwarped;
    if (tryNeuralUnwarp(bgr, unwarped) && !unwarped.empty()) {
      if (info) info->perspectiveDewarped = true;
      return unwarped;
    }
  }

  std::array<cv::Point2f, 4> src;
  if (!probePerspectiveQuad(bgr, &src)) return bgr;

  auto dist = [](const cv::Point2f& a, const cv::Point2f& b) {
    return std::hypot((double)(b.x - a.x), (double)(b.y - a.y));
  };
  const int rawW = (int)std::lround(std::max(dist(src[0], src[1]), dist(src[3], src[2])));
  const int rawH = (int)std::lround(std::max(dist(src[0], src[3]), dist(src[1], src[2])));
  const int maxOut = std::max(bgr.cols, bgr.rows) * 2;
  if (rawW < 64 || rawH < 64 || rawW > maxOut || rawH > maxOut) return bgr;

  const int pad = 8;
  const int outW = rawW + 2 * pad;
  const int outH = rawH + 2 * pad;
  cv::Point2f srcPts[4] = {src[0], src[1], src[2], src[3]};
  cv::Point2f dstPts[4] = {
      cv::Point2f((float)pad, (float)pad),
      cv::Point2f((float)(pad + rawW - 1), (float)pad),
      cv::Point2f((float)(pad + rawW - 1), (float)(pad + rawH - 1)),
      cv::Point2f((float)pad, (float)(pad + rawH - 1)),
  };
  cv::Mat H = cv::getPerspectiveTransform(srcPts, dstPts);
  cv::Mat warped;
  cv::warpPerspective(bgr, warped, H, cv::Size(outW, outH), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
  if (info) info->perspectiveDewarped = true;
  return warped;
}

inline cv::Mat maybeDeskew(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 80 || w < 80) return bgr;

  const int maxDim = std::max(h, w);
  const bool highResPage = (maxDim >= 1800);
  const double probeTarget = highResPage ? 1600.0 : 960.0;
  const double scale = maxDim > probeTarget ? (probeTarget / (double)maxDim) : 1.0;
  // `small` is a macro in the Windows RPC headers (`#define small char`), so the
  // downscaled copy needs a different name.
  cv::Mat scaled;
  if (scale < 1.0)
    cv::resize(bgr, scaled, cv::Size(std::max(1, (int)std::lround(w * scale)),
                                     std::max(1, (int)std::lround(h * scale))));
  else
    scaled = bgr;

  cv::Mat gray, edges;
  cv::cvtColor(scaled, gray, cv::COLOR_BGR2GRAY);
  cv::Canny(gray, edges, 50, 150, 3);

  const double minLineLen = std::max(40.0, (double)std::min(scaled.rows, scaled.cols) * 0.15);
  const double thetaStep = highResPage ? (CV_PI / 1800.0) : (CV_PI / 360.0);
  std::vector<cv::Vec4i> lines;
  cv::HoughLinesP(edges, lines, 1.0, thetaStep, 50, minLineLen, 8.0);
  if (highResPage && lines.size() < 12) {
    cv::Mat faintEdges;
    cv::Canny(gray, faintEdges, 18, 60, 3);
    cv::HoughLinesP(faintEdges, lines, 1.0, thetaStep, 65, minLineLen, 10.0);
  }
  if (lines.size() < 4) return bgr;

  struct AngleSample {
    double deg;
    double weight;
  };
  std::vector<AngleSample> samples;
  samples.reserve(lines.size());
  for (const auto& l : lines) {
    const double dx = (double)(l[2] - l[0]);
    const double dy = (double)(l[3] - l[1]);
    const double len = std::hypot(dx, dy);
    if (len < minLineLen) continue;
    double deg = std::atan2(dy, dx) * (180.0 / CV_PI);
    // Normalize both near-horizontal (0 deg) and near-vertical (+-90 deg) segments
    // into [-45, 45].
    while (deg > 45.0) deg -= 90.0;
    while (deg < -45.0) deg += 90.0;
    if (std::fabs(deg) <= 15.0) samples.push_back({deg, len});
  }
  if (samples.size() < 4) return bgr;

  std::sort(samples.begin(), samples.end(),
            [](const AngleSample& a, const AngleSample& b) { return a.deg < b.deg; });
  double totalW = 0.0;
  for (const auto& s : samples) totalW += s.weight;
  double acc = 0.0;
  double medDeg = 0.0;
  for (const auto& s : samples) {
    acc += s.weight;
    if (acc >= totalW * 0.5) {
      medDeg = s.deg;
      break;
    }
  }
  const double minMedDeg = highResPage ? 0.20 : 0.60;
  if (std::fabs(medDeg) < minMedDeg) return bgr;

  // Verify strong consensus around the weighted median angle.
  double inlierW = 0.0;
  int inlierCount = 0;
  double sumDegW = 0.0;
  const double inlierTol = (std::fabs(medDeg) < 0.6) ? 0.35 : 1.0;
  for (const auto& s : samples) {
    if (std::fabs(s.deg - medDeg) <= inlierTol) {
      inlierW += s.weight;
      sumDegW += s.deg * s.weight;
      ++inlierCount;
    }
  }
  if (inlierCount < 4 || inlierW < totalW * 0.60) return bgr;

  const double angleDeg = sumDegW / inlierW;
  const double absAngle = std::fabs(angleDeg);
  if (absAngle > 15.0) return bgr;
  if (absAngle < 0.6) {
    // Sub-0.6 deg tilt on high-resolution scanned pages (e.g. 0.45 deg across 3300 px)
    // shifts 1-2 px rules by >25 pixels across the page, blinding 1D axis projections.
    // Only trigger fine-angle deskew when lateral pixel drift >= 6 px with high consensus.
    const double lateralDriftPx =
        static_cast<double>(maxDim) * std::sin(absAngle * (CV_PI / 180.0));
    if (!highResPage || absAngle < 0.22 || lateralDriftPx < 6.0 ||
        inlierCount < 8 || inlierW < totalW * 0.65) {
      return bgr;
    }
  }

  const cv::Point2f center((float)w * 0.5f, (float)h * 0.5f);
  cv::Mat M = cv::getRotationMatrix2D(center, angleDeg, 1.0);
  const double cosA = std::fabs(M.at<double>(0, 0));
  const double sinA = std::fabs(M.at<double>(0, 1));
  const int newW = (int)std::ceil((double)w * cosA + (double)h * sinA);
  const int newH = (int)std::ceil((double)h * cosA + (double)w * sinA);
  M.at<double>(0, 2) += (double)(newW - w) * 0.5;
  M.at<double>(1, 2) += (double)(newH - h) * 0.5;

  cv::Mat rotated;
  cv::warpAffine(bgr, rotated, M, cv::Size(newW, newH), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
  if (info) {
    info->deskewed = true;
    info->deskewAngleDeg = angleDeg;
  }
  return rotated;
}


// Tighter, strided margin crop tailored for rasterized PDF pages (which routinely carry
// 10-25% uniform white page margins). Removing those margins gives DetModel, SLANet_plus
// (488 px), and RT-DETR (640 px) substantially more effective resolution on the table.
inline cv::Mat cropPdfMargins(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 120 || w < 120) return bgr;

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  std::vector<uchar> borderSamples;
  borderSamples.reserve((size_t)(w + h));
  const uchar* topRow = gray.ptr<uchar>(0);
  const uchar* botRow = gray.ptr<uchar>(h - 1);
  for (int x = 0; x < w; x += 2) {
    borderSamples.push_back(topRow[x]);
    borderSamples.push_back(botRow[x]);
  }
  for (int y = 0; y < h; y += 2) {
    borderSamples.push_back(gray.at<uchar>(y, 0));
    borderSamples.push_back(gray.at<uchar>(y, w - 1));
  }
  const int bg = medianByte(borderSamples);
  const int diffTol = 12;
  const int stepX = w > 1200 ? 2 : 1;
  const int stepY = h > 1200 ? 2 : 1;

  auto rowIsUniform = [&](int y) {
    const uchar* p = gray.ptr<uchar>(y);
    int nonBg = 0;
    const int sampledW = (w + stepX - 1) / stepX;
    const int maxAllow = std::max(2, sampledW / 200);
    for (int x = 0; x < w; x += stepX) {
      if (std::abs((int)p[x] - bg) > diffTol) {
        if (++nonBg > maxAllow) return false;
      }
    }
    return true;
  };
  auto colIsUniform = [&](int x, int y0, int y1) {
    int nonBg = 0;
    const int sampledH = (y1 - y0 + stepY - 1) / stepY;
    const int maxAllow = std::max(2, sampledH / 200);
    for (int y = y0; y < y1; y += stepY) {
      if (std::abs((int)gray.at<uchar>(y, x) - bg) > diffTol) {
        if (++nonBg > maxAllow) return false;
      }
    }
    return true;
  };

  int top = 0;
  while (top < h - 1 && rowIsUniform(top)) ++top;
  int bottom = h - 1;
  while (bottom > top && rowIsUniform(bottom)) --bottom;
  int left = 0;
  while (left < w - 1 && colIsUniform(left, top, bottom + 1)) ++left;
  int right = w - 1;
  while (right > left && colIsUniform(right, top, bottom + 1)) --right;

  const int pad = 16;
  const int x0 = std::max(0, left - pad);
  const int y0 = std::max(0, top - pad);
  const int x1 = std::min(w, right + 1 + pad);
  const int y1 = std::min(h, bottom + 1 + pad);
  const int newW = x1 - x0;
  const int newH = y1 - y0;
  if (newW < 64 || newH < 64) return bgr;

  const double savedW = 1.0 - (double)newW / (double)w;
  const double savedH = 1.0 - (double)newH / (double)h;
  if (savedW < 0.04 && savedH < 0.04) return bgr;

  if (info) {
    info->cropped = true;
    info->cropX = x0;
    info->cropY = y0;
  }
  return bgr(cv::Rect(x0, y0, newW, newH)).clone();
}

// Suppresses multi-row red and blue/purple official seals overlaid on tables using exact
// two-channel physical transmittance recovery and row-interpolated untinted background,
// preserving both underlying dark text and small glyph-sized red numbers or VAT borders.
inline cv::Mat maybeRemoveRedStamp(const cv::Mat& bgr, PreprocessInfo* info) {
  if (bgr.empty() || bgr.rows < 120 || bgr.cols < 120) return bgr;
  cv::Mat out = bgr.clone();
  if (editor_detail::detectAndCleanChromaStamps(out, /*probeOnly=*/false)) {
    if (info) info->redStampRemoved = true;
    return out;
  }
  return bgr;
}

// Normalizes uneven paper background and grayish tint on scanned PDF pages while acting
// as a < 1 ms no-op on clean white digital PDF renders (background p85 >= 248).
inline cv::Mat maybeNormalizeScannedPage(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 120 || w < 120) return bgr;

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  const int stepY = std::max(1, h / 128);
  const int stepX = std::max(1, w / 128);
  std::vector<uchar> samples;
  samples.reserve(128 * 128);
  for (int y = 0; y < h; y += stepY) {
    const uchar* p = gray.ptr<uchar>(y);
    for (int x = 0; x < w; x += stepX) samples.push_back(p[x]);
  }
  if (samples.size() < 64) return bgr;

  const size_t i85 = (samples.size() * 85) / 100;
  const size_t i15 = (samples.size() * 15) / 100;
  std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)i85, samples.end());
  const int p85 = (int)samples[i85];
  if (p85 >= 248 || p85 < 165) return bgr;  // clean digital white page or dark page

  std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)i15,
                   samples.begin() + (std::ptrdiff_t)i85);
  const int p15 = (int)samples[i15];
  if (p85 - p15 < 25) return bgr;

  // Estimate smooth local illumination at 1/8 resolution and divide out shadows/tint.
  const int sw = std::max(16, w / 8);
  const int sh = std::max(16, h / 8);
  cv::Mat smallBgr, bgSmall, bgFull;
  cv::resize(bgr, smallBgr, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
  const int dilK = std::max(7, (std::min(sw, sh) / 24) | 1);
  cv::dilate(smallBgr, bgSmall, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(dilK, dilK)));
  cv::GaussianBlur(bgSmall, bgSmall, cv::Size(0, 0), 3.0);
  cv::resize(bgSmall, bgFull, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);

  cv::Mat out(h, w, CV_8UC3);
  for (int y = 0; y < h; ++y) {
    const uchar* s = bgr.ptr<uchar>(y);
    const uchar* b = bgFull.ptr<uchar>(y);
    uchar* d = out.ptr<uchar>(y);
    for (int x = 0; x < w * 3; ++x) {
      const int denom = std::max(64, (int)b[x]);
      const int val = ((int)s[x] * 255 + (denom / 2)) / denom;
      d[x] = (uchar)std::min(255, val);
    }
  }
  if (info) info->scanNormalized = true;
  return out;
}

// Removes periodic translucent watermarks (diagonal, horizontal, vertical, brick-staggered,
// colored, gradient, multiply, dual-polarity, dark-mode, and scroll-stitched fixed strips)
// using exact sub-pixel 2D Bravais lattice autocorrelation & alpha decompositing, leaving
// clean non-watermarked tables byte-for-byte untouched.
inline cv::Mat maybeRemoveDiagonalWatermark(const cv::Mat& bgr, PreprocessInfo* info,
                                            bool userExplicit = false) {
  if (bgr.empty() || bgr.rows < 180 || bgr.cols < 180) return bgr;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  cv::Mat out = bgr.clone();
  if (editor_detail::detectAndRemoveChromaticWatermark(out, gray, /*probeOnly=*/false)) {
    if (info) info->watermarkRemoved = true;
    return out;
  }
  const cv::Mat guard = editor_detail::buildTextAndGridGuard(out, gray);
  if (editor_detail::detectAndRemovePeriodicWatermark(out, cv::Mat(), gray, cv::Mat(), guard,
                                                      /*probeOnly=*/false, userExplicit)) {
    if (info) info->watermarkRemoved = true;
    return out;
  }
  return bgr;
}

// Removes high-chroma interference overlays (official stamps, red/blue handwritten
// annotations, ovals, strikethroughs, wavy lines, checkmarks) while preserving both
// underlying dark table text and legitimate non-overlapping colored table text/fills.
//
// Two-stage geometric gate:
//   Stage 1 (image gate): activates ONLY when at least one thin high-chroma stroke
//     component physically crosses a neutral dark table grid line (present on both sides)
//     AND actually covers neutral dark text, with >= 85% free colored pixels (excludes
//     ClearType subpixel fringes, colored headers, zebra fills, and embedded diagrams).
//     A strikethrough must also run through dark text rather than along a table border.
//   Stage 2 (dominant-channel restoration): for each crossing or text-overlapping colored
//     component, replaces colored pixels using the ink's dominant RGB channel so the ink
//     disappears into the local background while alpha-blended black text underneath is
//     recovered cleanly.
inline cv::Mat maybeRemoveColoredOverlays(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 120 || w < 120) return bgr;

  // Zero-allocation pre-scan: clean grayscale/neutral tables exit immediately without
  // allocating gray, darkNeutral, or 3 full-resolution channel masks.
  int chCounts[3] = {0, 0, 0};
  for (int y = 0; y < h; ++y) {
    const uchar* bp = bgr.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      const int b = bp[3 * x], g = bp[3 * x + 1], r = bp[3 * x + 2];
      const int mn = std::min({b, g, r});
      const int rDom = r - std::max(g, b);
      const int bDom = b - std::max(r, g);
      const int gDom = g - std::max(r, b);
      if (rDom >= 36 && mn <= 205 && rDom * 255 >= 48 * std::max(1, r)) {
        ++chCounts[2];
      } else if (bDom >= 42 && mn <= 205 && bDom * 255 >= 55 * std::max(1, b)) {
        ++chCounts[0];
      } else if (gDom >= 42 && mn <= 185 && gDom * 255 >= 55 * std::max(1, g)) {
        ++chCounts[1];
      }
    }
  }
  if (chCounts[0] + chCounts[1] + chCounts[2] < 80) return bgr;

  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  cv::Mat darkNeutral = cv::Mat::zeros(h, w, CV_8U);
  for (int y = 0; y < h; ++y) {
    const uchar* bp = bgr.ptr<uchar>(y);
    const uchar* gp = gray.ptr<uchar>(y);
    uchar* dnp = darkNeutral.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      if (gp[x] < 150) {
        const int b = bp[3 * x], g = bp[3 * x + 1], r = bp[3 * x + 2];
        if (std::max({b, g, r}) - std::min({b, g, r}) < 30) dnp[x] = 255;
      }
    }
  }

  // Neutral dark table grid lines (H and V).
  const int hk = std::max(30, w / 10);
  const int vk = std::max(30, h / 8);
  cv::Mat hlines, vlines, grid, gridDil;
  cv::morphologyEx(darkNeutral, hlines, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
  cv::morphologyEx(darkNeutral, vlines, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
  darkNeutral.release();
  cv::bitwise_or(hlines, vlines, grid);
  cv::dilate(grid, gridDil, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
  grid.release();

  // Neutral dark table text (excluding grid lines).
  cv::Mat darkText = cv::Mat::zeros(h, w, CV_8U);
  for (int y = 0; y < h; ++y) {
    const uchar* bp = bgr.ptr<uchar>(y);
    const uchar* gp = gray.ptr<uchar>(y);
    const uchar* gdp = gridDil.ptr<uchar>(y);
    uchar* dtp = darkText.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      if (gdp[x]) continue;
      const int b = bp[3 * x], g = bp[3 * x + 1], r = bp[3 * x + 2];
      const int chroma = std::max({b, g, r}) - std::min({b, g, r});
      if (gp[x] < 95 && chroma < 28) dtp[x] = 255;
    }
  }
  gray.release();
  gridDil.release();
  cv::Mat darkTextDil;
  cv::dilate(darkText, darkTextDil, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
  darkText.release();

  struct EraseJob {
    int domCh = 2;
    cv::Rect roi;
    cv::Mat mask;
    cv::Size dilSize = cv::Size(3, 3);
  };
  std::vector<EraseJob> jobs;
  bool hasStrongTrigger = false;
  const int strikeK = std::max(45, w / 20);

  for (int domCh = 0; domCh < 3; ++domCh) {
    if (chCounts[domCh] < 40) continue;

    // Build only the active channel's saturated ink mask (0=Blue, 1=Green, 2=Red).
    cv::Mat chRaw = cv::Mat::zeros(h, w, CV_8U);
    for (int y = 0; y < h; ++y) {
      const uchar* bp = bgr.ptr<uchar>(y);
      uchar* cp = chRaw.ptr<uchar>(y);
      for (int x = 0; x < w; ++x) {
        const int b = bp[3 * x], g = bp[3 * x + 1], r = bp[3 * x + 2];
        const int mn = std::min({b, g, r});
        const int rDom = r - std::max(g, b);
        const int bDom = b - std::max(r, g);
        const int gDom = g - std::max(r, b);
        if (rDom >= 36 && mn <= 205 && rDom * 255 >= 48 * std::max(1, r)) {
          if (domCh == 2) cp[x] = 255;
        } else if (bDom >= 42 && mn <= 205 && bDom * 255 >= 55 * std::max(1, b)) {
          if (domCh == 0) cp[x] = 255;
        } else if (gDom >= 42 && mn <= 185 && gDom * 255 >= 55 * std::max(1, g)) {
          if (domCh == 1) cp[x] = 255;
        }
      }
    }

    // Exclude solid saturated banners/diagrams of this hue (without letting pastel
    // cell fills/highlighters hide saturated ink overlays of another hue).
    cv::Mat fillOpen, fillGuard;
    cv::morphologyEx(chRaw, fillOpen, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(11, 11)));
    cv::dilate(fillOpen, fillGuard, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));
    fillOpen.release();

    cv::Mat colStroke = std::move(chRaw);
    colStroke.setTo(0, fillGuard);
    fillGuard.release();
    if (cv::countNonZero(colStroke) < 40) continue;

    // Separate long horizontal colored strikethrough lines that cross vertical grid
    // rules before connected-component closing, so they do not glue legitimate colored
    // cell text (e.g. red numbers) to crossing annotations.
    cv::Mat colHLine;
    cv::morphologyEx(colStroke, colHLine, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(strikeK, 1)));
    cv::Mat colStrokeNoH = colStroke.clone();
    cv::Mat hlLabels, hlStats, hlCentroids;
    const int nHL =
        cv::connectedComponentsWithStats(colHLine, hlLabels, hlStats, hlCentroids, 8, CV_32S);
    cv::Mat strikeMask = cv::Mat::zeros(h, w, CV_8U);
    int strikePx = 0;
    for (int i = 1; i < nHL; ++i) {
      const int x = hlStats.at<int>(i, cv::CC_STAT_LEFT);
      const int y = hlStats.at<int>(i, cv::CC_STAT_TOP);
      const int bw = hlStats.at<int>(i, cv::CC_STAT_WIDTH);
      const int bh = hlStats.at<int>(i, cv::CC_STAT_HEIGHT);
      if (bw < strikeK) continue;
      const cv::Rect vBox(x, std::max(0, y - 2), bw,
                          std::min(h, y + bh + 2) - std::max(0, y - 2));
      if (cv::countNonZero(vlines(vBox)) == 0) continue;
      const cv::Rect box(x, y, bw, bh);
      const cv::Mat m = (hlLabels(box) == i);
      strikeMask(box).setTo(255, m);
      colStrokeNoH(box).setTo(0, m);
      strikePx += cv::countNonZero(m);
    }
    // A long colored horizontal run that crosses vertical rules may be a strikethrough,
    // but a table's own colored border does exactly the same. A real strike also runs
    // through dark text, so require that overlap before treating it as interference.
    const int strikeOverText =
        strikePx >= 60 ? cv::countNonZero(strikeMask & darkTextDil) : 0;
    if (strikePx >= 60 && strikeOverText >= 12 && strikeOverText * 20 >= strikePx) {
      hasStrongTrigger = true;
      cv::Rect sb = cv::boundingRect(strikeMask);
      const int pad = 12;
      const int rx0 = std::max(0, sb.x - pad);
      const int ry0 = std::max(0, sb.y - pad);
      const int rx1 = std::min(w, sb.x + sb.width + pad);
      const int ry1 = std::min(h, sb.y + sb.height + pad);
      const cv::Rect roi(rx0, ry0, rx1 - rx0, ry1 - ry0);
      jobs.push_back({domCh, roi, strikeMask(roi).clone(), cv::Size(3, 1)});
    }

    cv::Mat closed;
    cv::morphologyEx(colStrokeNoH, closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15)));
    cv::Mat labels, stats, centroids;
    const int nComp =
        cv::connectedComponentsWithStats(closed, labels, stats, centroids, 8, CV_32S);

    for (int i = 1; i < nComp; ++i) {
      const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
      const int y = stats.at<int>(i, cv::CC_STAT_TOP);
      const int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
      const int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
      const int area = stats.at<int>(i, cv::CC_STAT_AREA);
      if (area < 80) continue;

      const cv::Rect box(x, y, bw, bh);
      const cv::Mat subLbl = labels(box);
      const cv::Mat subCol = colStrokeNoH(box);
      const cv::Mat subDt = darkTextDil(box);
      const cv::Mat subH = hlines(box);
      const cv::Mat subV = vlines(box);

      int cpx = 0, overT = 0;
      std::vector<int> rowCounts((size_t)bh, 0);
      std::vector<int> colCounts((size_t)bw, 0);
      std::vector<uchar> hHas((size_t)bh, 0);
      std::vector<uchar> vHas((size_t)bw, 0);

      for (int ry = 0; ry < bh; ++ry) {
        const int* lp = subLbl.ptr<int>(ry);
        const uchar* cp = subCol.ptr<uchar>(ry);
        const uchar* dp = subDt.ptr<uchar>(ry);
        const uchar* hp = subH.ptr<uchar>(ry);
        const uchar* vp = subV.ptr<uchar>(ry);
        for (int rx = 0; rx < bw; ++rx) {
          if (hp[rx]) hHas[(size_t)ry] = 1;
          if (vp[rx]) vHas[(size_t)rx] = 1;
          if (lp[rx] == i && cp[rx]) {
            ++cpx;
            ++rowCounts[(size_t)ry];
            ++colCounts[(size_t)rx];
            if (dp[rx]) ++overT;
          }
        }
      }
      if (cpx < 40) continue;
      const double fill = (double)cpx / (double)std::max(1, bw * bh);
      if (fill > 0.58) continue;

      bool crossesH = false;
      for (int ry = 0; ry < bh && !crossesH; ++ry) {
        if (!hHas[(size_t)ry]) continue;
        int above = 0, below = 0;
        for (int k = std::max(0, ry - 8); k < std::max(0, ry - 1); ++k)
          above += rowCounts[(size_t)k];
        for (int k = std::min(bh, ry + 2); k < std::min(bh, ry + 9); ++k)
          below += rowCounts[(size_t)k];
        if (above >= 6 && below >= 6) crossesH = true;
      }
      bool crossesV = false;
      for (int rx = 0; rx < bw && !crossesV; ++rx) {
        if (!vHas[(size_t)rx]) continue;
        int left = 0, right = 0;
        for (int k = std::max(0, rx - 8); k < std::max(0, rx - 1); ++k)
          left += colCounts[(size_t)k];
        for (int k = std::min(bw, rx + 2); k < std::min(bw, rx + 9); ++k)
          right += colCounts[(size_t)k];
        if (left >= 6 && right >= 6) crossesV = true;
      }

      const double freeRatio = 1.0 - (double)overT / (double)cpx;
      const bool crosses = crossesH || crossesV;
      // ClearType subpixel fringes hug every dark glyph edge: after darkTextDil they
      // still overlap 25-50% of the component. Real ink overlays (stamps, ovals, strikes)
      // cross text or rules but only graze them, so require a high free-pixel ratio.
      if (freeRatio < 0.85) continue;
      // Only activate when colored ink actually covers dark text: an annotation drawn in
      // an empty cell (or outside the table) does not corrupt OCR, and erasing a clean
      // rectangle can even destabilise the structure model. Genuine stamps, ovals and
      // strikes that obscure characters overlap dark text well above this floor.
      if (crosses && overT >= 12 && cpx >= 60) {
        hasStrongTrigger = true;
      }
      if (crosses || overT >= 8) {
        const int pad = 12;
        const int rx0 = std::max(0, x - pad);
        const int ry0 = std::max(0, y - pad);
        const int rx1 = std::min(w, x + bw + pad);
        const int ry1 = std::min(h, y + bh + pad);
        const cv::Rect roi(rx0, ry0, rx1 - rx0, ry1 - ry0);
        cv::Mat cm = cv::Mat::zeros(roi.height, roi.width, CV_8U);
        const int ox = x - rx0;
        const int oy = y - ry0;
        for (int ry = 0; ry < bh; ++ry) {
          const int* lp = subLbl.ptr<int>(ry);
          const uchar* cp = subCol.ptr<uchar>(ry);
          uchar* mp = cm.ptr<uchar>(oy + ry) + ox;
          for (int rx = 0; rx < bw; ++rx) {
            if (lp[rx] == i && cp[rx]) mp[rx] = 255;
          }
        }
        jobs.push_back({domCh, roi, std::move(cm), cv::Size(3, 3)});
      }
    }
  }

  if (!hasStrongTrigger || jobs.empty()) return bgr;

  cv::Mat out = bgr.clone();
  for (const auto& job : jobs) {
    const cv::Rect& roi = job.roi;
    const int domCh = job.domCh;

    // Estimate the component's pure-ink dominant channel value (75th percentile over the
    // un-dilated colored stroke pixels) so colored ink over paper/pastel is cleanly
    // replaced by localBg, while ink overlapping black text recovers crisp neutral gray
    // directly from domCh rescaled to bgDom (without dark minOther contamination).
    std::vector<uchar> domSamples;
    domSamples.reserve(2048);
    for (int ry = 0; ry < roi.height; ++ry) {
      const uchar* mp = job.mask.ptr<uchar>(ry);
      const uchar* src = bgr.ptr<uchar>(roi.y + ry) + 3 * roi.x;
      for (int rx = 0; rx < roi.width; ++rx) {
        if (mp[rx]) domSamples.push_back(src[3 * rx + domCh]);
      }
    }
    if (domSamples.empty()) continue;
    const size_t i75 = (domSamples.size() * 75) / 100;
    std::nth_element(domSamples.begin(), domSamples.begin() + (std::ptrdiff_t)i75,
                     domSamples.end());
    const double inkDom = std::max(1.0, (double)domSamples[i75]);

    cv::Mat dilMask;
    cv::dilate(job.mask, dilMask, cv::getStructuringElement(cv::MORPH_ELLIPSE, job.dilSize));

    cv::Mat localBg;
    cv::dilate(bgr(roi), localBg, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(15, 15)));

    for (int ry = 0; ry < roi.height; ++ry) {
      const uchar* mp = dilMask.ptr<uchar>(ry);
      const uchar* src = bgr.ptr<uchar>(roi.y + ry) + 3 * roi.x;
      const uchar* bgp = localBg.ptr<uchar>(ry);
      uchar* dst = out.ptr<uchar>(roi.y + ry) + 3 * roi.x;
      for (int rx = 0; rx < roi.width; ++rx) {
        if (!mp[rx]) continue;
        const int b = src[3 * rx], g = src[3 * rx + 1], r = src[3 * rx + 2];
        const int chroma = std::max({b, g, r}) - std::min({b, g, r});
        if (chroma < 18) continue;
        const double domVal = (double)src[3 * rx + domCh];
        const double bgDom = (double)bgp[3 * rx + domCh];
        if (domVal >= inkDom - 26.0) {
          dst[3 * rx] = bgp[3 * rx];
          dst[3 * rx + 1] = bgp[3 * rx + 1];
          dst[3 * rx + 2] = bgp[3 * rx + 2];
        } else {
          const int lum = std::clamp((int)std::lround(domVal * (bgDom / inkDom)), 0, 255);
          dst[3 * rx] = (uchar)lum;
          dst[3 * rx + 1] = (uchar)lum;
          dst[3 * rx + 2] = (uchar)lum;
        }
      }
    }
  }

  if (info) info->redStampRemoved = true;
  return out;
}

}  // namespace preprocess_detail

// Automatically suppresses strong visual interference overlays (repeating diagonal
// translucent watermarks, colored stamps, ovals, strikethroughs, wavy lines, and
// grid-crossing colored annotations). Strictly gated so clean tables pass through
// byte-for-byte untouched.
inline cv::Mat suppressTableInterference(const cv::Mat& bgr, PreprocessInfo* info = nullptr,
                                         bool skipWatermark = false) {
  if (bgr.empty() || bgr.type() != CV_8UC3) return bgr;
  cv::Mat cur = bgr;
  if (!skipWatermark) cur = preprocess_detail::maybeRemoveDiagonalWatermark(cur, info);
  cur = preprocess_detail::maybeRemoveColoredOverlays(cur, info);
  return cur;
}

namespace preprocess_detail {

inline bool probeWideSolidMargins(const cv::Mat& gray) {
  const int h = gray.rows, w = gray.cols;
  if (h < 120 || w < 120) return false;

  std::vector<uchar> borderSamples;
  borderSamples.reserve((size_t)(w + h));
  const uchar* topRow = gray.ptr<uchar>(0);
  const uchar* botRow = gray.ptr<uchar>(h - 1);
  for (int x = 0; x < w; x += 2) {
    borderSamples.push_back(topRow[x]);
    borderSamples.push_back(botRow[x]);
  }
  for (int y = 0; y < h; y += 2) {
    borderSamples.push_back(gray.at<uchar>(y, 0));
    borderSamples.push_back(gray.at<uchar>(y, w - 1));
  }
  const int bg = medianByte(borderSamples);
  const int diffTol = 10;
  const int stepX = w > 1000 ? 2 : 1;
  const int stepY = h > 1000 ? 2 : 1;

  auto rowIsUniform = [&](int y) {
    const uchar* p = gray.ptr<uchar>(y);
    int nonBg = 0;
    const int sampledW = (w + stepX - 1) / stepX;
    const int maxAllow = std::max(2, sampledW / 200);
    for (int x = 0; x < w; x += stepX) {
      if (std::abs((int)p[x] - bg) > diffTol) {
        if (++nonBg > maxAllow) return false;
      }
    }
    return true;
  };
  auto colIsUniform = [&](int x, int y0, int y1) {
    int nonBg = 0;
    const int sampledH = (y1 - y0 + stepY - 1) / stepY;
    const int maxAllow = std::max(2, sampledH / 200);
    for (int y = y0; y < y1; y += stepY) {
      if (std::abs((int)gray.at<uchar>(y, x) - bg) > diffTol) {
        if (++nonBg > maxAllow) return false;
      }
    }
    return true;
  };

  int top = 0;
  while (top < h - 1 && rowIsUniform(top)) ++top;
  int bottom = h - 1;
  while (bottom > top && rowIsUniform(bottom)) --bottom;
  int left = 0;
  while (left < w - 1 && colIsUniform(left, top, bottom + 1)) ++left;
  int right = w - 1;
  while (right > left && colIsUniform(right, top, bottom + 1)) --right;

  const int pad = 12;
  const int x0 = std::max(0, left - pad);
  const int y0 = std::max(0, top - pad);
  const int x1 = std::min(w, right + 1 + pad);
  const int y1 = std::min(h, bottom + 1 + pad);
  const int newW = x1 - x0;
  const int newH = y1 - y0;
  if (newW < 64 || newH < 64) return false;

  const double savedW = 1.0 - (double)newW / (double)w;
  const double savedH = 1.0 - (double)newH / (double)h;
  return savedW >= 0.08 || savedH >= 0.08;
}

inline double probeSkewAngleDeg(const cv::Mat& gray) {
  const int h = gray.rows, w = gray.cols;
  if (h < 80 || w < 80) return 0.0;

  const int maxDim = std::max(h, w);
  const double scale = maxDim > 960 ? (960.0 / (double)maxDim) : 1.0;
  cv::Mat scaled;
  if (scale < 1.0)
    cv::resize(gray, scaled, cv::Size(std::max(1, (int)std::lround(w * scale)),
                                      std::max(1, (int)std::lround(h * scale))));
  else
    scaled = gray;

  cv::Mat edges;
  cv::Canny(scaled, edges, 50, 150, 3);
  const double minLineLen = std::max(40.0, (double)std::min(scaled.rows, scaled.cols) * 0.15);
  std::vector<cv::Vec4i> lines;
  cv::HoughLinesP(edges, lines, 1.0, CV_PI / 360.0, 50, minLineLen, 8.0);
  if (lines.size() < 4) return 0.0;

  struct AngleSample {
    double deg;
    double weight;
  };
  std::vector<AngleSample> samples;
  samples.reserve(lines.size());
  for (const auto& l : lines) {
    const double dx = (double)(l[2] - l[0]);
    const double dy = (double)(l[3] - l[1]);
    const double len = std::hypot(dx, dy);
    if (len < minLineLen) continue;
    double deg = std::atan2(dy, dx) * (180.0 / CV_PI);
    while (deg > 45.0) deg -= 90.0;
    while (deg < -45.0) deg += 90.0;
    if (std::fabs(deg) <= 15.0) samples.push_back({deg, len});
  }
  if (samples.size() < 4) return 0.0;

  std::sort(samples.begin(), samples.end(),
            [](const AngleSample& a, const AngleSample& b) { return a.deg < b.deg; });
  double totalW = 0.0;
  for (const auto& s : samples) totalW += s.weight;
  double acc = 0.0;
  double medDeg = 0.0;
  for (const auto& s : samples) {
    acc += s.weight;
    if (acc >= totalW * 0.5) {
      medDeg = s.deg;
      break;
    }
  }
  if (std::fabs(medDeg) < 0.6) return 0.0;

  double inlierW = 0.0;
  int inlierCount = 0;
  double sumDegW = 0.0;
  for (const auto& s : samples) {
    if (std::fabs(s.deg - medDeg) <= 1.0) {
      inlierW += s.weight;
      sumDegW += s.deg * s.weight;
      ++inlierCount;
    }
  }
  if (inlierCount < 4 || inlierW < totalW * 0.60) return 0.0;

  const double angleDeg = sumDegW / inlierW;
  if (std::fabs(angleDeg) < 0.6 || std::fabs(angleDeg) > 15.0) return 0.0;
  return angleDeg;
}

inline bool probeRedStampFast(const cv::Mat& bgr) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 80 || w < 80) return false;
  const double scale = std::min(1.0, 960.0 / (double)std::max(h, w));
  cv::Mat work;
  if (scale < 1.0) {
    cv::resize(bgr, work,
               cv::Size(std::max(1, (int)std::lround(w * scale)),
                        std::max(1, (int)std::lround(h * scale))),
               0, 0, cv::INTER_AREA);
  } else {
    work = bgr;
  }
  return editor_detail::detectAndCleanChromaStamps(work, /*probeOnly=*/true);
}

inline bool probeWatermarkFast(const cv::Mat& bgr, const cv::Mat& /*smallBgr*/, int bgLum) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 140 || w < 140) return false;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  if (!editor_detail::isDarkBackgroundTable(gray) && bgLum < 165) return false;

  cv::Mat probe = bgr;
  if (editor_detail::detectAndRemoveChromaticWatermark(probe, gray, /*probeOnly=*/true)) {
    return true;
  }
  const cv::Mat guard = editor_detail::buildTextAndGridGuard(bgr, gray);
  if (editor_detail::detectAndRemovePeriodicWatermark(probe, cv::Mat(), gray, cv::Mat(), guard,
                                                      /*probeOnly=*/true)) {
    return true;
  }
  return editor_detail::detectAndRemoveNonPeriodicWatermark(probe, gray, guard, cv::Mat(),
                                                            /*probeOnly=*/true);
}

inline bool probeColorTableFast(const cv::Mat& smallBgr) {
  const int h = smallBgr.rows, w = smallBgr.cols;
  if (h < 80 || w < 80) return false;

  cv::Mat colorMask = cv::Mat::zeros(h, w, CV_8U);
  int colorPx = 0;
  for (int y = 0; y < h; ++y) {
    const uchar* p = smallBgr.ptr<uchar>(y);
    uchar* dst = colorMask.ptr<uchar>(y);
    for (int x = 0; x < w; ++x) {
      const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
      const int mx = std::max({b, g, r});
      const int mn = std::min({b, g, r});
      const int chroma = mx - mn;
      const int lum = (r * 30 + g * 59 + b * 11) / 100;
      if (chroma >= 26 && lum >= 95 && lum <= 242) {
        dst[x] = 255;
        ++colorPx;
      }
    }
  }
  const double colorFrac = (double)colorPx / (double)(h * w);
  if (colorFrac >= 0.045) return true;
  if (colorPx < 80) return false;

  cv::Mat hline, vline;
  const int hk = std::max(18, w / 12);
  const int vk = std::max(18, h / 12);
  cv::morphologyEx(colorMask, hline, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hk, 1)));
  cv::morphologyEx(colorMask, vline, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vk)));
  return (cv::countNonZero(hline) + cv::countNonZero(vline)) >= std::max(120, (w + h) / 4);
}


// Strips a dark top browser/PDF-viewer window toolbar strip (e.g. 20..64 px dark bar
// above a bright document body) so layout & table detectors focus on the document itself.
inline int detectTopWindowChromeHeight(const cv::Mat& bgr) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 180 || w < 240) return 0;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  // Skip any uniform light outer padding above the window frame (up to 40 px).
  int yStart = 0;
  const int maxPad = std::min(40, h / 8);
  while (yStart < maxPad) {
    const uchar* rp = gray.ptr<uchar>(yStart);
    int darkPx = 0;
    for (int x = 0; x < w; x += 2) {
      if (rp[x] < 95) ++darkPx;
    }
    if (darkPx * 2 >= (w * 75) / 100) break;
    ++yStart;
  }
  if (yStart >= maxPad) return 0;

  // Measure contiguous dark toolbar band starting at yStart.
  const int maxBar = std::min(72, h / 5);
  int yEnd = yStart;
  while (yEnd < std::min(h, yStart + maxBar)) {
    const uchar* rp = gray.ptr<uchar>(yEnd);
    int darkPx = 0;
    for (int x = 0; x < w; x += 2) {
      if (rp[x] < 105) ++darkPx;
    }
    if (darkPx * 2 < (w * 68) / 100) break;
    ++yEnd;
  }
  const int barH = yEnd - yStart;
  if (barH < 18 || barH > maxBar) return 0;

  // Reject colored table header bars (navy/blue/teal/green/burgundy) and tables with
  // side margins: real browser/PDF window chrome is a full-bleed neutral dark gray bar.
  const int edgeW = std::clamp(w / 50, 4, 16);
  int leftDark = 0, rightDark = 0, edgeTot = 0;
  std::vector<int> chromas;
  chromas.reserve((size_t)(barH * (w / 4)));
  for (int y = yStart; y < yEnd; ++y) {
    const uchar* gp = gray.ptr<uchar>(y);
    const uchar* bp = bgr.ptr<uchar>(y);
    for (int x = 0; x < edgeW; ++x) {
      if (gp[x] < 105) ++leftDark;
      if (gp[w - 1 - x] < 105) ++rightDark;
      ++edgeTot;
    }
    for (int x = 0; x < w; x += 4) {
      if (gp[x] < 105) {
        const int b = bp[3 * x], g = bp[3 * x + 1], r = bp[3 * x + 2];
        chromas.push_back(std::max({b, g, r}) - std::min({b, g, r}));
      }
    }
  }
  if (edgeTot == 0 || leftDark * 100 < edgeTot * 85 || rightDark * 100 < edgeTot * 85) return 0;
  if (chromas.empty()) return 0;
  std::nth_element(chromas.begin(), chromas.begin() + (std::ptrdiff_t)(chromas.size() / 2),
                   chromas.end());
  if (chromas[chromas.size() / 2] > 25) return 0;

  // Reject dark wired-table header rows whose vertical grid lines continue directly
  // down into the table body below yEnd.
  const int vY0 = std::min(h - 1, yEnd + 2);
  const int vY1 = std::min(h, yEnd + 26);
  if (vY1 - vY0 >= 16) {
    const int vSpan = vY1 - vY0;
    int vBorders = 0;
    int lastVx = -100;
    for (int x = w / 20; x < (w * 19) / 20; ++x) {
      int hits = 0;
      for (int y = vY0; y < vY1; ++y) {
        if (gray.at<uchar>(y, x) < 165) ++hits;
      }
      if (hits * 4 >= vSpan * 3) {
        if (x - lastVx >= 30) ++vBorders;
        lastVx = x;
      }
    }
    if (vBorders >= 2) return 0;
  }

  // Confirm bright document body immediately below the toolbar.
  const int checkY0 = std::min(h - 1, yEnd + 4);
  const int checkY1 = std::min(h, yEnd + 44);
  if (checkY1 - checkY0 < 16) return 0;
  long long sumLum = 0;
  int cnt = 0;
  for (int y = checkY0; y < checkY1; y += 2) {
    const uchar* rp = gray.ptr<uchar>(y);
    for (int x = w / 10; x < (w * 9) / 10; x += 4) {
      sumLum += rp[x];
      ++cnt;
    }
  }
  if (cnt == 0 || (sumLum / cnt) < 185) return 0;
  return yEnd;
}

inline cv::Mat maybeStripWindowChrome(const cv::Mat& bgr, PreprocessInfo* info) {
  const int cutY = detectTopWindowChromeHeight(bgr);
  if (cutY <= 0 || bgr.rows - cutY < 100) return bgr;
  if (info) {
    info->windowChromeStripped = true;
    info->cropY += cutY;
  }
  return bgr(cv::Rect(0, cutY, bgr.cols, bgr.rows - cutY)).clone();
}

// Locates a closed, bordered table ROI inside a larger cluttered capture (e.g. light/dark
// browser windows, sidebars, chat UI, or page screenshots with surrounding prose).
// Strictly gated: requires >= 3 horizontal and >= 3 vertical grid rules forming a single
// closed outer border (>= 75% perimeter rule coverage) occupying 25%..86% of the image so
// full-bleed tables and multi-table pages are never clipped.
inline bool detectBorderedTableRoi(const cv::Mat& bgr, cv::Rect* outRoi) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 220 || w < 240) return false;

  const int maxDim = std::max(h, w);
  const double scale = maxDim > 800 ? (800.0 / (double)maxDim) : 1.0;
  cv::Mat scaled;
  if (scale < 1.0) {
    cv::resize(bgr, scaled,
               cv::Size(std::max(1, (int)std::lround(w * scale)),
                        std::max(1, (int)std::lround(h * scale))),
               0, 0, cv::INTER_AREA);
  } else {
    scaled = bgr;
  }
  const int sh = scaled.rows, sw = scaled.cols;
  cv::Mat gray, inv;
  cv::cvtColor(scaled, gray, cv::COLOR_BGR2GRAY);
  cv::adaptiveThreshold(gray, inv, 255, cv::ADAPTIVE_THRESH_MEAN_C,
                        cv::THRESH_BINARY_INV, 15, 8);

  const int hLen = std::max(28, sw / 6);
  const int vLen = std::max(28, sh / 6);
  cv::Mat hMask, vMask, gridMask;
  cv::morphologyEx(inv, hMask, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(hLen, 1)));
  cv::morphologyEx(inv, vMask, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, vLen)));
  cv::bitwise_or(hMask, vMask, gridMask);
  cv::dilate(gridMask, gridMask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));

  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(gridMask, labels, stats, centroids, 8, CV_32S);
  if (n <= 1) return false;

  const double imgArea = (double)sh * (double)sw;
  int bestIdx = -1;
  double bestArea = 0.0;
  int secondGridTables = 0;
  for (int i = 1; i < n; ++i) {
    const int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
    const int by = stats.at<int>(i, cv::CC_STAT_TOP);
    const int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
    const int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
    const double rectArea = (double)bw * (double)bh;
    if (rectArea < imgArea * 0.12) continue;
    // Count distinct horizontal & vertical rule bands inside this component.
    cv::Rect r(bx, by, bw, bh);
    int hBands = 0, vBands = 0;
    bool inBand = false;
    for (int y = by; y < by + bh; ++y) {
      const int nz = cv::countNonZero(hMask(cv::Rect(bx, y, bw, 1)));
      if (nz >= bw * 0.45) {
        if (!inBand) { ++hBands; inBand = true; }
      } else {
        inBand = false;
      }
    }
    inBand = false;
    for (int x = bx; x < bx + bw; ++x) {
      const int nz = cv::countNonZero(vMask(cv::Rect(x, by, 1, bh)));
      if (nz >= bh * 0.45) {
        if (!inBand) { ++vBands; inBand = true; }
      } else {
        inBand = false;
      }
    }
    if (hBands >= 3 && vBands >= 3) {
      if (rectArea > bestArea) {
        if (bestIdx >= 0) ++secondGridTables;
        bestArea = rectArea;
        bestIdx = i;
      } else {
        ++secondGridTables;
      }
    }
  }
  // Do not crop if multiple distinct bordered tables exist (multi-table page).
  if (bestIdx < 0 || secondGridTables > 0) return false;
  if (bestArea < imgArea * 0.25 || bestArea > imgArea * 0.86) return false;

  const int bx = stats.at<int>(bestIdx, cv::CC_STAT_LEFT);
  const int by = stats.at<int>(bestIdx, cv::CC_STAT_TOP);
  const int bw = stats.at<int>(bestIdx, cv::CC_STAT_WIDTH);
  const int bh = stats.at<int>(bestIdx, cv::CC_STAT_HEIGHT);

  // Verify closed outer border on all 4 sides (>= 75% rule coverage within a 3-px strip).
  auto stripCov = [&](const cv::Mat& m, int x0, int y0, int rw, int rh, bool horizontal) {
    const cv::Rect rc(std::clamp(x0, 0, sw - 1), std::clamp(y0, 0, sh - 1),
                      std::max(1, std::min(rw, sw - std::clamp(x0, 0, sw - 1))),
                      std::max(1, std::min(rh, sh - std::clamp(y0, 0, sh - 1))));
    cv::Mat sub = m(rc);
    int covered = 0;
    if (horizontal) {
      for (int x = 0; x < sub.cols; ++x) {
        for (int y = 0; y < sub.rows; ++y) {
          if (sub.at<uchar>(y, x)) { ++covered; break; }
        }
      }
      return sub.cols > 0 ? (double)covered / (double)sub.cols : 0.0;
    } else {
      for (int y = 0; y < sub.rows; ++y) {
        for (int x = 0; x < sub.cols; ++x) {
          if (sub.at<uchar>(y, x)) { ++covered; break; }
        }
      }
      return sub.rows > 0 ? (double)covered / (double)sub.rows : 0.0;
    }
  };
  if (stripCov(hMask, bx, by - 1, bw, 4, true) < 0.75 ||
      stripCov(hMask, bx, by + bh - 3, bw, 4, true) < 0.75 ||
      stripCov(vMask, bx - 1, by, 4, bh, false) < 0.75 ||
      stripCov(vMask, bx + bw - 3, by, 4, bh, false) < 0.75) {
    return false;
  }

  const int pad = 12;
  const int ox0 = std::max(0, (int)std::floor(bx / scale) - pad);
  const int oy0 = std::max(0, (int)std::floor(by / scale) - pad);
  const int ox1 = std::min(w, (int)std::ceil((bx + bw) / scale) + pad);
  const int oy1 = std::min(h, (int)std::ceil((by + bh) / scale) + pad);
  const double savedArea = 1.0 - (double)(ox1 - ox0) * (double)(oy1 - oy0) / ((double)w * (double)h);
  if (savedArea < 0.12 || ox1 - ox0 < 100 || oy1 - oy0 < 80) return false;

  if (outRoi) *outRoi = cv::Rect(ox0, oy0, ox1 - ox0, oy1 - oy0);
  return true;
}

inline cv::Mat maybeCropBorderedTableRoi(const cv::Mat& bgr, PreprocessInfo* info) {
  cv::Rect roi;
  if (!detectBorderedTableRoi(bgr, &roi)) return bgr;
  if (info) {
    info->tableRoiCropped = true;
    info->cropX += roi.x;
    info->cropY += roi.y;
  }
  return bgr(roi).clone();
}

// Measures isolated salt-and-pepper / photocopy impulse noise fraction.
// Clean digital screenshots yield ~0.0; noisy photocopies yield >= 0.0012.
inline double probeSpeckleNoiseRatio(const cv::Mat& gray) {
  const int h = gray.rows, w = gray.cols;
  if (h < 80 || w < 80) return 0.0;
  cv::Mat med;
  cv::medianBlur(gray, med, 3);
  int impulse = 0;
  int total = 0;
  for (int y = 1; y < h - 1; ++y) {
    const uchar* gPrev = gray.ptr<uchar>(y - 1);
    const uchar* gCur = gray.ptr<uchar>(y);
    const uchar* gNext = gray.ptr<uchar>(y + 1);
    const uchar* mCur = med.ptr<uchar>(y);
    for (int x = 1; x < w - 1; ++x) {
      ++total;
      const int mv = mCur[x];
      if (std::abs((int)gCur[x] - mv) < 52) continue;
      // Require all 8 neighbors to agree with local median so 1-px table rules (6 agreeing
      // neighbors) and thin glyph stroke endpoints (7 agreeing neighbors) are untouched.
      int agree = 0;
      if (std::abs((int)gPrev[x - 1] - mv) <= 22) ++agree;
      if (std::abs((int)gPrev[x] - mv) <= 22) ++agree;
      if (std::abs((int)gPrev[x + 1] - mv) <= 22) ++agree;
      if (std::abs((int)gCur[x - 1] - mv) <= 22) ++agree;
      if (std::abs((int)gCur[x + 1] - mv) <= 22) ++agree;
      if (std::abs((int)gNext[x - 1] - mv) <= 22) ++agree;
      if (std::abs((int)gNext[x] - mv) <= 22) ++agree;
      if (std::abs((int)gNext[x + 1] - mv) <= 22) ++agree;
      if (agree == 8) {
        // Skip 1-px pitch dotted table rules (e.g. Excel hairline dotted borders [0,255,0,255])
        // whose dots are 8-isolated yet repeat identically at +/-2 px along the rule axis.
        const bool hDotted =
            (x >= 2 && x + 2 < w &&
             std::abs((int)gCur[x - 2] - (int)gCur[x]) <= 28 &&
             std::abs((int)gCur[x + 2] - (int)gCur[x]) <= 28);
        const bool vDotted =
            (y >= 2 && y + 2 < h &&
             std::abs((int)gray.ptr<uchar>(y - 2)[x] - (int)gCur[x]) <= 28 &&
             std::abs((int)gray.ptr<uchar>(y + 2)[x] - (int)gCur[x]) <= 28);
        if (!hDotted && !vDotted) ++impulse;
      }
    }
  }
  return total > 0 ? (double)impulse / (double)total : 0.0;
}

// Selective impulse denoiser: replaces ONLY isolated salt-and-pepper pixels with their
// 3x3 median, leaving real character strokes and 1-px table rules untouched.
inline cv::Mat maybeDenoiseSpeckle(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 80 || w < 80) return bgr;
  cv::Mat gray, medG;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  cv::medianBlur(gray, medG, 3);

  cv::Mat mask = cv::Mat::zeros(h, w, CV_8U);
  int impulse = 0;
  for (int y = 1; y < h - 1; ++y) {
    const uchar* gPrev = gray.ptr<uchar>(y - 1);
    const uchar* gCur = gray.ptr<uchar>(y);
    const uchar* gNext = gray.ptr<uchar>(y + 1);
    const uchar* mCur = medG.ptr<uchar>(y);
    uchar* mp = mask.ptr<uchar>(y);
    for (int x = 1; x < w - 1; ++x) {
      const int mv = mCur[x];
      if (std::abs((int)gCur[x] - mv) < 52) continue;
      int agree = 0;
      if (std::abs((int)gPrev[x - 1] - mv) <= 22) ++agree;
      if (std::abs((int)gPrev[x] - mv) <= 22) ++agree;
      if (std::abs((int)gPrev[x + 1] - mv) <= 22) ++agree;
      if (std::abs((int)gCur[x - 1] - mv) <= 22) ++agree;
      if (std::abs((int)gCur[x + 1] - mv) <= 22) ++agree;
      if (std::abs((int)gNext[x - 1] - mv) <= 22) ++agree;
      if (std::abs((int)gNext[x] - mv) <= 22) ++agree;
      if (std::abs((int)gNext[x + 1] - mv) <= 22) ++agree;
      if (agree == 8) {
        const bool hDotted =
            (x >= 2 && x + 2 < w &&
             std::abs((int)gCur[x - 2] - (int)gCur[x]) <= 28 &&
             std::abs((int)gCur[x + 2] - (int)gCur[x]) <= 28);
        const bool vDotted =
            (y >= 2 && y + 2 < h &&
             std::abs((int)gray.ptr<uchar>(y - 2)[x] - (int)gCur[x]) <= 28 &&
             std::abs((int)gray.ptr<uchar>(y + 2)[x] - (int)gCur[x]) <= 28);
        if (!hDotted && !vDotted) {
          mp[x] = 255;
          ++impulse;
        }
      }
    }
  }
  const double ratio = (double)impulse / (double)std::max(1, (h - 2) * (w - 2));
  if (ratio < 0.0012 || ratio > 0.08) return bgr;

  cv::Mat medBgr;
  cv::medianBlur(bgr, medBgr, 3);
  cv::Mat out = bgr.clone();
  medBgr.copyTo(out, mask);
  if (info) info->speckleDenoised = true;
  return out;
}

// Detects faded thermal receipts / low-contrast dot-matrix prints where paper is bright
// (p90 >= 205) yet even the darkest 0.1% ink core stays washed-out gray (p001 >= 65).
// Using p001 instead of p02 avoids false triggers on sparse full-page scans (<2% ink coverage)
// whose strokes are dark (p001 <= 40) while p02 lands on bright anti-aliased fringe / paper.
inline bool probeFadedInkFast(const cv::Mat& gray, int* outP001 = nullptr, int* outP90 = nullptr) {
  const int h = gray.rows, w = gray.cols;
  if (h < 80 || w < 80) return false;
  const int stepY = std::max(1, h / 128);
  const int stepX = std::max(1, w / 128);
  std::vector<uchar> samples;
  samples.reserve(128 * 128);
  for (int y = 0; y < h; y += stepY) {
    const uchar* p = gray.ptr<uchar>(y);
    for (int x = 0; x < w; x += stepX) samples.push_back(p[x]);
  }
  if (samples.size() < 256) return false;
  const size_t i001 = std::max<size_t>(1, samples.size() / 1000);
  const size_t i005 = std::max<size_t>(i001, (samples.size() * 5) / 1000);
  const size_t i02 = std::max<size_t>(i005, (samples.size() * 2) / 100);
  const size_t i90 = (samples.size() * 90) / 100;
  std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)i90, samples.end());
  const int p90 = (int)samples[i90];
  std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)i02,
                   samples.begin() + (std::ptrdiff_t)i90);
  const int p02 = (int)samples[i02];
  std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)i005,
                   samples.begin() + (std::ptrdiff_t)i02);
  const int p005 = (int)samples[i005];
  std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)i001,
                   samples.begin() + (std::ptrdiff_t)i005);
  const int p001 = (int)samples[i001];
  if (outP001) *outP001 = p001;
  if (outP90) *outP90 = p90;
  return p90 >= 205 && p001 >= 65 && p005 >= 80 && p02 >= 88 &&
         (p90 - p001) >= 25 && (p90 - p001) <= 170;
}

inline cv::Mat maybeBoostFadedInk(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 80 || w < 80) return bgr;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  int p001 = 0, p90 = 255;
  if (!probeFadedInkFast(gray, &p001, &p90)) return bgr;

  // Anchor lower clip at darkest ink core (p001 - 14) instead of p02 so thin strokes never
  // crush to solid blobs, and cap gain to avoid amplifying subtle paper grain into DBNet noise.
  const double lo = (double)std::max(0, p001 - 14);
  const double hi = (double)std::min(255, p90 - 2);
  const double span = std::max(40.0, hi - lo);
  const double gain = std::min(2.2, 255.0 / span);

  cv::Mat out(h, w, CV_8UC3);
  for (int y = 0; y < h; ++y) {
    const uchar* src = bgr.ptr<uchar>(y);
    uchar* dst = out.ptr<uchar>(y);
    for (int x = 0; x < w * 3; ++x) {
      const int sv = (int)src[x];
      if (sv >= p90 - 4) {
        dst[x] = 255;
      } else {
        const int v = (int)std::lround(((double)sv - lo) * gain);
        dst[x] = (uchar)std::clamp(v, 0, 255);
      }
    }
  }
  if (info) info->fadedInkBoosted = true;
  return out;
}

// Scale- and density-invariant edge sharpness metric: ratio of mean |Laplacian| to mean
// |Sobel| across strong edge pixels. Crisp digital text scores ~1.25..2.0+; defocused,
// motion-blurred, or heavily downscaled/upscaled JPEG captures drop below ~0.78.
inline double probeEdgeSharpnessRatio(const cv::Mat& gray) {
  const int h = gray.rows, w = gray.cols;
  if (h < 80 || w < 80) return 1.5;
  cv::Mat gx, gy, lap;
  cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
  cv::Sobel(gray, gy, CV_32F, 0, 1, 3);
  cv::Laplacian(gray, lap, CV_32F, 3);

  double sumGrad = 0.0;
  double sumLap = 0.0;
  int edgeCount = 0;
  for (int y = 2; y < h - 2; y += 2) {
    const float* px = gx.ptr<float>(y);
    const float* py = gy.ptr<float>(y);
    const float* pl = lap.ptr<float>(y);
    for (int x = 2; x < w - 2; x += 2) {
      const float g = std::fabs(px[x]) + std::fabs(py[x]);
      if (g >= 60.0f) {
        sumGrad += (double)g;
        sumLap += (double)std::fabs(pl[x]);
        ++edgeCount;
      }
    }
  }
  if (edgeCount < 80) return 1.5;
  // Normalize Sobel (scale ~4x) vs Laplacian (scale ~4x) directly.
  return sumLap / std::max(1.0, sumGrad);
}

inline cv::Mat maybeSharpenBlurry(const cv::Mat& bgr, PreprocessInfo* info) {
  const int h = bgr.rows, w = bgr.cols;
  if (h < 80 || w < 80) return bgr;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  const double ratio = probeEdgeSharpnessRatio(gray);
  if (ratio >= 0.78) return bgr;

  // Deep-learning-first neural super-resolution & deblurring (RealESRGAN_x4v3): restores
  // crisp stroke edges on small/low-res blurry captures without unsharp-mask ringing halos.
  // High-res full pages (> ~600x600) skip full-page 4x tiling here and rely on selective
  // per-crop RealESRGAN refinement inside OcrPipeline instead.
  if (hasNeuralSuperResModel() && std::max(w, h) <= 800 &&
      static_cast<int64_t>(w) * static_cast<int64_t>(h) <= 360000) {
    const double targetScale = (std::max(w, h) < 500) ? 2.0 : 1.5;
    cv::Mat srOut;
    if (tryNeuralSuperRes(bgr, targetScale, srOut) && !srOut.empty()) {
      if (info) info->blurSharpened = true;
      return srOut;
    }
  }

  cv::Mat blur, out;
  cv::GaussianBlur(bgr, blur, cv::Size(0, 0), 1.15);
  cv::addWeighted(bgr, 1.45, blur, -0.45, 0.0, out);
  if (info) info->blurSharpened = true;
  return out;
}

inline std::string formatDeg1(double deg) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f", std::fabs(deg));
  return std::string(buf);
}

}  // namespace preprocess_detail

// Resolves an explicit preset mode into orthogonal image-quality options.
// Never forces GridSensitivity::High so CV gridlines cannot blindly override neural models.
inline PreprocessDetectionResult resolvePresetPreprocess(PreprocessMode mode,
                                                         bool isPdfPage = false) {
  PreprocessDetectionResult res;
  res.detectedMode = mode;
  res.modeKey = preprocessModeKey(mode);
  res.modeNameZh = preprocessModeNameZh(mode);
  res.gridSensitivity = GridSensitivity::Auto;
  switch (mode) {
    case PreprocessMode::RawModel:
      res.preprocessOpt = {false, false, false, false, false, false};
      res.enableRefineLowConf = true;
      res.enableColorRules = false;
      res.reasonZh = "跳过 OpenCV 像素改写与 CV 格线强接管，仅做低置信度 OCR 二次精识";
      break;
    case PreprocessMode::ScanPhoto:
      res.preprocessOpt = {!isPdfPage, false, !isPdfPage, false, false, !isPdfPage,
                           !isPdfPage, !isPdfPage, !isPdfPage, false, !isPdfPage, false};
      res.enableRefineLowConf = true;
      res.enableColorRules = false;
      res.reasonZh = "扫描/拍照增强：去留白 + 透视/倾斜校正 + 阴影匀光 + 低质去噪锐化 + 低置信度精识";
      break;
    case PreprocessMode::Interference:
      res.preprocessOpt = {!isPdfPage, false, false, true, true, false};
      res.preprocessOpt.userExplicitWatermark = true;
      res.enableRefineLowConf = true;
      res.enableColorRules = false;
      res.reasonZh = "干扰清理：去水印 + 去红章 + 低置信度精识";
      break;
    case PreprocessMode::DarkColor:
      res.preprocessOpt = {!isPdfPage, true, false, false, false, false};
      res.enableRefineLowConf = true;
      res.enableColorRules = true;
      res.reasonZh = "深色/彩底增强：深色反色 + 彩色格线感知 + 低置信度精识";
      break;
    case PreprocessMode::LowQuality:
      res.preprocessOpt = {!isPdfPage, false, !isPdfPage, false, false, !isPdfPage,
                           true, true, true, false};
      res.enableRefineLowConf = true;
      res.enableColorRules = false;
      res.reasonZh = "低质/模糊/褪色增强：去噪点 + 褪色提对比 + 模糊锐化 + 阴影匀光 + 低置信度精识";
      break;
    case PreprocessMode::Auto:
    case PreprocessMode::Manual:
    default:
      res.preprocessOpt = {false, false, false, false, false, false};
      break;
  }
  return res;
}

// Model-first, orthogonal image-quality gating for Auto mode.
// Replaces the brittle 16-class OpenCV topology classifier:
//   1. Never guesses table topology (diagonal/nested/dashed/merged/etc.) from a thumbnail.
//   2. Evaluates independent image-quality defects orthogonally (dark mode, wide margins,
//      strong skew, watermark, red stamp, neutral-paper illumination gradient) so multiple
//      real defects compose cleanly instead of masking each other in an if/else-if tree.
//   3. Excludes colored headers/zebra cells when measuring background unevenness so clean
//      digital screenshots never trigger destructive scan normalization.
//   4. Keeps GridSensitivity::Auto and relies on neural OCR confidence for low-conf refinement.
inline PreprocessDetectionResult detectPreprocessMode(const cv::Mat& bgr,
                                                      bool isPdfPage = false) {
  PreprocessDetectionResult res;
  res.detectedMode = PreprocessMode::Auto;
  res.modeKey = preprocessModeKey(PreprocessMode::Auto);
  res.modeNameZh = preprocessModeNameZh(PreprocessMode::Auto);
  res.gridSensitivity = GridSensitivity::Auto;
  res.enableRefineLowConf = true;

  if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.rows < 48 || bgr.cols < 48) {
    res.reasonZh = "原图直出（模型优先）";
    return res;
  }

  const int h = bgr.rows, w = bgr.cols;
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

  // 1. Strided global luminance & neutral-paper 4x4 background unevenness.
  // Colored cells (chroma >= 24) and dark ink (gv < 140) are excluded from cellSamples so
  // colored headers or zebra-striped digital tables are NOT misclassified as uneven scans.
  const int stepY = std::max(1, h / 128);
  const int stepX = std::max(1, w / 128);
  std::vector<uchar> samples;
  samples.reserve(128 * 128);
  std::vector<uchar> neutralCellSamples[16];
  int brightCount = 0;
  int totalCount = 0;
  for (int y = 0; y < h; y += stepY) {
    const uchar* gp = gray.ptr<uchar>(y);
    const uchar* bp = bgr.ptr<uchar>(y);
    const int cy = std::min(3, (y * 4) / h);
    for (int x = 0; x < w; x += stepX) {
      const uchar gv = gp[x];
      samples.push_back(gv);
      if (gv > 150) ++brightCount;
      ++totalCount;
      const int b = bp[3 * x], g = bp[3 * x + 1], r = bp[3 * x + 2];
      const int chroma = std::max({b, g, r}) - std::min({b, g, r});
      if (gv >= 140 && chroma < 24) {
        const int cx = std::min(3, (x * 4) / w);
        neutralCellSamples[cy * 4 + cx].push_back(gv);
      }
    }
  }

  const int med = preprocess_detail::medianByte(samples);
  const double brightRatio = totalCount > 0 ? (double)brightCount / (double)totalCount : 1.0;
  res.hasDarkBackground = (med < 105 && brightRatio < 0.35);

  std::vector<uchar> sortedLum = samples;
  const size_t i85 = (sortedLum.size() * 85) / 100;
  std::nth_element(sortedLum.begin(), sortedLum.begin() + (std::ptrdiff_t)i85, sortedLum.end());
  const int p85 = (int)sortedLum[i85];
  res.bgLuminanceP85 = p85;

  int minCellP85 = 255, maxCellP85 = 0, validCells = 0;
  for (int i = 0; i < 16; ++i) {
    auto& cs = neutralCellSamples[i];
    if (cs.size() < 24) continue;
    const size_t ci85 = (cs.size() * 85) / 100;
    std::nth_element(cs.begin(), cs.begin() + (std::ptrdiff_t)ci85, cs.end());
    const int cp85 = (int)cs[ci85];
    minCellP85 = std::min(minCellP85, cp85);
    maxCellP85 = std::max(maxCellP85, cp85);
    ++validCells;
  }
  const int bgRange = (validCells >= 8 && maxCellP85 >= minCellP85) ? (maxCellP85 - minCellP85) : 0;
  res.bgUnevenness = bgRange;

  // 2. Orthogonal geometry probes (margins & skew). Never early-return on dark mode so
  // padded or tilted dark-mode captures still get cropped/deskewed when genuinely needed.
  res.hasWideMargins = !isPdfPage && preprocess_detail::probeWideSolidMargins(gray);
  res.skewAngleDeg = isPdfPage ? 0.0 : preprocess_detail::probeSkewAngleDeg(gray);
  const double absSkew = std::fabs(res.skewAngleDeg);
  const bool needDeskew = !isPdfPage && absSkew >= 0.8;

  // 3. Orthogonal interference & color probes (supports both light-mode and dark-mode watermarks).
  if (!res.hasDarkBackground) {
    const double scale = std::min(1.0, 560.0 / (double)std::max(h, w));
    cv::Mat smallBgr;
    if (scale < 1.0) {
      cv::resize(bgr, smallBgr,
                 cv::Size(std::max(1, (int)std::lround(w * scale)),
                          std::max(1, (int)std::lround(h * scale))),
                 0, 0, cv::INTER_AREA);
    } else {
      smallBgr = bgr;
    }
    res.hasRedStamp = preprocess_detail::probeRedStampFast(bgr);
    res.hasWatermark = preprocess_detail::probeWatermarkFast(bgr, smallBgr, p85);
    res.hasColorRules = !res.hasRedStamp && preprocess_detail::probeColorTableFast(smallBgr);
  } else {
    res.hasWatermark = preprocess_detail::probeWatermarkFast(bgr, cv::Mat(), 255);
  }

  // 4. Conservative neutral-paper illumination normalization & low-quality imaging gates.
  const bool needNormalizeScan =
      !isPdfPage && !res.hasDarkBackground &&
      ((bgRange >= 34) || (bgRange >= 24 && p85 < 232));

  if (!isPdfPage && !res.hasDarkBackground) {
    res.hasWindowChrome = preprocess_detail::detectTopWindowChromeHeight(bgr) > 0;
    res.hasTableRoiClutter = preprocess_detail::detectBorderedTableRoi(bgr, nullptr);
    res.hasPerspectiveSkew = preprocess_detail::probePerspectiveQuad(bgr, nullptr);
    const double speckleRatio = preprocess_detail::probeSpeckleNoiseRatio(gray);
    res.hasSpeckleNoise = (speckleRatio >= 0.0012 && speckleRatio <= 0.08);
    int p02 = 0, p90 = 255;
    res.hasFadedInk = preprocess_detail::probeFadedInkFast(gray, &p02, &p90);
    res.inkFloorP02 = p02;
    res.sharpnessRatio = preprocess_detail::probeEdgeSharpnessRatio(gray);
    res.hasBlur = (res.sharpnessRatio < 0.78);
  }

  res.preprocessOpt.stripWindowChrome = res.hasWindowChrome;
  res.preprocessOpt.cropTableRoi = res.hasTableRoiClutter;
  res.preprocessOpt.cropMargins = res.hasWideMargins || res.hasWindowChrome;
  res.preprocessOpt.invertDarkMode = res.hasDarkBackground;
  res.preprocessOpt.dewarpPerspective = res.hasPerspectiveSkew;
  res.preprocessOpt.deskew = needDeskew;
  res.preprocessOpt.removeWatermark = res.hasWatermark;
  res.preprocessOpt.removeRedStamp = res.hasRedStamp;
  res.preprocessOpt.normalizeScan = needNormalizeScan;
  res.preprocessOpt.denoiseSpeckle = res.hasSpeckleNoise;
  res.preprocessOpt.boostFadedInk = res.hasFadedInk;
  res.preprocessOpt.sharpenBlurry = res.hasBlur;
  res.enableColorRules = res.hasColorRules || res.hasDarkBackground;
  res.enableRefineLowConf = true;
  res.gridSensitivity = GridSensitivity::Auto;

  auto appendReason = [&](const std::string& part) {
    if (part.empty()) return;
    if (!res.reasonZh.empty()) res.reasonZh += " + ";
    res.reasonZh += part;
  };
  if (res.hasWindowChrome) appendReason("去窗口工具栏");
  if (res.hasTableRoiClutter) appendReason("表格区域裁切");
  if (res.hasWideMargins) appendReason("裁剪宽留白");
  if (res.hasDarkBackground) appendReason("深色反色");
  if (res.hasPerspectiveSkew) appendReason("四点透视矫正");
  if (needDeskew) appendReason("倾斜校正(" + preprocess_detail::formatDeg1(absSkew) + "°)");
  if (res.hasWatermark) appendReason("去水印");
  if (res.hasRedStamp) appendReason("去红章");
  if (needNormalizeScan) appendReason("阴影匀光");
  if (res.hasSpeckleNoise) appendReason("去复印噪点");
  if (res.hasFadedInk) appendReason("褪色对比增强");
  if (res.hasBlur) appendReason("模糊锐化");

  if (!res.preprocessOpt.any()) {
    res.modeNameZh = "原图直出（模型优先）";
    res.reasonZh = res.enableColorRules
                       ? "图像清晰，不做像素改写，仅开启彩色格线感知与低置信度精识"
                       : "图像清晰，不做像素改写，直接由神经网络识别";
  } else {
    res.modeNameZh = "智能自适应";
  }
  return res;
}

inline cv::Mat preprocessTableImage(const cv::Mat& bgr, const PreprocessOptions& opt,
                                    PreprocessInfo* info = nullptr) {
  PreprocessInfo localInfo{};
  PreprocessInfo* eff = info ? info : &localInfo;
  *eff = PreprocessInfo{};
  if (bgr.empty() || bgr.type() != CV_8UC3 || !opt.any()) return bgr;
  cv::Mat cur = bgr;
  if (opt.stripWindowChrome) cur = preprocess_detail::maybeStripWindowChrome(cur, eff);
  if (opt.cropTableRoi) cur = preprocess_detail::maybeCropBorderedTableRoi(cur, eff);
  if (opt.cropMargins) cur = preprocess_detail::autoCropSolidMargins(cur, eff);
  if (opt.invertDarkMode) cur = preprocess_detail::maybeInvertDarkMode(cur, eff);
  if (opt.dewarpPerspective) cur = preprocess_detail::maybeDewarpPerspective(cur, eff);
  if (opt.deskew) cur = preprocess_detail::maybeDeskew(cur, eff);
  if (opt.removeWatermark) {
    cur = preprocess_detail::maybeRemoveDiagonalWatermark(cur, eff, opt.userExplicitWatermark);
    cur = preprocess_detail::maybeRemoveWatermark(cur, eff, opt.userExplicitWatermark);
    if (opt.userExplicitWatermark && !eff->watermarkRemoved && cur.rows < 3200 && cur.cols < 3200) {
      cv::Mat tmp = cur.clone();
      cv::Mat gray;
      cv::cvtColor(tmp, gray, cv::COLOR_BGR2GRAY);
      const cv::Mat guard = editor_detail::buildTextAndGridGuard(tmp, gray);
      if (editor_detail::removeDominantResidualWatermark(tmp, gray, guard)) {
        cur = tmp;
        eff->watermarkRemoved = true;
      }
    }
  }
  if (opt.removeRedStamp) cur = preprocess_detail::maybeRemoveRedStamp(cur, eff);
  if (opt.normalizeScan) cur = preprocess_detail::maybeNormalizeScannedPage(cur, eff);
  if (opt.denoiseSpeckle) cur = preprocess_detail::maybeDenoiseSpeckle(cur, eff);
  if (opt.boostFadedInk) cur = preprocess_detail::maybeBoostFadedInk(cur, eff);
  if (opt.sharpenBlurry) cur = preprocess_detail::maybeSharpenBlurry(cur, eff);
  return cur;
}

inline cv::Mat preprocessTableImage(const cv::Mat& bgr, PreprocessInfo* info = nullptr) {
  return preprocessTableImage(bgr, PreprocessOptions{}, info);
}

// Dedicated pure-CV preprocessing pipeline for rasterized PDF pages.
// Automatically crops wide page margins, straightens tilted scanned pages, removes
// translucent gray watermarks and red circular bank seals, and normalizes uneven
// scanned paper illumination (all no-op when not present on clean digital pages).
inline cv::Mat preprocessPdfPageImage(const cv::Mat& bgr, PreprocessInfo* info = nullptr) {
  PreprocessInfo localInfo{};
  PreprocessInfo* eff = info ? info : &localInfo;
  *eff = PreprocessInfo{};
  if (bgr.empty() || bgr.type() != CV_8UC3) return bgr;
  cv::Mat cur = bgr;
  cur = preprocess_detail::cropPdfMargins(cur, eff);
  cur = preprocess_detail::maybeDeskew(cur, eff);
  cur = preprocess_detail::maybeRemoveDiagonalWatermark(cur, eff);
  cur = preprocess_detail::maybeRemoveWatermark(cur, eff);
  cur = preprocess_detail::maybeRemoveRedStamp(cur, eff);
  cur = preprocess_detail::maybeNormalizeScannedPage(cur, eff);
  return cur;
}

}  // namespace tr
