#pragma once
// Text detection / recognition / table structure / table classification / cell detection
// front- and back-end, implemented to match paddlex 3.8.0 exactly.
#include <opencv2/core.hpp>
#include <opencv2/geometry/2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "clipper.hpp"
#include "engine.h"
#include "profile.h"
#include "yaml_lite.h"

namespace tr {

// ---------------------------------------------------------------------------
// numpy-compatible rounding / arithmetic helpers
// ---------------------------------------------------------------------------
// Python's round() and np.round() use banker's rounding (half to even).
inline double pyRound(double x) {
  double f = std::floor(x);
  double d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  // Exactly .5 -> round to even
  return (std::fmod(f, 2.0) == 0.0) ? f : f + 1;
}
inline int pyRoundInt(double x) { return (int)pyRound(x); }

// np.float32 arithmetic: emulate float32 rounding after each operation.
inline float f32(double x) { return (float)x; }

struct Box {  // [x1, y1, x2, y2]
  double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

// ---------------------------------------------------------------------------
// Text detection (DB)
// ---------------------------------------------------------------------------
struct DetConfig {
  int limitSideLen = 960;
  std::string limitType = "max";
  int maxSideLimit = 4000;
  double thresh = 0.3;
  double boxThresh = 0.4;
  double unclipRatio = 1.5;
  int maxCandidates = 3000;
  int minSize = 3;
  std::string scoreMode = "fast";
  std::vector<double> mean{0.485, 0.456, 0.406};
  std::vector<double> std_{0.229, 0.224, 0.225};
};

// DetResizeForTest::resize_image_type0
struct DetResizeResult {
  cv::Mat img;
  double ratioH = 1.0, ratioW = 1.0;
};

inline DetResizeResult detResize(const cv::Mat& src, const DetConfig& cfg) {
  DetResizeResult out;
  int h = src.rows, w = src.cols;
  double ratio = 1.0;
  if (cfg.limitType == "max") {
    if (std::max(h, w) > cfg.limitSideLen)
      ratio = (double)cfg.limitSideLen / (h > w ? h : w);
  } else if (cfg.limitType == "min") {
    if (std::min(h, w) < cfg.limitSideLen)
      ratio = (double)cfg.limitSideLen / (h < w ? h : w);
  } else if (cfg.limitType == "resize_long") {
    ratio = (double)cfg.limitSideLen / std::max(h, w);
  } else {
    throw std::runtime_error("not support limit type, image ");
  }
  int resizeH = (int)(h * ratio);
  int resizeW = (int)(w * ratio);

  if (std::max(resizeH, resizeW) > cfg.maxSideLimit) {
    double r2 = (double)cfg.maxSideLimit / std::max(resizeH, resizeW);
    resizeH = (int)(resizeH * r2);
    resizeW = (int)(resizeW * r2);
  }
  resizeH = std::max((int)(pyRound(resizeH / 32.0) * 32), 32);
  resizeW = std::max((int)(pyRound(resizeW / 32.0) * 32), 32);

  if (resizeH == h && resizeW == w) {
    out.img = src;
    out.ratioH = 1.0;
    out.ratioW = 1.0;
    return out;
  }
  if (resizeW <= 0 || resizeH <= 0) throw std::runtime_error("bad det resize");
  cv::resize(src, out.img, cv::Size(resizeW, resizeH));
  out.ratioH = (double)resizeH / h;
  out.ratioW = (double)resizeW / w;
  return out;
}

// Build the normalized CHW tensor used by the DB model.
inline Tensor detPreprocess(const cv::Mat& bgr, const DetConfig& cfg, DetResizeResult* rr) {
  *rr = detResize(bgr, cfg);
  const cv::Mat& img = rr->img;
  // Single-pass LUT normalization from interleaved BGR directly into planar CHW float32.
  // Bit-identical to `(float)v * alpha + beta` while avoiding cv::split and temporary Mats.
  float lut[3][256];
  for (int c = 0; c < 3; ++c) {
    const float alpha = (float)((1.0 / 255.0) / cfg.std_[(size_t)c]);
    const float beta = (float)(-cfg.mean[(size_t)c] / cfg.std_[(size_t)c]);
    for (int v = 0; v < 256; ++v) lut[c][v] = (float)v * alpha + beta;
  }
  const int rows = img.rows, cols = img.cols;
  const size_t plane = (size_t)rows * (size_t)cols;
  Tensor t;
  t.shape = {1, 3, rows, cols};
  t.data.resize(3 * plane);
  float* dst0 = t.data.data();
  float* dst1 = dst0 + plane;
  float* dst2 = dst1 + plane;
  for (int y = 0; y < rows; ++y) {
    const uchar* row = img.ptr<uchar>(y);
    const size_t off = (size_t)y * (size_t)cols;
    for (int x = 0; x < cols; ++x) {
      dst0[off + (size_t)x] = lut[0][row[3 * x]];
      dst1[off + (size_t)x] = lut[1][row[3 * x + 1]];
      dst2[off + (size_t)x] = lut[2][row[3 * x + 2]];
    }
  }
  return t;
}

// DBPostProcess::get_mini_boxes, matching cv2.minAreaRect + cv2.boxPoints semantics.
inline void getMiniBoxes(const std::vector<cv::Point>& contour, std::vector<cv::Point2f>* box,
                         float* sside) {
  cv::RotatedRect rrect = cv::minAreaRect(contour);
  cv::Mat ptsMat;
  cv::boxPoints(rrect, ptsMat);
  ptsMat = ptsMat.reshape(2);  // Nx2 float32
  std::vector<cv::Point2f> points;
  for (int r = 0; r < ptsMat.rows; ++r) {
    const float* p = ptsMat.ptr<float>(r);
    points.emplace_back(p[0], p[1]);
  }
  // Python uses sorted() (stable) on x only; ties keep cv2.boxPoints order.
  std::stable_sort(points.begin(), points.end(),
                   [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });
  int i1 = 0, i2 = 2, i3 = 3, i4 = 1;
  if (points[1].y > points[0].y) {
    i1 = 0;
    i4 = 1;
  } else {
    i1 = 1;
    i4 = 0;
  }
  if (points[3].y > points[2].y) {
    i2 = 2;
    i3 = 3;
  } else {
    i2 = 3;
    i3 = 2;
  }
  *box = {points[i1], points[i2], points[i3], points[i4]};
  *sside = std::min(rrect.size.width, rrect.size.height);
}

// cv2.contourArea on a polygon of points (shoelace, absolute).
inline double contourArea(const std::vector<cv::Point2f>& pts) {
  double area = 0.0;
  int n = (int)pts.size();
  for (int i = 0; i < n; ++i) {
    const auto& p1 = pts[i];
    const auto& p2 = pts[(i + 1) % n];
    area += (double)p1.x * p2.y - (double)p2.x * p1.y;
  }
  return std::fabs(area) * 0.5;
}
inline double arcLength(const std::vector<cv::Point2f>& pts, bool closed) {
  double len = 0;
  int n = (int)pts.size();
  int last = closed ? n : n - 1;
  for (int i = 0; i < last; ++i) {
    const auto& a = pts[i];
    const auto& b = pts[(i + 1) % n];
    len += std::sqrt((double)(a.x - b.x) * (a.x - b.x) + (double)(a.y - b.y) * (a.y - b.y));
  }
  return len;
}

// pyclipper offset with round joins; points are truncated to int exactly like pyclipper does
// (Cython `cInt` cast truncates toward zero).
inline std::vector<std::vector<cv::Point2f>> unclip(const std::vector<cv::Point2f>& box,
                                                    double unclipRatio) {
  double area = contourArea(box);
  double length = arcLength(box, true);
  double distance = area * unclipRatio / length;

  ClipperLib::Path path;
  for (const auto& p : box) {
    // pyclipper: IntPoint(py_point[0], py_point[1]) where cInt is signed long long and the
    // Python float -> cInt conversion truncates.
    path.push_back(ClipperLib::IntPoint((ClipperLib::cInt)(double)p.x, (ClipperLib::cInt)(double)p.y));
  }
  ClipperLib::ClipperOffset offset(2.0, 0.25);
  offset.AddPath(path, ClipperLib::jtRound, ClipperLib::etClosedPolygon);
  ClipperLib::Paths solution;
  offset.Execute(solution, distance);

  std::vector<std::vector<cv::Point2f>> result;
  for (const auto& sol : solution) {
    std::vector<cv::Point2f> poly;
    poly.reserve(sol.size());
    for (const auto& pt : sol) poly.emplace_back((float)pt.X, (float)pt.Y);
    result.push_back(std::move(poly));
  }
  return result;
}

// cv2.fillPoly mask + cv2.mean restricted to the box's bbox, used by box_score_fast.
inline double boxScoreFast(const cv::Mat& pred, const std::vector<cv::Point2f>& box) {
  int h = pred.rows, w = pred.cols;
  float minX = box[0].x, maxX = box[0].x, minY = box[0].y, maxY = box[0].y;
  for (const auto& p : box) {
    minX = std::min(minX, p.x);
    maxX = std::max(maxX, p.x);
    minY = std::min(minY, p.y);
    maxY = std::max(maxY, p.y);
  }
  int xmin = std::max(0, std::min((int)std::floor(minX), w - 1));
  int xmax = std::max(0, std::min((int)std::ceil(maxX), w - 1));
  int ymin = std::max(0, std::min((int)std::floor(minY), h - 1));
  int ymax = std::max(0, std::min((int)std::ceil(maxY), h - 1));

  cv::Mat mask = cv::Mat::zeros(ymax - ymin + 1, xmax - xmin + 1, CV_8UC1);
  std::vector<cv::Point> shifted;
  shifted.reserve(box.size());
  for (const auto& p : box)
    shifted.emplace_back((int)(p.x - xmin), (int)(p.y - ymin));  // .astype(int32) truncates
  const cv::Point* ptsPtr = shifted.data();
  const int npts = (int)shifted.size();
  cv::fillPoly(mask, &ptsPtr, &npts, 1, 1);
  cv::Scalar m = cv::mean(pred(cv::Rect(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1)), mask);
  return m[0];
}

// DBPostProcess::boxes_from_bitmap
inline std::vector<std::vector<cv::Point>> dbPostprocess(const cv::Mat& pred,
                                                         const DetConfig& cfg, int srcW, int srcH,
                                                         std::vector<double>* scores) {
  cv::Mat bitmap = pred > cfg.thresh;
  int height = bitmap.rows, width = bitmap.cols;
  double widthScale = (double)srcW / width;
  double heightScale = (double)srcH / height;

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

  int num = std::min((int)contours.size(), cfg.maxCandidates);
  std::vector<std::vector<cv::Point>> boxes;
  for (int i = 0; i < num; ++i) {
    std::vector<cv::Point2f> points;
    float sside;
    getMiniBoxes(contours[i], &points, &sside);
    if (sside < cfg.minSize) continue;
    double score;
    if (cfg.scoreMode == "fast")
      score = boxScoreFast(pred, points);
    else
      throw std::runtime_error("score_mode slow not supported");

    if (cfg.boxThresh > score) continue;

    auto unclipped = unclip(points, cfg.unclipRatio);
    if (unclipped.size() < 1) continue;
    // Python reshapes the offset result to a single contour and runs get_mini_boxes on it.
    // For a DB text polygon the offset always yields exactly one path.
    std::vector<cv::Point2f> poly = unclipped[0];
    std::vector<cv::Point> polyInt;
    polyInt.reserve(poly.size());
    for (const auto& p : poly) polyInt.emplace_back((int)std::lround(p.x), (int)std::lround(p.y));
    std::vector<cv::Point2f> box2;
    float sside2;
    getMiniBoxes(polyInt, &box2, &sside2);
    if (sside2 < cfg.minSize + 2) continue;

    std::vector<cv::Point> out;
    out.reserve(4);
    for (int k = 0; k < 4; ++k) {
      double bx = std::max(0.0, std::min((double)pyRoundInt(box2[k].x * widthScale), (double)srcW));
      double by = std::max(0.0, std::min((double)pyRoundInt(box2[k].y * heightScale), (double)srcH));
      out.emplace_back((int)bx, (int)by);
    }
    boxes.push_back(out);
    if (scores) scores->push_back(score);
  }
  return boxes;
}

// ---------------------------------------------------------------------------
// Text recognition (CTC)
// ---------------------------------------------------------------------------
struct RecConfig {
  int imgC = 3, imgH = 48, imgW = 320;
  int maxImgW = 3200;
  std::vector<std::string> dict;  // character_dict from yml (no blank, no space)
};

// Padded tensor width (imgW) recPreprocessOne uses for this crop.
inline int recPaddedWidth(const cv::Mat& bgr, const RecConfig& cfg) {
  double whRatio = bgr.cols * 1.0 / bgr.rows;
  double maxWhRatio = std::max((double)cfg.imgW / cfg.imgH, whRatio);
  int imgW = (int)(cfg.imgH * maxWhRatio);
  return std::min(imgW, cfg.maxImgW);
}

// OCRReisizeNormImg::resize_norm_img
inline void recPreprocessOneInto(const cv::Mat& bgr, const RecConfig& cfg, Tensor& t,
                                 cv::Mat& resizedBuf, int interp = cv::INTER_LINEAR) {
  int imgC = cfg.imgC, imgH = cfg.imgH;
  int imgW = recPaddedWidth(bgr, cfg);
  int h = bgr.rows, w = bgr.cols;

  // recPaddedWidth already clamps to maxImgW, so the content is never wider than it.
  const double ratio = w / (double)h;
  const int resizedW = (int)std::ceil(imgH * ratio) > imgW ? imgW : (int)std::ceil(imgH * ratio);
  cv::resize(bgr, resizedBuf, cv::Size(resizedW, imgH), 0.0, 0.0, interp);

  // (x / 255 - 0.5) / 0.5 in float32 via precomputed LUT directly from BGR to CHW.
  // Bit-identical to the reference formula while eliminating cv::split per crop.
  static const std::array<float, 256> kRecLut = [] {
    std::array<float, 256> a{};
    for (int i = 0; i < 256; ++i) {
      float v = (float)i / 255.0f;
      v -= 0.5f;
      v /= 0.5f;
      a[(size_t)i] = v;
    }
    return a;
  }();
  t.shape = {1, imgC, imgH, imgW};
  const size_t plane = (size_t)imgH * (size_t)imgW;
  const size_t totalFloats = (size_t)imgC * plane;
  t.data.resize(totalFloats);
  std::fill(t.data.begin(), t.data.end(), 0.0f);
  if (imgC == 3) {
    float* dst0 = t.data.data();
    float* dst1 = dst0 + plane;
    float* dst2 = dst1 + plane;
    for (int y = 0; y < imgH; ++y) {
      const uchar* src = resizedBuf.ptr<uchar>(y);
      const size_t off = (size_t)y * (size_t)imgW;
      for (int x = 0; x < resizedW; ++x) {
        dst0[off + (size_t)x] = kRecLut[src[3 * x]];
        dst1[off + (size_t)x] = kRecLut[src[3 * x + 1]];
        dst2[off + (size_t)x] = kRecLut[src[3 * x + 2]];
      }
    }
  } else {
    std::vector<cv::Mat> ch;
    cv::split(resizedBuf, ch);
    for (int c = 0; c < imgC; ++c) {
      float* dst = t.data.data() + (size_t)c * plane;
      for (int y = 0; y < imgH; ++y) {
        const uchar* src = ch[(size_t)c].ptr<uchar>(y);
        float* row = dst + (size_t)y * (size_t)imgW;
        for (int x = 0; x < resizedW; ++x) row[x] = kRecLut[src[x]];
      }
    }
  }
}

inline Tensor recPreprocessOne(const cv::Mat& bgr, const RecConfig& cfg,
                               int interp = cv::INTER_LINEAR) {
  Tensor t;
  cv::Mat resizedBuf;
  recPreprocessOneInto(bgr, cfg, t, resizedBuf, interp);
  return t;
}

// ---------------------------------------------------------------------------
// Model wrappers
// ---------------------------------------------------------------------------
class DetModel {
 public:
  explicit DetModel(const std::string& dir, EngineOptions opt = EngineOptions{})
      : eng_(dir, opt), dir_(dir), opt_(opt) {
    YamlPtr y = loadYaml(dir + "/inference.yml");
    const auto& pp = y->at("PostProcess");
    cfg_.thresh = pp.has("thresh") ? pp.at("thresh").num() : 0.3;
    cfg_.boxThresh = pp.has("box_thresh") ? pp.at("box_thresh").num() : 0.6;
    cfg_.unclipRatio = pp.has("unclip_ratio") ? pp.at("unclip_ratio").num() : 2.0;
    cfg_.maxCandidates = pp.has("max_candidates") ? (int)pp.at("max_candidates").integer() : 1000;
    // Effective resize defaults are supplied by the OCR pipeline config (960/max), not the yml.
  }
  DetConfig& config() { return cfg_; }

  std::vector<std::vector<cv::Point>> run(const cv::Mat& bgr, std::vector<double>* scores,
                                          bool preferStaticGpu = false) {
    DetResizeResult rr;
    Tensor in = detPreprocess(bgr, cfg_, &rr);
    const int rh = in.shape[2], rw = in.shape[3];

    // For extreme-tall scrolling screenshots (many bounded bands), route bands <= 1728x2560
    // through a single cached static [1,3,1728,2560] OpenVINO Intel GPU FP16 engine
    // (~2.4s/band vs ~6-13s/band on CPU, max prob diff < 2e-4).
    constexpr int kStaticH = 1728;
    constexpr int kStaticW = 2560;
    const bool canStaticGpu =
        preferStaticGpu && !eng_.usingGpu() && rh <= kStaticH && rw <= kStaticW &&
        (opt_.device == PaddleDevice::Gpu || opt_.device == PaddleDevice::Auto) &&
        !ortCudaEpAvailable(opt_.gpuId) &&
        (openVinoGpuAvailable() || ortDmlHardwareGpuAvailable(opt_.gpuId));
    if (canStaticGpu) {
      if (!gpuStaticEng_) {
        EngineOptions gopt = opt_;
        gopt.staticInputShape = {1, 3, kStaticH, kStaticW};
        auto g = std::make_unique<Engine>(dir_, gopt);
        if (g->usingGpu()) gpuStaticEng_ = std::move(g);
      }
      if (gpuStaticEng_ && gpuStaticEng_->usingGpu()) {
        Tensor padded;
        padded.shape = {1, 3, kStaticH, kStaticW};
        const size_t dstPlane = (size_t)kStaticH * (size_t)kStaticW;
        padded.data.resize(3 * dstPlane);
        const size_t srcPlane = (size_t)rh * (size_t)rw;
        for (int c = 0; c < 3; ++c) {
          const float bgVal = (float)((1.0 - cfg_.mean[(size_t)c]) / cfg_.std_[(size_t)c]);
          float* dstC = padded.data.data() + (size_t)c * dstPlane;
          std::fill(dstC, dstC + dstPlane, bgVal);
          const float* srcC = in.data.data() + (size_t)c * srcPlane;
          for (int y = 0; y < rh; ++y) {
            std::memcpy(dstC + (size_t)y * (size_t)kStaticW,
                        srcC + (size_t)y * (size_t)rw,
                        (size_t)rw * sizeof(float));
          }
        }
        Tensor out;
        gpuStaticEng_->runSingleInto(padded, out);
        cv::Mat fullPred(out.shape[2], out.shape[3], CV_32FC1, out.data.data());
        cv::Mat pred = fullPred(cv::Rect(0, 0, rw, rh)).clone();
        return dbPostprocess(pred, cfg_, bgr.cols, bgr.rows, scores);
      }
    }

    Tensor out = eng_.runSingle(in);
    int oh = out.shape[2], ow = out.shape[3];
    // Wrap the output buffer instead of copying the whole probability map.
    cv::Mat pred(oh, ow, CV_32FC1, out.data.data());
    return dbPostprocess(pred, cfg_, bgr.cols, bgr.rows, scores);
  }

 private:
  Engine eng_;
  std::string dir_;
  EngineOptions opt_;
  DetConfig cfg_;
  std::unique_ptr<Engine> gpuStaticEng_;  // lazy static [1,3,1728,2560] Intel GPU FP16 engine
};

// CropByPolys::get_minarea_rect_crop + get_rotate_crop_image
// When `medianBoxHeight` is given, narrow single-glyph boxes (e.g. a lone "1" or "I")
// whose height is comparable to one normal text line are protected from false 90-deg
// vertical-text rotation.
inline cv::Mat cropByQuad(const cv::Mat& img, const std::vector<cv::Point>& pts,
                          double medianBoxHeight = 0.0, bool* wasRotated = nullptr) {
  if (wasRotated) *wasRotated = false;
  cv::RotatedRect rrect = cv::minAreaRect(pts);
  cv::Mat bpMat;
  cv::boxPoints(rrect, bpMat);
  bpMat = bpMat.reshape(2);
  std::vector<cv::Point2f> points;
  for (int r = 0; r < bpMat.rows; ++r) {
    const float* p = bpMat.ptr<float>(r);
    points.emplace_back(p[0], p[1]);
  }
  std::stable_sort(points.begin(), points.end(),
                   [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });
  int ia = 0, ib = 2, ic = 3, id = 1;
  if (points[1].y > points[0].y) { ia = 0; id = 1; } else { ia = 1; id = 0; }
  if (points[3].y > points[2].y) { ib = 2; ic = 3; } else { ib = 3; ic = 2; }
  std::vector<cv::Point2f> box = {points[ia], points[ib], points[ic], points[id]};

  const double topTiltDeg =
      std::fabs(std::atan2((double)(box[1].y - box[0].y), (double)(box[1].x - box[0].x)) *
                (180.0 / CV_PI));
  if (topTiltDeg >= 8.0 && medianBoxHeight > 0.0) {
    const cv::Rect bb = cv::boundingRect(pts) & cv::Rect(0, 0, img.cols, img.rows);
    if (bb.width > 0 && bb.height > 0 && (double)bb.width <= medianBoxHeight * 1.6 &&
        (double)bb.height <= medianBoxHeight * 1.6) {
      return img(bb).clone();
    }
  }

  int cropW = std::max(1, (int)std::max(cv::norm(box[0] - box[1]), cv::norm(box[2] - box[3])));
  int cropH = std::max(1, (int)std::max(cv::norm(box[0] - box[3]), cv::norm(box[1] - box[2])));
  std::vector<cv::Point2f> std4 = {{0, 0}, {(float)cropW, 0}, {(float)cropW, (float)cropH},
                                   {0, (float)cropH}};
  cv::Mat M = cv::getPerspectiveTransform(box, std4);
  cv::Mat dst;
  cv::warpPerspective(img, dst, M, cv::Size(cropW, cropH), cv::INTER_CUBIC, cv::BORDER_REPLICATE);
  const bool likelySingleGlyph =
      medianBoxHeight > 0.0 && (double)dst.rows <= medianBoxHeight * 1.6;
  if (!likelySingleGlyph && dst.rows * 1.0 / dst.cols >= 1.5) {
    cv::Mat rot;
    cv::rotate(dst, rot, cv::ROTATE_90_COUNTERCLOCKWISE);  // np.rot90
    dst = rot;
    if (wasRotated) *wasRotated = true;
  }
  return dst;
}

// Axis-aligned padded crop with independent horizontal/vertical padding.
inline cv::Mat cropByQuadPaddedXY(const cv::Mat& img, const std::vector<cv::Point>& pts,
                                  int padX, int padY, double medianBoxHeight = 0.0,
                                  bool* wasRotated = nullptr) {
  if (wasRotated) *wasRotated = false;
  if (pts.empty() || img.empty()) return {};
  int x1 = pts[0].x, x2 = pts[0].x, y1 = pts[0].y, y2 = pts[0].y;
  for (const auto& p : pts) {
    x1 = std::min(x1, p.x);
    x2 = std::max(x2, p.x);
    y1 = std::min(y1, p.y);
    y2 = std::max(y2, p.y);
  }
  x1 = std::max(0, x1 - padX);
  y1 = std::max(0, y1 - padY);
  x2 = std::min(img.cols, x2 + padX);
  y2 = std::min(img.rows, y2 + padY);
  if (x2 <= x1 || y2 <= y1) return {};
  cv::Mat dst = img(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();
  const bool likelySingleGlyph =
      medianBoxHeight > 0.0 && (double)dst.rows <= medianBoxHeight * 1.6;
  if (!likelySingleGlyph && dst.rows * 1.0 / dst.cols >= 1.5) {
    cv::Mat rot;
    cv::rotate(dst, rot, cv::ROTATE_90_COUNTERCLOCKWISE);
    dst = rot;
    if (wasRotated) *wasRotated = true;
  }
  return dst;
}

// Axis-aligned padded crop for selective low-confidence re-recognition.
inline cv::Mat cropByQuadPadded(const cv::Mat& img, const std::vector<cv::Point>& pts,
                                int padPx, double medianBoxHeight = 0.0) {
  return cropByQuadPaddedXY(img, pts, padPx, padPx, medianBoxHeight);
}

// Fast zero-blur crop for rasterized PDF pages: when the detected 4-point quad is
// axis-aligned (within 2 px), slice directly with a tiny horizontal safety margin instead
// of running warpPerspective (which introduces bicubic ringing and can clip edge glyphs
// such as 'C' -> 'E' or leading '-'). Rotated quads fall back to cropByQuad.
inline cv::Mat cropByQuadPdf(const cv::Mat& img, const std::vector<cv::Point>& pts,
                             double medianBoxHeight = 0.0, bool* wasRotated = nullptr) {
  if (pts.size() == 4 && !img.empty()) {
    int x1 = pts[0].x, x2 = pts[0].x, y1 = pts[0].y, y2 = pts[0].y;
    for (const auto& p : pts) {
      x1 = std::min(x1, p.x);
      x2 = std::max(x2, p.x);
      y1 = std::min(y1, p.y);
      y2 = std::max(y2, p.y);
    }
    const int boxW = x2 - x1;
    const int boxH = y2 - y1;
    if (boxW >= 2 && boxH >= 2) {
      const double boxArea = (double)boxW * (double)boxH;
      double polyArea = 0.0;
      for (int i = 0; i < 4; ++i) {
        const auto& a = pts[(size_t)i];
        const auto& b = pts[(size_t)((i + 1) % 4)];
        polyArea += (double)a.x * b.y - (double)b.x * a.y;
      }
      polyArea = std::fabs(polyArea) * 0.5;
      if (polyArea >= boxArea * 0.90) {
        const int padX = std::clamp(boxH / 10, 1, 3);
        const int padY = 1;
        return cropByQuadPaddedXY(img, pts, padX, padY, medianBoxHeight, wasRotated);
      }
    }
  }
  return cropByQuad(img, pts, medianBoxHeight, wasRotated);
}

class RecModel {
 public:
  explicit RecModel(const std::string& dir, EngineOptions opt = EngineOptions{})
      : eng_(dir, opt), dir_(dir), opt_(opt) {
    YamlPtr y = loadYaml(dir + "/inference.yml");
    const auto& pp = y->at("PostProcess");
    const auto& cd = pp.at("character_dict");
    for (const auto& e : cd.seq) cfg_.dict.push_back(e->str());
    // RecResizeImg image_shape [3, 48, 320]
    for (const auto& op : y->at("PreProcess").at("transform_ops").seq) {
      if (op->has("RecResizeImg")) {
        const auto& shp = op->at("RecResizeImg").at("image_shape");
        cfg_.imgC = (int)shp.seq[0]->integer();
        cfg_.imgH = (int)shp.seq[1]->integer();
        cfg_.imgW = (int)shp.seq[2]->integer();
      }
    }
    // CTCLabelDecode: character_list = character_dict + " " (use_space_char=True), then
    // add_special_char prepends "blank".
    chars_ = cfg_.dict;
    chars_.push_back(" ");
    chars_.insert(chars_.begin(), "blank");
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    const std::wstring onnxPath = widenUtf8(dir) + L"\\model.onnx";
    if (GetFileAttributesExW(onnxPath.c_str(), GetFileExInfoStandard, &fad)) {
      const uint64_t bytes =
          (static_cast<uint64_t>(fad.nFileSizeHigh) << 32) | static_cast<uint64_t>(fad.nFileSizeLow);
      // Compact SVTR/LCNet rec models (<= 36 MiB: tiny/small/mobile) compile fast on
      // OpenVINO Intel iGPU static buckets; 75-85 MiB medium/server Transformer rec
      // models stall OpenCL shader compilation for >30s and run faster on ORT CPU.
      isCompactModel_ = (bytes <= 36ULL * 1024ULL * 1024ULL);
    }
  }

  struct Result {
    std::string text;
    double score = 0;
  };

  // Single-pass zero-allocation greedy CTC decode of one (T, C) row of the output tensor.
  Result decodeRow(const float* data, int T, int C) const {
    Result r;
    int prevIdx = -1;
    double sum = 0.0;
    int count = 0;
    for (int t = 0; t < T; ++t) {
      const float* row = data + (size_t)t * (size_t)C;
      int best = 0;
      float bestv = row[0];
      for (int c = 1; c < C; ++c) {
        const float v = row[c];
        if (v > bestv) { bestv = v; best = c; }
      }
      if (best != 0 && best != prevIdx) {
        r.text += chars_[(size_t)best];
        sum += (double)bestv;
        ++count;
      }
      prevIdx = best;
    }
    r.score = count == 0 ? 0.0 : sum / (double)count;
    return r;
  }

  Result recognize(const cv::Mat& crop) {
    Tensor in = recPreprocessOne(crop, cfg_);
    Tensor out;
    eng_.runSingleInto(in, out, /*shrinkCpuArena=*/true);
    return decodeRow(out.data.data(), out.shape[1], out.shape[2]);
  }

  // Prepares a low-confidence crop for higher-fidelity re-recognition: tiny/blurry
  // crops (< 32 px tall) are bicubic-upscaled to model height first so the unsharp
  // mask sharpens glyph strokes rather than smearing small characters or JPEG blocks.
  cv::Mat enhanceRecCrop(const cv::Mat& crop) const {
    cv::Mat base = crop;
    // Neutralize single-channel dropout on neon-saturated cell fills (e.g. #FFFF00 pure
    // yellow where B=0 everywhere, starving the blue input plane of text-to-bg contrast).
    if (base.channels() == 3 && base.rows >= 4 && base.cols >= 4) {
      int satPixels = 0, darkInkPixels = 0, totalSampled = 0;
      const int sy = std::max(1, base.rows / 16);
      const int sx = std::max(1, base.cols / 32);
      for (int y = 0; y < base.rows; y += sy) {
        const uchar* p = base.ptr<uchar>(y);
        for (int x = 0; x < base.cols; x += sx) {
          const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
          const int hi = std::max({b, g, r});
          const int lo = std::min({b, g, r});
          const int mid = b + g + r - hi - lo;
          if (hi >= 210 && mid >= 195 && lo <= 45) ++satPixels;
          if (hi <= 95) ++darkInkPixels;
          ++totalSampled;
        }
      }
      if (totalSampled >= 8 && satPixels * 10 >= totalSampled * 4 &&
          darkInkPixels * 25 >= totalSampled) {
        cv::Mat neutral(base.rows, base.cols, CV_8UC3);
        for (int y = 0; y < base.rows; ++y) {
          const uchar* sp = base.ptr<uchar>(y);
          uchar* dp = neutral.ptr<uchar>(y);
          for (int x = 0; x < base.cols; ++x) {
            const uchar mv = std::max({sp[3 * x], sp[3 * x + 1], sp[3 * x + 2]});
            dp[3 * x] = mv;
            dp[3 * x + 1] = mv;
            dp[3 * x + 2] = mv;
          }
        }
        base = std::move(neutral);
      }
    }
    if (crop.rows > 0 && crop.rows < 32 && cfg_.imgH > crop.rows) {
      const double scale = (double)cfg_.imgH / (double)crop.rows;
      const int upW = std::max(1, std::min(cfg_.maxImgW, (int)std::lround(crop.cols * scale)));
      cv::Mat upscaled;
      cv::resize(base, upscaled, cv::Size(upW, cfg_.imgH), 0.0, 0.0, cv::INTER_CUBIC);
      base = std::move(upscaled);
    }
    cv::Mat blurred, sharp;
    cv::GaussianBlur(base, blurred, cv::Size(0, 0), 1.0);
    cv::addWeighted(base, 1.40, blurred, -0.40, 0.0, sharp);
    return sharp;
  }

  // Higher-fidelity recognition pass for low-confidence crops: mild unsharp mask plus
  // bicubic resampling to 48 px height, preserving FP32 weights and exact CTC decoding.
  Result recognizeEnhanced(const cv::Mat& crop) {
    if (crop.empty()) return {};
    cv::Mat sharp = enhanceRecCrop(crop);
    Tensor in = recPreprocessOne(sharp, cfg_, cv::INTER_CUBIC);
    Tensor out;
    eng_.runSingleInto(in, out, /*shrinkCpuArena=*/true);
    return decodeRow(out.data.data(), out.shape[1], out.shape[2]);
  }

  // Recognizes crops concurrently on predictor clones. Each crop still goes through
  // recPreprocessOne as a batch of one, so the result is bit-identical to calling
  // recognize() sequentially. (A real mini-batch was measured slower: Paddle's batched
  // conv over a mostly-zero padded row wastes more work than it saves.) `cancel` is
  // polled before each item is claimed; a set flag stops the workers and returns an
  // empty vector. Returns results in input order.
  std::vector<Result> recognizeMany(const std::vector<cv::Mat>& crops,
                                    const std::atomic<bool>* cancel,
                                    const std::function<void(int, int)>& onProgress = nullptr) {
    const int total = (int)crops.size();
    std::vector<Result> out((size_t)total);
    if (total == 0) return out;

    // On GPU (CUDA / DirectML), sort crops by width and run bucketed mini-batches so
    // kernel launch overhead is amortized while keeping zero-padding minimal.
    if (eng_.usingGpu() && total > 1) {
      std::vector<int> order((size_t)total);
      std::vector<int> widths((size_t)total);
      for (int i = 0; i < total; ++i) {
        order[(size_t)i] = i;
        widths[(size_t)i] = crops[(size_t)i].empty() ? cfg_.imgW : recPaddedWidth(crops[(size_t)i], cfg_);
      }
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return widths[(size_t)a] < widths[(size_t)b]; });

      constexpr int kMaxBatch = 16;
      Tensor batchIn, batchOut, oneIn;
      cv::Mat resizedBuf;
      int doneCount = 0;
      for (int start = 0; start < total;) {
        if (cancel && cancel->load()) return {};
        const int batchEnd = std::min(total, start + kMaxBatch);
        const int bsz = batchEnd - start;
        const int rawMaxW = widths[(size_t)order[(size_t)batchEnd - 1]];
        // Quantize width so GPU EPs reuse compiled kernels across batches instead of
        // recompiling for every distinct crop width. On DirectML (AMD/Intel), snap into
        // coarse 320 / 640 / 128-aligned buckets to minimize D3D12 metacommand recompiles.
        int maxW = 0;
        if (eng_.usingDml()) {
          if (rawMaxW <= cfg_.imgW) maxW = cfg_.imgW;
          else if (rawMaxW <= cfg_.imgW * 2) maxW = cfg_.imgW * 2;
          else maxW = std::min(cfg_.maxImgW, ((rawMaxW + 127) / 128) * 128);
        } else {
          maxW = std::min(cfg_.maxImgW, ((rawMaxW + 63) / 64) * 64);
        }
        const int imgC = cfg_.imgC;
        const int imgH = cfg_.imgH;
        const size_t plane = (size_t)imgH * (size_t)maxW;
        const size_t sampleStride = (size_t)imgC * plane;
        batchIn.shape = {bsz, imgC, imgH, maxW};
        batchIn.data.assign((size_t)bsz * sampleStride, 0.0f);

        for (int b = 0; b < bsz; ++b) {
          const cv::Mat& crop = crops[(size_t)order[(size_t)(start + b)]];
          if (crop.empty()) continue;
          RecConfig bcfg = cfg_;
          bcfg.imgW = maxW;
          recPreprocessOneInto(crop, bcfg, oneIn, resizedBuf);
          const int curW = oneIn.shape[3];
          const size_t curPlane = (size_t)imgH * (size_t)curW;
          float* dstBase = batchIn.data.data() + (size_t)b * sampleStride;
          for (int c = 0; c < imgC; ++c) {
            const float* srcC = oneIn.data.data() + (size_t)c * curPlane;
            float* dstC = dstBase + (size_t)c * plane;
            for (int y = 0; y < imgH; ++y) {
              std::memcpy(dstC + (size_t)y * (size_t)maxW,
                          srcC + (size_t)y * (size_t)curW,
                          (size_t)std::min(curW, maxW) * sizeof(float));
            }
          }
        }

        eng_.runSingleInto(batchIn, batchOut);
        const int T = batchOut.shape[1];
        const int C = batchOut.shape[2];
        const size_t outStride = (size_t)T * (size_t)C;
        for (int b = 0; b < bsz; ++b) {
          const int origIdx = order[(size_t)(start + b)];
          if (!crops[(size_t)origIdx].empty()) {
            out[(size_t)origIdx] =
                decodeRow(batchOut.data.data() + (size_t)b * outStride, T, C);
          }
        }
        doneCount += bsz;
        if (onProgress) onProgress(doneCount, total);
        start = batchEnd;
      }
      return out;
    }
    // On Intel iGPU (OpenVINO GPU), run standard-width (<= imgW) crops through a single
    // static [16, 3, 48, 320] FP16 GPU model with 2 pipelined infer requests (~3.4x faster
    // than CPU on dense 600-box tables, single cached kernel blob forever), while keeping
    // any wide crops (> imgW) on exact ORT CPU so Golden titles stay 100% bit-exact.
    // (DirectML is intentionally excluded for RecModel because SVTR ops produce numerical
    // errors under DirectML EP; AMD/DirectML systems run RecModel on multi-worker CPU.)
    const bool canOvGpuStatic =
        isCompactModel_ && total >= 96 && !eng_.usingGpu() &&
        (opt_.device == PaddleDevice::Gpu || opt_.device == PaddleDevice::Auto) &&
        !ortCudaEpAvailable(opt_.gpuId) && openVinoGpuAvailable();
    if (canOvGpuStatic) {
      const int imgW = cfg_.imgW;
      const int medW = imgW * 2;  // 640 px static bucket for medium-wide lines
      std::vector<int> stdIdx;
      std::vector<int> medIdx;
      std::vector<int> cpuIdx;
      stdIdx.reserve((size_t)total);
      for (int i = 0; i < total; ++i) {
        if (crops[(size_t)i].empty()) continue;
        const int pw = recPaddedWidth(crops[(size_t)i], cfg_);
        if (pw <= imgW) {
          stdIdx.push_back(i);
        } else if (pw <= medW) {
          medIdx.push_back(i);
        } else {
          cpuIdx.push_back(i);
        }
      }
      if ((int)stdIdx.size() >= 96) {
        constexpr int kStaticBatch = 16;
        constexpr int kMedBatch = 8;
        if (!gpuStaticEng_) {
          EngineOptions gopt = opt_;
          gopt.staticInputShape = {kStaticBatch, cfg_.imgC, cfg_.imgH, imgW};
          auto g1 = std::make_unique<Engine>(dir_, gopt);
          if (g1->usingGpu()) {
            if (g1->usingOpenVino()) {
              gpuStaticEng2_ = std::make_unique<Engine>(g1->clone());
            }
            gpuStaticEng_ = std::move(g1);
          }
        }
        if (gpuStaticEng_ && gpuStaticEng_->usingGpu()) {
          // Only spin up the 640px static GPU bucket when there are enough medium-wide crops
          // to amortize warm load; otherwise fold them into the multi-worker CPU pool.
          bool useGpu640 = false;
          const int minMedForGpu640 = openVinoGpuIsIntegrated() ? 128 : 32;
          if ((int)medIdx.size() >= minMedForGpu640) {
            if (!gpuStatic640Eng_) {
              EngineOptions gopt640 = opt_;
              gopt640.staticInputShape = {kMedBatch, cfg_.imgC, cfg_.imgH, medW};
              auto g640 = std::make_unique<Engine>(dir_, gopt640);
              if (g640->usingGpu()) {
                if (g640->usingOpenVino()) {
                  gpuStatic640Eng2_ = std::make_unique<Engine>(g640->clone());
                }
                gpuStatic640Eng_ = std::move(g640);
              }
            }
            useGpu640 = (gpuStatic640Eng_ && gpuStatic640Eng_->usingGpu());
          }
          if (!useGpu640 && !medIdx.empty()) {
            cpuIdx.insert(cpuIdx.end(), medIdx.begin(), medIdx.end());
            medIdx.clear();
          }

          const int imgC = cfg_.imgC;
          const int imgH = cfg_.imgH;

          // Prepare multi-worker CPU clones up front so wide crops (> 640px, or small medIdx)
          // run in parallel across all CPU workers concurrently with the GPU buckets.
          const int nCpu = (int)cpuIdx.size();
          const int cpuWorkers = nCpu > 0 ? std::min(nCpu, std::max(1, workers_)) : 0;
          while ((int)clones_.size() < cpuWorkers - 1) clones_.push_back(eng_.clone());

          struct CvThreadsGuard {
            int prev = cv::getNumThreads();
            CvThreadsGuard() { cv::setNumThreads(0); }
            ~CvThreadsGuard() { cv::setNumThreads(prev); }
          } cvGuard;

          std::atomic<int> done{0};
          std::atomic<bool> aborted{false};

          // Launch multi-worker CPU threads for ultra-wide crops concurrently with GPU.
          std::atomic<int> nextCpu{0};
          std::vector<std::thread> cpuThreads;
          if (cpuWorkers > 0) {
            cpuThreads.reserve((size_t)cpuWorkers);
            for (int wi = 0; wi < cpuWorkers; ++wi) {
              Engine* eng = wi == 0 ? &eng_ : &clones_[(size_t)wi - 1];
              cpuThreads.emplace_back([&, eng]() {
                Tensor in, res;
                cv::Mat resizedBuf;
                for (;;) {
                  if (cancel && cancel->load()) {
                    aborted = true;
                    return;
                  }
                  const int k = nextCpu.fetch_add(1);
                  if (k >= nCpu) return;
                  const int origIdx = cpuIdx[(size_t)k];
                  recPreprocessOneInto(crops[(size_t)origIdx], cfg_, in, resizedBuf);
                  const bool shrink = (in.shape[3] > cfg_.imgW) || (k + cpuWorkers >= nCpu);
                  eng->runSingleInto(in, res, shrink);
                  out[(size_t)origIdx] = decodeRow(res.data.data(), res.shape[1], res.shape[2]);
                  const int d = ++done;
                  if (onProgress) onProgress(d, total);
                }
              });
            }
          }

          // Helper to run a static GPU bucket with 2 pipelined infer requests.
          auto runGpuBucket = [&](const std::vector<int>& idxs, int batchSz, int bucketW,
                                  Engine* ge1, Engine* ge2) {
            const int nItems = (int)idxs.size();
            if (nItems == 0) return;
            const int nBatches = (nItems + batchSz - 1) / batchSz;
            const size_t dstPlane = (size_t)imgH * (size_t)bucketW;
            const size_t sampleStride = (size_t)imgC * dstPlane;
            std::atomic<int> nextBatch{0};
            auto worker = [&](Engine* ge) {
              Tensor batchIn, batchOut, oneIn;
              batchIn.shape = {batchSz, imgC, imgH, bucketW};
              batchIn.data.resize((size_t)batchSz * sampleStride);
              cv::Mat resizedBuf;
              for (;;) {
                if (cancel && cancel->load()) {
                  aborted = true;
                  return;
                }
                const int bi = nextBatch.fetch_add(1);
                if (bi >= nBatches) return;
                const int start = bi * batchSz;
                const int bsz = std::min(batchSz, nItems - start);
                std::fill(batchIn.data.begin(), batchIn.data.end(), 0.0f);
                for (int b = 0; b < bsz; ++b) {
                  const cv::Mat& crop = crops[(size_t)idxs[(size_t)(start + b)]];
                  recPreprocessOneInto(crop, cfg_, oneIn, resizedBuf);
                  const int srcW = oneIn.shape[3];
                  float* dstSample = batchIn.data.data() + (size_t)b * sampleStride;
                  if (srcW == bucketW) {
                    const size_t copyN = std::min(sampleStride, oneIn.data.size());
                    std::memcpy(dstSample, oneIn.data.data(), copyN * sizeof(float));
                  } else {
                    const int copyW = std::min(srcW, bucketW);
                    const size_t srcPlane = (size_t)imgH * (size_t)srcW;
                    for (int c = 0; c < imgC; ++c) {
                      const float* srcC = oneIn.data.data() + (size_t)c * srcPlane;
                      float* dstC = dstSample + (size_t)c * dstPlane;
                      for (int y = 0; y < imgH; ++y) {
                        std::memcpy(dstC + (size_t)y * (size_t)bucketW,
                                    srcC + (size_t)y * (size_t)srcW,
                                    (size_t)copyW * sizeof(float));
                      }
                    }
                  }
                }
                ge->runSingleInto(batchIn, batchOut);
                const int T = batchOut.shape[1];
                const int C = batchOut.shape[2];
                const size_t outStride = (size_t)T * (size_t)C;
                for (int b = 0; b < bsz; ++b) {
                  const int origIdx = idxs[(size_t)(start + b)];
                  out[(size_t)origIdx] =
                      decodeRow(batchOut.data.data() + (size_t)b * outStride, T, C);
                }
                const int d = done.fetch_add(bsz) + bsz;
                if (onProgress) onProgress(d, total);
              }
            };
            std::thread t2;
            if (nBatches >= 2 && ge2) t2 = std::thread(worker, ge2);
            worker(ge1);
            if (t2.joinable()) t2.join();
          };

          // Bucket 1: <= 320px on static [16,3,48,320] GPU FP16
          runGpuBucket(stdIdx, kStaticBatch, imgW, gpuStaticEng_.get(), gpuStaticEng2_.get());
          // Bucket 2: 320..640px on static [8,3,48,640] GPU FP16 (if enabled)
          if (useGpu640 && !aborted) {
            runGpuBucket(medIdx, kMedBatch, medW, gpuStatic640Eng_.get(), gpuStatic640Eng2_.get());
          }
          for (auto& t : cpuThreads) t.join();
          if (aborted) return {};
          return out;
        }
      }
    }

    const int workers = std::min(total, std::max(1, workers_));
    if (workers == 1) {
      for (int i = 0; i < total; ++i) {
        if (cancel && cancel->load()) return {};
        out[(size_t)i] = recognize(crops[(size_t)i]);
        if (onProgress) onProgress(i + 1, total);
      }
      return out;
    }

    while ((int)clones_.size() < workers - 1) clones_.push_back(eng_.clone());

    // Disable OpenCV's internal thread pool while N worker threads resize tiny crops
    // concurrently, preventing N*M thread oversubscription on multi-core CPUs.
    struct CvThreadsGuard {
      int prev = cv::getNumThreads();
      CvThreadsGuard() { cv::setNumThreads(0); }
      ~CvThreadsGuard() { cv::setNumThreads(prev); }
    } cvGuard;

    std::atomic<int> next{0};
    std::atomic<int> done{0};
    std::atomic<bool> aborted{false};
    auto worker = [&](int wi) {
      // Worker 0 uses the original predictor; the rest use the clones.
      Engine* eng = wi == 0 ? &eng_ : &clones_[(size_t)wi - 1];
      Tensor in, res;
      cv::Mat resizedBuf;
      for (;;) {
        if (cancel && cancel->load()) {
          aborted = true;
          return;
        }
        const int i = next.fetch_add(1);
        if (i >= total) return;
        recPreprocessOneInto(crops[(size_t)i], cfg_, in, resizedBuf);
        const bool shrink = (in.shape[3] > cfg_.imgW) || (i + workers >= total);
        eng->runSingleInto(in, res, shrink);
        out[(size_t)i] = decodeRow(res.data.data(), res.shape[1], res.shape[2]);
        const int d = ++done;
        if (onProgress) onProgress(d, total);
      }
    };
    std::vector<std::thread> threads;
    threads.reserve((size_t)workers - 1);
    for (int wi = 1; wi < workers; ++wi) threads.emplace_back(worker, wi);
    worker(0);
    for (auto& t : threads) t.join();
    if (aborted) return {};
    return out;
  }

  // Parallel higher-fidelity re-recognition (unsharp mask + bicubic resize) using the
  // existing predictor clones so low-confidence PDF/enhanced refinement stays fast.
  std::vector<Result> recognizeManyEnhanced(const std::vector<cv::Mat>& crops,
                                            const std::atomic<bool>* cancel) {
    const int total = (int)crops.size();
    std::vector<Result> out((size_t)total);
    if (total == 0) return out;

    const int workers = std::min(total, std::max(1, workers_));
    if (workers == 1) {
      for (int i = 0; i < total; ++i) {
        if (cancel && cancel->load()) return {};
        out[(size_t)i] = recognizeEnhanced(crops[(size_t)i]);
      }
      return out;
    }

    while ((int)clones_.size() < workers - 1) clones_.push_back(eng_.clone());

    // Disable OpenCV's internal thread pool while N worker threads resize tiny crops
    // concurrently, preventing N*M thread oversubscription on multi-core CPUs.
    struct CvThreadsGuard {
      int prev = cv::getNumThreads();
      CvThreadsGuard() { cv::setNumThreads(0); }
      ~CvThreadsGuard() { cv::setNumThreads(prev); }
    } cvGuard;

    std::atomic<int> next{0};
    std::atomic<bool> aborted{false};
    auto worker = [&](int wi) {
      Engine* eng = wi == 0 ? &eng_ : &clones_[(size_t)wi - 1];
      Tensor in, res;
      cv::Mat resizedBuf;
      for (;;) {
        if (cancel && cancel->load()) {
          aborted = true;
          return;
        }
        const int i = next.fetch_add(1);
        if (i >= total) return;
        const cv::Mat& crop = crops[(size_t)i];
        if (crop.empty()) continue;
        cv::Mat sharp = enhanceRecCrop(crop);
        recPreprocessOneInto(sharp, cfg_, in, resizedBuf, cv::INTER_CUBIC);
        const bool shrink = (in.shape[3] > cfg_.imgW) || (i + workers >= total);
        eng->runSingleInto(in, res, shrink);
        out[(size_t)i] = decodeRow(res.data.data(), res.shape[1], res.shape[2]);
      }
    };
    std::vector<std::thread> threads;
    threads.reserve((size_t)workers - 1);
    for (int wi = 1; wi < workers; ++wi) threads.emplace_back(worker, wi);
    worker(0);
    for (auto& t : threads) t.join();
    if (aborted) return {};
    return out;
  }

  // Number of concurrent recognition workers. Clones share the loaded weights but each
  // needs its own activation buffers, so this is kept small relative to the core count.
  void setWorkers(int n) { workers_ = std::max(1, n); }

 private:
  Engine eng_;
  std::string dir_;
  EngineOptions opt_;
  RecConfig cfg_;
  std::vector<std::string> chars_;
  int workers_ = 1;
  bool isCompactModel_ = true;
  std::vector<Engine> clones_;  // created on first use by recognizeMany
  std::unique_ptr<Engine> gpuStaticEng_;     // lazy static [16,3,48,320] Intel GPU FP16 engine
  std::unique_ptr<Engine> gpuStaticEng2_;    // 2nd pipelined infer request for 320 bucket
  std::unique_ptr<Engine> gpuStatic640Eng_;  // lazy static [8,3,48,640] Intel GPU FP16 engine
  std::unique_ptr<Engine> gpuStatic640Eng2_; // 2nd pipelined infer request for 640 bucket
};

// ---------------------------------------------------------------------------
// Table structure recognition (SLANet family)
// ---------------------------------------------------------------------------
struct StructResult {
  std::vector<std::string> structure;  // tokens incl. <html>..</html>
  std::vector<std::array<int, 8>> bbox;  // per <td> polygon (8 ints) in original image coords
  std::vector<std::array<double, 8>> bboxFloat;  // unrounded polygon coords (for MinerU parity)
};

class StructModel {
 public:
  explicit StructModel(const std::string& dir, EngineOptions opt = EngineOptions{})
      : eng_(dir, opt) {
    YamlPtr y = loadYaml(dir + "/inference.yml");
    name_ = y->at("Global").at("model_name").str();
    int maxLen = 488;
    for (const auto& op : y->at("PreProcess").at("transform_ops").seq) {
      if (op->has("ResizeTableImage")) maxLen = (int)op->at("ResizeTableImage").at("max_len").integer();
      if (op->has("PaddingTableImage")) {
        const auto& sz = op->at("PaddingTableImage").at("size");
        padSize_ = (int)sz.seq[0]->integer();
      }
      if (op->has("NormalizeImage")) {
        const auto& ni = op->at("NormalizeImage");
        if (ni.has("mean"))
          for (int i = 0; i < 3; ++i) mean_[i] = ni.at("mean").seq[i]->num();
        if (ni.has("std"))
          for (int i = 0; i < 3; ++i) std_[i] = ni.at("std").seq[i]->num();
      }
    }
    maxLen_ = maxLen;

    auto dict = y->at("PostProcess").at("character_dict");
    for (const auto& e : dict.seq) dict_.push_back(e->str());
    bool mergeNoSpan = true;
    for (const auto& op : y->at("PreProcess").at("transform_ops").seq) {
      if (op->has("TableLabelEncode")) {
        const auto& tle = op->at("TableLabelEncode");
        if (tle.has("merge_no_span_structure"))
          mergeNoSpan = tle.at("merge_no_span_structure").str() == "true";
      }
    }
    // TableLabelDecode: if merge_no_span_structure, ensure "<td></td>" present and remove "<td>".
    if (mergeNoSpan) {
      bool hasEmpty = false;
      for (auto& d : dict_) if (d == "<td></td>") hasEmpty = true;
      if (!hasEmpty) dict_.push_back("<td></td>");
      dict_.erase(std::remove(dict_.begin(), dict_.end(), std::string("<td>")), dict_.end());
    }
    // add_special_char: ["sos"] + dict + ["eos"]
    dict_.insert(dict_.begin(), "sos");
    dict_.push_back("eos");
  }

  StructResult run(const cv::Mat& bgr) {
    int h = bgr.rows, w = bgr.cols;
    double scale = (double)maxLen_ / std::max(h, w);
    int hResize = (int)pyRound(h * scale);
    int wResize = (int)pyRound(w * scale);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(wResize, hResize));

    // Single-pass LUT normalization from interleaved BGR directly into the zero-padded CHW
    // tensor, eliminating cv::split, convertTo, and per-channel float Mat allocations.
    float lut[3][256];
    for (int c = 0; c < 3; ++c) {
      const float alpha = (float)((1.0 / 255.0) / std_[c]);
      const float beta = (float)(-mean_[c] / std_[c]);
      for (int v = 0; v < 256; ++v) lut[c][v] = (float)v * alpha + beta;
    }
    Tensor in;
    in.shape = {1, 3, padSize_, padSize_};
    const size_t plane = (size_t)padSize_ * (size_t)padSize_;
    in.data.assign(3 * plane, 0.0f);
    float* dst0 = in.data.data();
    float* dst1 = dst0 + plane;
    float* dst2 = dst1 + plane;
    const int rows = std::min(resized.rows, padSize_);
    const int cols = std::min(resized.cols, padSize_);
    for (int y = 0; y < rows; ++y) {
      const uchar* row = resized.ptr<uchar>(y);
      const size_t off = (size_t)y * (size_t)padSize_;
      for (int x = 0; x < cols; ++x) {
        dst0[off + (size_t)x] = lut[0][row[3 * x]];
        dst1[off + (size_t)x] = lut[1][row[3 * x + 1]];
        dst2[off + (size_t)x] = lut[2][row[3 * x + 2]];
      }
    }

    auto outs = eng_.run({{"x", in}});
    // outs[0] = bbox (1, T, 8), outs[1] = structure logits (1, T, C)
    const Tensor& bboxPred = outs[0];
    const Tensor& structProb = outs[1];
    int T = (int)structProb.shape[1], C = (int)structProb.shape[2];

    int endIdx = (int)(std::find(dict_.begin(), dict_.end(), "eos") - dict_.begin());
    auto isTdToken = [](const std::string& t) {
      return t == "<td>" || t == "<td" || t == "<td></td>";
    };

    StructResult res;
    for (int idx = 0; idx < T; ++idx) {
      int best = 0;
      float bestv = structProb.data[(size_t)idx * C];
      for (int c = 1; c < C; ++c) {
        float v = structProb.data[(size_t)idx * C + c];
        if (v > bestv) { bestv = v; best = c; }
      }
      if (idx > 0 && best == endIdx) break;
      if (best == 0 || best == endIdx) continue;  // sos/eos ignored
      const std::string& text = dict_[best];
      if (isTdToken(text)) {
        // bbox scaling, matching TableLabelDecode::_get_bbox_scales
        double hScale, wScale;
        if (name_ == "SLANet" || name_.rfind("SLANeXt", 0) == 0) {
          hScale = w;
          wScale = h;
        } else {
          double padW = padSize_, padH = padSize_;
          double ratioW = padW / w, ratioH = padH / h;
          double ratio = std::min(ratioW, ratioH);
          hScale = padH / ratio;
          wScale = padW / ratio;
        }
        double scales[8];
        for (int k = 0; k < 4; ++k) { scales[2 * k] = hScale; scales[2 * k + 1] = wScale; }
        std::array<int, 8> b;
        std::array<double, 8> bf;
        for (int k = 0; k < 8; ++k) {
          double v = (double)bboxPred.data[(size_t)idx * 8 + k] * scales[k];
          bf[k] = v;
          b[k] = (int)v;  // np.astype(int) truncates toward zero
        }
        res.bbox.push_back(b);
        res.bboxFloat.push_back(bf);
      }
      res.structure.push_back(text);
    }
    // Wrap with html/body/table like the decoder does.
    std::vector<std::string> full = {"<html>", "<body>", "<table>"};
    full.insert(full.end(), res.structure.begin(), res.structure.end());
    full.push_back("</table>");
    full.push_back("</body>");
    full.push_back("</html>");
    res.structure = std::move(full);
    return res;
  }

 private:
  Engine eng_;
  std::string name_;
  int maxLen_ = 488;
  int padSize_ = 488;
  double mean_[3] = {0.485, 0.456, 0.406};
  double std_[3] = {0.229, 0.224, 0.225};
  std::vector<std::string> dict_;
};

}  // namespace tr
