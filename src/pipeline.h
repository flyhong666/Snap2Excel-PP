#pragma once
// End-to-end table recognition pipeline, mirroring paddlex 3.8.0
// TableRecognitionPipelineV2 (use_layout_detection=False, no doc preprocessor).
#include <opencv2/core.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "dl_models.h"
#include "models.h"
#include "profile.h"

namespace tr {

// ---------------------------------------------------------------------------
// Table classification (PP-LCNet_x1_0_table_cls)
// ---------------------------------------------------------------------------
class ClsModel {
 public:
  explicit ClsModel(const std::string& dir, EngineOptions opt = EngineOptions{})
      : eng_(dir, opt) {
    YamlPtr y = loadYaml(dir + "/inference.yml");
    const auto& pp = y->at("PostProcess").at("Topk");
    if (pp.has("label_list"))
      for (const auto& e : pp.at("label_list").seq) labels_.push_back(e->str());
  }

  // Returns the label and confidence score of the argmax prediction.
  std::pair<std::string, double> classifyWithScore(const cv::Mat& bgrIn) {
    // ResizeImage resize_short=256, CropImage size=224 (center), Normalize, ToCHW.
    // Single-pass LUT directly swaps BGR->RGB and normalizes into planar CHW float32.
    int h = bgrIn.rows, w = bgrIn.cols;
    double scale = 256.0 / std::min(h, w);
    int hResize = (int)pyRound(h * scale);
    int wResize = (int)pyRound(w * scale);
    cv::Mat resizedBgr;
    cv::resize(bgrIn, resizedBgr, cv::Size(wResize, hResize));

    const int cw = 224, ch = 224;
    const int x1 = std::max(0, (resizedBgr.cols - cw) / 2);
    const int y1 = std::max(0, (resizedBgr.rows - ch) / 2);
    const cv::Mat cropped = resizedBgr(cv::Rect(x1, y1, cw, ch));

    static const auto kClsLut = []() {
      std::array<std::array<float, 256>, 3> lut{};
      const double mean[3] = {0.485, 0.456, 0.406};
      const double stdv[3] = {0.229, 0.224, 0.225};
      for (int c = 0; c < 3; ++c) {
        const float alpha = (float)((1.0 / 255.0) / stdv[c]);
        const float beta = (float)(-mean[c] / stdv[c]);
        for (int v = 0; v < 256; ++v) lut[(size_t)c][(size_t)v] = (float)v * alpha + beta;
      }
      return lut;
    }();
    Tensor in;
    in.shape = {1, 3, ch, cw};
    const size_t plane = (size_t)ch * (size_t)cw;
    in.data.resize(3 * plane);
    float* dst0 = in.data.data();
    float* dst1 = dst0 + plane;
    float* dst2 = dst1 + plane;
    for (int y = 0; y < ch; ++y) {
      const uchar* row = cropped.ptr<uchar>(y);
      const size_t off = (size_t)y * (size_t)cw;
      for (int x = 0; x < cw; ++x) {
        // BGR -> RGB: R=row[3*x+2], G=row[3*x+1], B=row[3*x+0]
        dst0[off + (size_t)x] = kClsLut[0][row[3 * x + 2]];
        dst1[off + (size_t)x] = kClsLut[1][row[3 * x + 1]];
        dst2[off + (size_t)x] = kClsLut[2][row[3 * x]];
      }
    }

    Tensor out;
    eng_.runSingleInto(in, out, /*shrinkCpuArena=*/true);
    int best = 0;
    for (int i = 1; i < (int)out.data.size(); ++i)
      if (out.data[i] > out.data[best]) best = i;
    const double score = out.data.empty() ? 0.0 : (double)out.data[best];
    const std::string label = labels_.empty() ? std::to_string(best) : labels_[best];
    return {label, score};
  }

  // Returns the label of the argmax score.
  std::string classify(const cv::Mat& bgrIn) {
    return classifyWithScore(bgrIn).first;
  }

 private:
  Engine eng_;
  std::vector<std::string> labels_;
};

// ---------------------------------------------------------------------------
// Table cell detection (RT-DETR-L)
// ---------------------------------------------------------------------------
class CellDetModel {
 public:
  explicit CellDetModel(const std::string& dir, EngineOptions opt = EngineOptions{})
      : eng_(dir, opt) {
    YamlPtr y = loadYaml(dir + "/inference.yml");
    if (y->has("label_list"))
      for (const auto& e : y->at("label_list").seq) labels_.push_back(e->str());
  }

  // Returns cell boxes [x1,y1,x2,y2] filtered by score, in original image coordinates.
  std::vector<Box> detect(const cv::Mat& bgrIn, double threshold) {
    int h = bgrIn.rows, w = bgrIn.cols;
    const int target = 640;
    // Resize (keep_ratio=False) -> (640, 640); Normalize none; Permute.
    // Single-pass LUT swaps BGR->RGB and scales by 1/255 directly into planar CHW.
    cv::Mat resizedBgr;
    cv::resize(bgrIn, resizedBgr, cv::Size(target, target), 0, 0, cv::INTER_CUBIC);

    static const std::array<float, 256> kScaleLut = [] {
      std::array<float, 256> a{};
      for (int i = 0; i < 256; ++i) a[(size_t)i] = (float)i * (1.0f / 255.0f);
      return a;
    }();
    Tensor img;
    img.shape = {1, 3, target, target};
    const size_t plane = (size_t)target * (size_t)target;
    img.data.resize(3 * plane);
    float* dst0 = img.data.data();
    float* dst1 = dst0 + plane;
    float* dst2 = dst1 + plane;
    for (int y = 0; y < target; ++y) {
      const uchar* row = resizedBgr.ptr<uchar>(y);
      const size_t off = (size_t)y * (size_t)target;
      for (int x = 0; x < target; ++x) {
        dst0[off + (size_t)x] = kScaleLut[row[3 * x + 2]];
        dst1[off + (size_t)x] = kScaleLut[row[3 * x + 1]];
        dst2[off + (size_t)x] = kScaleLut[row[3 * x]];
      }
    }

    Tensor imShape;
    imShape.shape = {1, 2};
    imShape.data = {(float)target, (float)target};
    // ToBatch reverses scale_factors -> [h_scale, w_scale].
    Tensor scaleFactor;
    scaleFactor.shape = {1, 2};
    scaleFactor.data = {(float)target / h, (float)target / w};

    auto outs = eng_.run({{"im_shape", imShape}, {"image", img}, {"scale_factor", scaleFactor}});
    const Tensor& boxes = outs[0];  // (N, 6) [cls, score, x1, y1, x2, y2]
    std::vector<Box> result;
    int n = boxes.shape[0];
    for (int i = 0; i < n; ++i) {
      double cls = boxes.data[(size_t)i * 6 + 0];
      double score = boxes.data[(size_t)i * 6 + 1];
      if (!(score > threshold) || !(cls > -1)) continue;
      double x1 = boxes.data[(size_t)i * 6 + 2];
      double y1 = boxes.data[(size_t)i * 6 + 3];
      double x2 = boxes.data[(size_t)i * 6 + 4];
      double y2 = boxes.data[(size_t)i * 6 + 5];
      x1 = std::max(0.0, x1);
      y1 = std::max(0.0, y1);
      x2 = std::min((double)w, x2);
      y2 = std::min((double)h, y2);
      if (x2 <= x1 || y2 <= y1) continue;
      result.push_back({x1, y1, x2, y2});
    }
    return result;
  }

 private:
  Engine eng_;
  std::vector<std::string> labels_;
};

// ---------------------------------------------------------------------------
// Document layout detection (PP-DocLayoutV4 / V2 / PP-DocLayout_plus-L)
// Supports both 6-col axis-aligned DETR outputs and 10-col rotated-quad +
// pointer-network reading-order outputs (PP-DocLayoutV4).
// ---------------------------------------------------------------------------
struct LayoutRegion {
  std::string label;
  double score = 0.0;
  Box box;
  std::array<cv::Point2f, 4> quad{};
  bool hasQuad = false;
  int readingOrder = -1;  // >= 0 when predicted by neural pointer-network reading order
};

class LayoutDetModel {
 public:
  explicit LayoutDetModel(const std::string& dir, EngineOptions opt = EngineOptions{})
      : eng_(dir, opt) {
    YamlPtr y = loadYaml(dir + "/inference.yml");
    if (y->has("label_list")) {
      for (const auto& e : y->at("label_list").seq) labels_.push_back(e->str());
    }
    // PaddleX DETR inference.yml often puts `- label` at indent 0 right below `label_list:`,
    // which yaml_lite's strict indent > parent rule skips. Read it directly as fallback.
    if (labels_.empty()) {
      std::ifstream ifs(dir + "/inference.yml");
      std::string line;
      bool inLabels = false;
      while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!inLabels) {
          if (line == "label_list:") inLabels = true;
          continue;
        }
        size_t pos = line.find_first_not_of(" \t");
        if (pos == std::string::npos) continue;
        if (line[pos] != '-') break;
        std::string item = line.substr(pos + 1);
        size_t s = item.find_first_not_of(" \t\"'");
        if (s == std::string::npos) continue;
        size_t e = item.find_last_not_of(" \t\"'");
        labels_.push_back(item.substr(s, e - s + 1));
      }
    }
    // PaddleX DETR inference.yml uses either `PreProcess.transform_ops` or `Preprocess` list.
    auto checkResizeOp = [&](const YamlNode& op) {
      if (op.has("Resize") && op.at("Resize").has("target_size")) {
        const auto& ts = op.at("Resize").at("target_size").seq;
        if (!ts.empty()) {
          const int sz = (int)ts[0]->num();
          if (sz >= 320 && sz <= 1600) targetSize_ = sz;
        }
      } else if (op.has("type") && op.at("type").str() == "Resize" && op.has("target_size")) {
        const auto& ts = op.at("target_size").seq;
        if (!ts.empty()) {
          const int sz = (int)ts[0]->num();
          if (sz >= 320 && sz <= 1600) targetSize_ = sz;
        }
      }
    };
    if (y->has("PreProcess") && y->at("PreProcess").has("transform_ops")) {
      for (const auto& op : y->at("PreProcess").at("transform_ops").seq) checkResizeOp(*op);
    } else if (y->has("Preprocess")) {
      for (const auto& op : y->at("Preprocess").seq) checkResizeOp(*op);
    }
  }

  std::vector<LayoutRegion> detect(const cv::Mat& bgrIn, double threshold = 0.5) {
    const int h = bgrIn.rows, w = bgrIn.cols;
    const int target = targetSize_;
    cv::Mat resizedBgr;
    cv::resize(bgrIn, resizedBgr, cv::Size(target, target), 0, 0, cv::INTER_CUBIC);

    static const std::array<float, 256> kScaleLut = [] {
      std::array<float, 256> a{};
      for (int i = 0; i < 256; ++i) a[(size_t)i] = (float)i * (1.0f / 255.0f);
      return a;
    }();
    Tensor img;
    img.shape = {1, 3, target, target};
    const size_t plane = (size_t)target * (size_t)target;
    img.data.resize(3 * plane);
    float* dst0 = img.data.data();
    float* dst1 = dst0 + plane;
    float* dst2 = dst1 + plane;
    for (int y = 0; y < target; ++y) {
      const uchar* row = resizedBgr.ptr<uchar>(y);
      const size_t off = (size_t)y * (size_t)target;
      for (int x = 0; x < target; ++x) {
        dst0[off + (size_t)x] = kScaleLut[row[3 * x + 2]];
        dst1[off + (size_t)x] = kScaleLut[row[3 * x + 1]];
        dst2[off + (size_t)x] = kScaleLut[row[3 * x]];
      }
    }

    Tensor imShape;
    imShape.shape = {1, 2};
    imShape.data = {(float)target, (float)target};
    Tensor scaleFactor;
    scaleFactor.shape = {1, 2};
    scaleFactor.data = {(float)target / (float)h, (float)target / (float)w};

    std::map<std::string, Tensor> feed;
    for (const auto& inName : eng_.inputNames()) {
      if (inName == "im_shape") feed[inName] = imShape;
      else if (inName == "image") feed[inName] = img;
      else if (inName == "scale_factor") feed[inName] = scaleFactor;
    }
    if (feed.empty()) {
      feed = {{"im_shape", imShape}, {"image", img}, {"scale_factor", scaleFactor}};
    }

    auto outs = eng_.run(feed);
    if (outs.empty()) return {};
    const Tensor& boxes = outs[0];
    const int n = boxes.shape.empty() ? 0 : (int)boxes.shape[0];
    const int stride = (boxes.shape.size() >= 2 && boxes.shape[1] >= 6) ? (int)boxes.shape[1] : 6;
    if (n <= 0 || (int)boxes.data.size() < n * stride) return {};

    // PP-DocLayoutV4 D^2RO (Dual-Relation Reading Order):
    //   OUT[2]: (1, Q) int64 query-slot mapping q_i = OUT[2][i]
    //   OUT[3]: (1, Q, Q) float32 antisymmetric global precedence logits relative_order_logits[q_i, q_j]
    //           where > 0 means detection i is globally read BEFORE detection j.
    const bool hasD2ro =
        outs.size() >= 4 && outs[2].dtype == 1 && !outs[2].raw.empty() &&
        outs[3].dtype == 0 && outs[3].shape.size() == 3 &&
        outs[3].shape[1] > 0 && outs[3].shape[1] == outs[3].shape[2] &&
        outs[3].data.size() >= static_cast<size_t>(outs[3].shape[1]) * static_cast<size_t>(outs[3].shape[2]);
    const int64_t* queryMap = hasD2ro ? reinterpret_cast<const int64_t*>(outs[2].raw.data()) : nullptr;
    const size_t queryMapLen = hasD2ro ? (outs[2].raw.size() / sizeof(int64_t)) : 0;
    const int d2roQ = hasD2ro ? outs[3].shape[1] : 0;
    const float* relLogits = hasD2ro ? outs[3].data.data() : nullptr;

    std::vector<LayoutRegion> result;
    std::vector<int> keptQueryIdx;
    for (int i = 0; i < n; ++i) {
      const float* row = boxes.data.data() + (size_t)i * (size_t)stride;
      const int cls = (int)std::lround(row[0]);
      const double score = (double)row[1];
      if (!(score >= threshold) || cls < 0) continue;

      LayoutRegion reg;
      reg.label = (cls < (int)labels_.size()) ? labels_[(size_t)cls] : std::to_string(cls);
      reg.score = score;
      if (stride >= 10) {
        // PP-DocLayoutV4: [cls, score, x1, y1, x2, y2, x3, y3, x4, y4]
        double minX = (double)w, minY = (double)h, maxX = 0.0, maxY = 0.0;
        for (int p = 0; p < 4; ++p) {
          const float px = std::clamp(row[2 + 2 * p], 0.0f, (float)w);
          const float py = std::clamp(row[3 + 2 * p], 0.0f, (float)h);
          reg.quad[(size_t)p] = cv::Point2f(px, py);
          minX = std::min(minX, (double)px);
          minY = std::min(minY, (double)py);
          maxX = std::max(maxX, (double)px);
          maxY = std::max(maxY, (double)py);
        }
        reg.box = {minX, minY, maxX, maxY};
        reg.hasQuad = true;
      } else {
        const double x1 = std::max(0.0, (double)row[2]);
        const double y1 = std::max(0.0, (double)row[3]);
        const double x2 = std::min((double)w, (double)row[4]);
        const double y2 = std::min((double)h, (double)row[5]);
        reg.box = {x1, y1, x2, y2};
        if (stride == 7) {
          reg.readingOrder = (int)std::lround(row[6]);
        }
      }
      if (reg.box.x2 <= reg.box.x1 || reg.box.y2 <= reg.box.y1) continue;
      result.push_back(std::move(reg));
      int qi = -1;
      if (hasD2ro && static_cast<size_t>(i) < queryMapLen) {
        const int64_t q = queryMap[i];
        if (q >= 0 && q < d2roQ) qi = static_cast<int>(q);
      }
      keptQueryIdx.push_back(qi);
    }

    if (hasD2ro && result.size() >= 2) {
      const size_t M = result.size();
      std::vector<int> wins(M, 0);
      std::vector<double> margin(M, 0.0);
      std::vector<size_t> order(M);
      for (size_t a = 0; a < M; ++a) {
        order[a] = a;
        const int qa = keptQueryIdx[a];
        if (qa < 0) continue;
        const float* rRow = relLogits + static_cast<size_t>(qa) * static_cast<size_t>(d2roQ);
        for (size_t b = 0; b < M; ++b) {
          if (a == b) continue;
          const int qb = keptQueryIdx[b];
          if (qb < 0) continue;
          const float v = rRow[qb];
          if (v > 0.0f) ++wins[a];
          margin[a] += std::tanh(static_cast<double>(v) * 0.25);
        }
      }
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (wins[a] != wins[b]) return wins[a] > wins[b];
        if (std::fabs(margin[a] - margin[b]) > 1e-6) return margin[a] > margin[b];
        return result[a].box.y1 < result[b].box.y1;
      });
      for (size_t rank = 0; rank < M; ++rank) {
        if (keptQueryIdx[order[rank]] >= 0) {
          result[order[rank]].readingOrder = static_cast<int>(rank);
        }
      }
    } else if (hasD2ro && result.size() == 1 && keptQueryIdx[0] >= 0) {
      result[0].readingOrder = 0;
    }
    return result;
  }

  // Returns deduplicated table regions sorted in reading order (top-to-bottom, left-to-right).
  // Deduplicates table regions from detect() output and sorts them in reading order.
  static std::vector<LayoutRegion> filterTables(const std::vector<LayoutRegion>& all) {
    std::vector<LayoutRegion> tables;
    for (const auto& r : all) {
      if (r.label == "table") tables.push_back(r);
    }
    std::sort(tables.begin(), tables.end(),
              [](const LayoutRegion& a, const LayoutRegion& b) { return a.score > b.score; });

    auto boxArea = [](const Box& b) {
      return std::max(0.0, b.x2 - b.x1) * std::max(0.0, b.y2 - b.y1);
    };
    auto interArea = [](const Box& a, const Box& b) {
      const double ix1 = std::max(a.x1, b.x1);
      const double iy1 = std::max(a.y1, b.y1);
      const double ix2 = std::min(a.x2, b.x2);
      const double iy2 = std::min(a.y2, b.y2);
      return std::max(0.0, ix2 - ix1) * std::max(0.0, iy2 - iy1);
    };

    std::vector<LayoutRegion> kept;
    for (const auto& cand : tables) {
      const double ca = boxArea(cand.box);
      if (ca <= 0.0) continue;
      bool dup = false;
      for (const auto& k : kept) {
        const double ka = boxArea(k.box);
        const double inter = interArea(cand.box, k.box);
        const double uni = ca + ka - inter;
        const double iou = uni > 0.0 ? inter / uni : 0.0;
        const double contain = inter / std::min(ca, ka);
        if (iou > 0.45 || contain > 0.85) {
          dup = true;
          break;
        }
      }
      if (!dup) kept.push_back(cand);
    }

    // Sort in reading order: prefer neural readingOrder (PP-DocLayoutV4/V2) when present,
    // falling back to row-grouped geometric top-to-bottom / left-to-right order.
    std::sort(kept.begin(), kept.end(), [](const LayoutRegion& a, const LayoutRegion& b) {
      if (a.readingOrder >= 0 && b.readingOrder >= 0 && a.readingOrder != b.readingOrder) {
        return a.readingOrder < b.readingOrder;
      }
      const double yOverlap = std::min(a.box.y2, b.box.y2) - std::max(a.box.y1, b.box.y1);
      const double minH = std::min(a.box.y2 - a.box.y1, b.box.y2 - b.box.y1);
      if (minH > 0.0 && yOverlap > 0.4 * minH) return a.box.x1 < b.box.x1;
      return a.box.y1 < b.box.y1;
    });
    return kept;
  }

  std::vector<LayoutRegion> detectTables(const cv::Mat& bgrIn, double threshold = 0.5) {
    return filterTables(detect(bgrIn, threshold));
  }

 private:
  Engine eng_;
  std::vector<std::string> labels_;
  int targetSize_ = 800;
};

// ---------------------------------------------------------------------------
// OCR pipeline (detect -> sort -> crop -> recognize)
// ---------------------------------------------------------------------------
struct OcrBox {
  std::vector<cv::Point> poly;  // 4 int points
  Box rect;                     // bounding rect (int)
  std::string text;
  double score = 0;
};

// SortQuadBoxes: sort by (y of first point, x of first point), then bubble neighbouring
// boxes whose first-point y differ by less than an adaptive row tolerance to the left.
inline std::vector<std::vector<cv::Point>> sortQuadBoxes(std::vector<std::vector<cv::Point>> polys) {
  double rowTol = 10.0;
  if (polys.size() >= 3) {
    std::vector<double> heights;
    heights.reserve(polys.size());
    for (const auto& poly : polys) {
      if (poly.empty()) continue;
      int minY = poly[0].y, maxY = poly[0].y;
      for (const auto& p : poly) {
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
      }
      if (maxY > minY) heights.push_back((double)(maxY - minY));
    }
    if (!heights.empty()) {
      std::sort(heights.begin(), heights.end());
      rowTol = std::clamp(heights[heights.size() / 2] * 0.45, 6.0, 25.0);
    }
  }
  std::stable_sort(polys.begin(), polys.end(),
                   [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
                     if (a[0].y != b[0].y) return a[0].y < b[0].y;
                     return a[0].x < b[0].x;
                   });
  int n = (int)polys.size();
  for (int i = 0; i < n - 1; ++i) {
    for (int j = i; j >= 0; --j) {
      if ((double)std::abs(polys[j + 1][0].y - polys[j][0].y) < rowTol &&
          polys[j + 1][0].x < polys[j][0].x)
        std::swap(polys[j], polys[j + 1]);
      else
        break;
    }
  }
  return polys;
}

class OcrPipeline {
 public:
  // `reuseModels` keeps det/rec loaded between run() calls (batch mode). When false the
  // two are constructed one after the other and never alive at once: detection's
  // activation tensors are the largest transient in the whole pipeline, so the
  // recognizer's weights must not be resident while it runs.
  OcrPipeline(const std::string& detDir, const std::string& recDir, bool reuseModels = false,
              EngineOptions detOpt = EngineOptions{}, EngineOptions recOpt = EngineOptions{},
              int recWorkers = 0, int highResDetLimit = 1440, bool refine = false)
      : detDir_(detDir),
        recDir_(recDir),
        reuseModels_(reuseModels),
        detOpt_(detOpt),
        recOpt_(recOpt),
        recWorkers_(recWorkers),
        highResDetLimit_(highResDetLimit),
        refine_(refine) {}

  void setRefine(bool refine) { refine_ = refine; }
  void setReuseModels(bool reuse) {
    reuseModels_ = reuse;
    if (!reuse) {
      det_.reset();
      rec_.reset();
      highAccRec_.reset();
      textlineOri_.reset();
    }
  }
  void releaseDet() { det_.reset(); }
  void setHighAccRecDir(const std::string& dir) {
    if (highAccRecDir_ != dir) {
      highAccRecDir_ = dir;
      highAccRec_.reset();
    }
  }
  void setTextlineOriDir(const std::string& dir) {
    if (textlineOriDir_ != dir) {
      textlineOriDir_ = dir;
      textlineOri_.reset();
    }
  }

  // Preloads the recognition model (and its predictor clones) so parallel OCR/table
  // branches do not stall `load_rec` behind `load_cell` on Paddle's global createMutex.
  void preloadRec() {
    if (rec_) return;
    StageTimer lt("load_rec");
    // Recognition is a stream of many tiny crops: one crop under-utilizes the CPU, so
    // throughput comes from running several crops at once on predictor clones rather
    // than from intra-op threads (which add OMP dispatch overhead per 48-px crop).
    // Each clone is therefore single-threaded, and the number of clones scales with
    // the physical cores.
    const int workers = recWorkers_ > 0 ? recWorkers_ : detectHardwareProfile().recWorkers;
    EngineOptions opt = recOpt_;
    opt.threads = 1;
    rec_ = std::make_unique<RecModel>(recDir_, opt);
    rec_->setWorkers(workers);
  }

  // True for images so tall that DB detection must run on horizontal bands (see
  // detectTextPolys). Callers also use this to enable rule-based table recovery.
  static bool isExtremeTall(int rows, int cols) {
    return rows >= 3000 && (double)rows >= 3.0 * (double)cols;
  }

  struct RunOptions {
    bool isPdfPage = false;         // PDF-tuned det resolution, zero-blur crop, blank skip & parallel refinement
    int pdfDetLimit = 1600;         // DB det long-side limit for cropped PDF pages
    double pdfRefineThresh = 0.88;  // re-recognize PDF crops scoring below this threshold
    int pdfRefineMaxBoxes = 48;     // cap refined crops per page to bound latency
    // Pre-detected polygons from an unscaled autoOrient probe on the exact same image,
    // avoiding a duplicate DetModel inference pass.
    const std::vector<std::vector<cv::Point>>* precomputedPolys = nullptr;
    bool deferRecRelease = false;   // keep rec_ loaded across postprocess re-OCR until caller resets ocr
    bool enable2dTiling = false;    // adaptive 2D overlapping tile DBNet for dense large-format tables (e.g. A3 PDF)
    bool force2dTiling = false;     // force 2D overlapping tile DBNet on images larger than 1440 px
    // Optional callback to batch-render tiny/low-conf boxes at 600 DPI directly from PDFium.
    std::function<std::vector<cv::Mat>(const std::vector<cv::Rect>&)> pdfRoiSupersampleFn;
    int pdfRoiSupersampleMaxBoxes = 48;
  };

  // `refinePolys` runs on the detected polygons before cropping; the caller uses it
  // to split a line of text that crossed a drawn column rule in a downscaled scan.
  using PolyRefiner = std::function<std::vector<std::vector<cv::Point>>(
      const cv::Mat&, const std::vector<std::vector<cv::Point>>&)>;
  std::vector<OcrBox> run(const cv::Mat& bgr,
                          const std::function<void(int done, int total)>& onRecProgress = nullptr,
                          const std::atomic<bool>* cancel = nullptr,
                          const PolyRefiner& refinePolys = nullptr,
                          const RunOptions& runOpt = RunOptions{}) {
    std::vector<std::vector<cv::Point>> polys;
    const int longSide = std::max(bgr.rows, bgr.cols);
    const int effDetLimit = (longSide > 1600) ? highResDetLimit_ : 960;
    const bool wants2dTiling =
        !isExtremeTall(bgr.rows, bgr.cols) &&
        ((runOpt.force2dTiling && longSide > 1440) ||
         (runOpt.enable2dTiling && runOpt.precomputedPolys &&
          needsDense2dTiling(bgr, *runOpt.precomputedPolys, effDetLimit)));
    const bool reusePrecomputed =
        runOpt.precomputedPolys && !isExtremeTall(bgr.rows, bgr.cols) && !wants2dTiling;
    if (reusePrecomputed) {
      polys = *runOpt.precomputedPolys;
      if (refinePolys) polys = refinePolys(bgr, polys);
      if (!reuseModels_) det_.reset();
    } else {
      if (!det_) {
        StageTimer lt("load_det");
        det_ = std::make_unique<DetModel>(detDir_, detOpt_);
      }
      // Effective params from table_recognition_v2.yaml GeneralOCR TextDetection.
      det_->config().limitSideLen = 960;
      det_->config().limitType = "max";
      det_->config().maxSideLimit = 4000;
      // A 960-px long side shrinks a high-resolution A4 scan ~4x: single small glyphs
      // (e.g. a one-digit weight) fall out of the DB score map, and text lines that
      // nearly touch a column rule merge across it. Later stages address original
      // pixels, so only detection needs the extra detail. Ordinary screenshots stay
      // on the PaddleX default; the cap keeps the det activation memory bounded.
      if (longSide > 1600) {
        det_->config().limitSideLen = highResDetLimit_;
      }
      det_->config().thresh = 0.3;
      det_->config().boxThresh = 0.4;
      det_->config().unclipRatio = 1.5;
      std::vector<double> scores;
      {
        StageTimer rt("run_det");
        if (runOpt.precomputedPolys && wants2dTiling) {
          polys = detectTextPolysTiled2d(bgr, *runOpt.precomputedPolys, cancel, refinePolys,
                                         &scores);
        } else {
          polys = detectTextPolys(bgr, cancel, refinePolys, &scores, runOpt.enable2dTiling,
                                  runOpt.force2dTiling);
        }
      }
      if (!reuseModels_ || longSide > 1600) {
        det_.reset();
      }
    }
    if (cancel && cancel->load()) return {};
    polys = sortQuadBoxes(polys);

    // Compute median text box height to protect narrow single-glyph cells from false
    // 90-degree vertical rotation in cropByQuad.
    double medianBoxHeight = 0.0;
    if (polys.size() >= 3) {
      std::vector<double> heights;
      heights.reserve(polys.size());
      for (const auto& poly : polys) {
        if (poly.empty()) continue;
        int minY = poly[0].y, maxY = poly[0].y;
        for (const auto& p : poly) {
          minY = std::min(minY, p.y);
          maxY = std::max(maxY, p.y);
        }
        if (maxY > minY) heights.push_back((double)(maxY - minY));
      }
      if (!heights.empty()) {
        std::sort(heights.begin(), heights.end());
        medianBoxHeight = heights[heights.size() / 2];
      }
    }

    // Fast blank/uniform-crop check used only for rasterized PDF pages to skip false-positive
    // empty boxes on faint grid intersections before invoking RecModel.
    auto isBlankCrop = [](const cv::Mat& m) -> bool {
      if (m.empty() || m.rows < 2 || m.cols < 2) return true;
      int lo = 255, hi = 0;
      const int stepY = std::max(1, m.rows / 12);
      const int stepX = std::max(1, m.cols / 32);
      for (int y = 0; y < m.rows; y += stepY) {
        const uchar* p = m.ptr<uchar>(y);
        for (int x = 0; x < m.cols; x += stepX) {
          const int lum = (p[3 * x] + 2 * p[3 * x + 1] + p[3 * x + 2]) >> 2;
          if (lum < lo) lo = lum;
          if (lum > hi) hi = lum;
          if (hi - lo >= 14) return false;
        }
      }
      return (hi - lo) < 14;
    };

    // Crop every poly (in parallel on multi-core CPUs when there are many boxes), sort
    // crops by aspect ratio descending (widest first to avoid tail latency), recognize,
    // then map back.
    struct Item { int idx; double ratio; };
    std::vector<Item> order;
    order.reserve(polys.size());
    std::vector<cv::Mat> crops(polys.size());
    std::vector<char> cropRotated(polys.size(), 0);
    const int nPolys = (int)polys.size();
    const int cropWorkers =
        nPolys >= 32 ? std::min(nPolys, std::max(1, recWorkers_ > 0 ? recWorkers_ : 4)) : 1;
    if (cropWorkers <= 1) {
      for (int i = 0; i < nPolys; ++i) {
        bool rotated = false;
        crops[(size_t)i] = runOpt.isPdfPage
                               ? cropByQuadPdf(bgr, polys[(size_t)i], medianBoxHeight, &rotated)
                               : cropByQuad(bgr, polys[(size_t)i], medianBoxHeight, &rotated);
        cropRotated[(size_t)i] = rotated ? 1 : 0;
      }
    } else {
      std::atomic<int> nextCrop{0};
      auto cropWorker = [&]() {
        for (;;) {
          const int i = nextCrop.fetch_add(1);
          if (i >= nPolys) return;
          bool rotated = false;
          crops[(size_t)i] = runOpt.isPdfPage
                                 ? cropByQuadPdf(bgr, polys[(size_t)i], medianBoxHeight, &rotated)
                                 : cropByQuad(bgr, polys[(size_t)i], medianBoxHeight, &rotated);
          cropRotated[(size_t)i] = rotated ? 1 : 0;
        }
      };
      std::vector<std::thread> cThreads;
      cThreads.reserve((size_t)cropWorkers - 1);
      for (int w = 1; w < cropWorkers; ++w) cThreads.emplace_back(cropWorker);
      cropWorker();
      for (auto& t : cThreads) t.join();
    }
    for (int i = 0; i < nPolys; ++i) {
      if (runOpt.isPdfPage && isBlankCrop(crops[(size_t)i])) continue;
      double ratio = (double)crops[(size_t)i].cols / (double)std::max(1, crops[(size_t)i].rows);
      order.push_back({i, ratio});
    }
    std::stable_sort(order.begin(), order.end(),
                     [](const Item& a, const Item& b) { return a.ratio > b.ratio; });

    const int total = (int)order.size();
    if (onRecProgress) onRecProgress(0, total);
    if (cancel && cancel->load()) return {};

    preloadRec();
    std::vector<RecModel::Result> results(polys.size());
    {
      StageTimer rt("run_rec");
      rt.note("boxes=" + std::to_string(total));
      // Crops are recognized in parallel by predictor clones. Each item is still a
      // batch-of-one through recPreprocessOne, so every crop's input tensor (and thus
      // its output) is identical to the sequential path.
      std::vector<cv::Mat> orderedCrops;
      orderedCrops.reserve((size_t)total);
      for (const auto& it : order) orderedCrops.push_back(crops[it.idx]);

      // Neural text-line orientation classification (PP-LCNet_x1_0_textline_ori):
      // detects upside-down (180 deg) text lines and flips them upright before CTC recognition.
      if (!textlineOriDir_.empty() && !orderedCrops.empty()) {
        const std::wstring oriOnnx = widenUtf8(textlineOriDir_) + L"\\model.onnx";
        if (GetFileAttributesW(oriOnnx.c_str()) != INVALID_FILE_ATTRIBUTES) {
          try {
            if (!textlineOri_) {
              StageTimer oriLt("load_textline_ori");
              EngineOptions oriOpt = detOpt_;
              oriOpt.staticInputShape.clear();
              textlineOri_ = std::make_unique<TextlineOriModel>(textlineOriDir_, oriOpt);
            }
            StageTimer oriRt("run_textline_ori");
            auto oriPreds = textlineOri_->classifyBatch(orderedCrops);
            for (size_t k = 0; k < oriPreds.size() && k < orderedCrops.size(); ++k) {
              if (oriPreds[k].first == 180 && oriPreds[k].second >= 0.90) {
                cv::Mat flipped;
                cv::rotate(orderedCrops[k], flipped, cv::ROTATE_180);
                orderedCrops[k] = std::move(flipped);
              }
            }
            if (!reuseModels_) textlineOri_.reset();
          } catch (...) {
            textlineOri_.reset();
          }
        }
      }

      std::vector<RecModel::Result> ordered = rec_->recognizeMany(
          orderedCrops, cancel, [&](int done, int all) {
            if (onRecProgress) onRecProgress(done, all);
          });
      if (ordered.empty() && total > 0) {
        if (!reuseModels_ && !runOpt.deferRecRelease) rec_.reset();
        return {};
      }
      for (int k = 0; k < total; ++k) results[order[k].idx] = std::move(ordered[(size_t)k]);

      // Model-guided vertical crop orientation: cropByQuad rotates tall boxes 90 deg CCW
      // by convention, which turns 90 deg CW headers upside down. When a rotated crop
      // scores low (or empty), test the opposite 90 deg rotation (180 deg flip of the
      // already-rotated crop) and let the recognition model's CTC confidence pick.
      std::vector<int> rotRetryIdx;
      std::vector<cv::Mat> rotRetryCrops;
      for (int i = 0; i < (int)polys.size(); ++i) {
        if (!cropRotated[(size_t)i] || crops[(size_t)i].empty()) continue;
        if (!results[(size_t)i].text.empty() && results[(size_t)i].score >= 0.85) continue;
        cv::Mat flipped;
        cv::rotate(crops[(size_t)i], flipped, cv::ROTATE_180);
        rotRetryIdx.push_back(i);
        rotRetryCrops.push_back(std::move(flipped));
      }
      if (!rotRetryCrops.empty()) {
        std::vector<RecModel::Result> alt = rec_->recognizeMany(rotRetryCrops, cancel);
        if (alt.size() == rotRetryIdx.size()) {
          for (size_t k = 0; k < rotRetryIdx.size(); ++k) {
            const int idx = rotRetryIdx[k];
            if (!alt[k].text.empty() && alt[k].score > results[(size_t)idx].score + 0.02) {
              results[(size_t)idx] = std::move(alt[k]);
            }
          }
        }
      }
      // Adaptive 600 DPI PDFium local ROI supersampling for tiny or low-confidence text
      // boxes on rasterized PDF pages: re-renders only the small failing boxes at 600 DPI
      // directly from PDF vectors instead of rasterizing the entire page at 600 DPI.
      if (runOpt.isPdfPage && runOpt.pdfRoiSupersampleFn && total > 0 &&
          !(cancel && cancel->load())) {
        struct SuperCand {
          int idx;
          int bh;
          double score;
          cv::Rect rect;
        };
        std::vector<SuperCand> cands;
        for (int i = 0; i < (int)polys.size(); ++i) {
          if (cropRotated[(size_t)i] || polys[(size_t)i].empty()) continue;
          const cv::Rect bb = cv::boundingRect(polys[(size_t)i]) & cv::Rect(0, 0, bgr.cols, bgr.rows);
          if (bb.width < 4 || bb.height < 4) continue;
          const double sc = results[(size_t)i].score;
          const bool emptyTxt = results[(size_t)i].text.empty();
          const bool tinyGlyph = (bb.height < 20);
          if (!emptyTxt && !tinyGlyph && sc >= runOpt.pdfRefineThresh) continue;
          const int padX = std::clamp(bb.height / 4, 2, 8);
          const int padY = std::clamp(bb.height / 5, 2, 6);
          const int rx0 = std::max(0, bb.x - padX);
          const int ry0 = std::max(0, bb.y - padY);
          const int rx1 = std::min(bgr.cols, bb.x + bb.width + padX);
          const int ry1 = std::min(bgr.rows, bb.y + bb.height + padY);
          if (rx1 <= rx0 || ry1 <= ry0) continue;
          cands.push_back({i, bb.height, emptyTxt ? 0.0 : sc, cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0)});
        }
        if (!cands.empty()) {
          std::sort(cands.begin(), cands.end(), [](const SuperCand& a, const SuperCand& b) {
            if (std::fabs(a.score - b.score) > 0.02) return a.score < b.score;
            return a.bh < b.bh;
          });
          const int maxSuper = std::clamp(runOpt.pdfRoiSupersampleMaxBoxes, 1, 96);
          if ((int)cands.size() > maxSuper) cands.resize((size_t)maxSuper);
          std::vector<cv::Rect> reqRects;
          reqRects.reserve(cands.size());
          for (const auto& c : cands) reqRects.push_back(c.rect);
          StageTimer sst("pdf_roi_supersample");
          sst.note("boxes=" + std::to_string(reqRects.size()));
          std::vector<cv::Mat> rawSuper = runOpt.pdfRoiSupersampleFn(reqRects);
          std::vector<int> validIdx;
          std::vector<cv::Mat> validCrops;
          validIdx.reserve(rawSuper.size());
          validCrops.reserve(rawSuper.size());
          for (size_t k = 0; k < rawSuper.size() && k < cands.size(); ++k) {
            if (rawSuper[k].empty() || rawSuper[k].rows < 6 || rawSuper[k].cols < 6) continue;
            validIdx.push_back(cands[k].idx);
            validCrops.push_back(std::move(rawSuper[k]));
          }
          if (!validCrops.empty()) {
            std::vector<RecModel::Result> superRes = rec_->recognizeMany(validCrops, cancel);
            if (superRes.size() == validIdx.size()) {
              for (size_t k = 0; k < validIdx.size(); ++k) {
                const int idx = validIdx[k];
                const bool wasEmpty = results[(size_t)idx].text.empty();
                if (superRes[k].text.empty()) continue;
                if ((wasEmpty && superRes[k].score >= 0.60) ||
                    (!wasEmpty && superRes[k].score > results[(size_t)idx].score + 0.01)) {
                  results[(size_t)idx] = std::move(superRes[k]);
                }
              }
            }
          }
        }
      }

      // Selective high-fidelity refinement for low-confidence crops.
      // when the recognizer's own CTC confidence distribution signals a genuinely degraded
      // image (blur, low-res downscale, heavy JPEG compression, or faded ink). Clean digital
      // screenshots and Golden Tests (mean score ~0.97+) never trip the degraded gate.
      int nonEmptyRec = 0;
      int lowConfRec = 0;
      double scoreSum = 0.0;
      for (int i = 0; i < (int)polys.size(); ++i) {
        if (results[(size_t)i].text.empty()) continue;
        ++nonEmptyRec;
        scoreSum += results[(size_t)i].score;
        if (results[(size_t)i].score < 0.85) ++lowConfRec;
      }
      const double meanRecScore = nonEmptyRec > 0 ? (scoreSum / (double)nonEmptyRec) : 1.0;
      const double lowConfRatio = nonEmptyRec > 0 ? ((double)lowConfRec / (double)nonEmptyRec) : 0.0;
      const bool autoDegradedRefine =
          !runOpt.isPdfPage && nonEmptyRec >= 6 &&
          ((lowConfRec >= 4 && lowConfRatio >= 0.20) || meanRecScore < 0.88);
      const bool doRefine = refine_ || runOpt.isPdfPage || autoDegradedRefine;
      if (doRefine && total > 0) {
        const double scoreThresh =
            runOpt.isPdfPage ? runOpt.pdfRefineThresh : (autoDegradedRefine ? 0.88 : 0.85);
        const int maxBoxes =
            runOpt.isPdfPage ? runOpt.pdfRefineMaxBoxes : (autoDegradedRefine ? 128 : 24);
        const double minGain = (runOpt.isPdfPage || autoDegradedRefine) ? 0.02 : 0.03;

        std::vector<int> candIdx;
        std::vector<cv::Mat> candCrops;
        candIdx.reserve((size_t)maxBoxes);
        candCrops.reserve((size_t)maxBoxes);
        for (int i = 0; i < (int)polys.size() && (int)candIdx.size() < maxBoxes; ++i) {
          if (results[(size_t)i].text.empty() || results[(size_t)i].score >= scoreThresh) continue;
          cv::Mat padded;
          if (runOpt.isPdfPage || autoDegradedRefine) {
            int yMin = polys[(size_t)i][0].y, yMax = yMin;
            for (const auto& p : polys[(size_t)i]) {
              yMin = std::min(yMin, p.y);
              yMax = std::max(yMax, p.y);
            }
            const int bh = std::max(1, yMax - yMin);
            const int padX = std::clamp(bh / 5, 2, 6);
            const int padY = std::clamp(bh / 8, 1, 4);
            padded = cropByQuadPaddedXY(bgr, polys[(size_t)i], padX, padY, medianBoxHeight);
          } else {
            padded = cropByQuadPadded(bgr, polys[(size_t)i], 2, medianBoxHeight);
          }
          if (padded.empty()) continue;
          candIdx.push_back(i);
          candCrops.push_back(std::move(padded));
        }
        if (!candCrops.empty()) {
          // Prefer RealESRGAN neural super-resolution for low-confidence text crops when
          // installed; fall back to CV bicubic+unsharp enhancement otherwise.
          std::vector<RecModel::Result> refined;
          if (hasNeuralSuperResModel()) {
            std::vector<cv::Mat> srCrops;
            srCrops.reserve(candCrops.size());
            for (const auto& c : candCrops) {
              cv::Mat sr;
              if (c.rows <= 96 && c.cols <= 640 && tryNeuralSuperRes(c, 2.0, sr)) {
                srCrops.push_back(std::move(sr));
              } else {
                srCrops.push_back(c);
              }
            }
            refined = rec_->recognizeMany(srCrops, cancel);
          } else {
            refined = rec_->recognizeManyEnhanced(candCrops, cancel);
          }
          if (refined.size() == candIdx.size()) {
            for (size_t k = 0; k < candIdx.size(); ++k) {
              const int idx = candIdx[k];
              if (!refined[k].text.empty() && refined[k].score > results[(size_t)idx].score + minGain) {
                results[(size_t)idx] = std::move(refined[k]);
              }
            }
          }
        }
      }

      // Optional two-tier high-accuracy recognition escalation: when a stronger rec model
      // (e.g. PP-OCRv6_medium_rec or PP-OCRv5_server_rec) is configured, re-recognize only
      // low-confidence crops (< 0.86) plus high-risk micro-font / neon-saturated / mixed
      // alphanumeric part-code crops where small_rec exhibits confident glyph confusion.
      if (!highAccRecDir_.empty() && highAccRecDir_ != recDir_ && total > 0) {
        auto isHighRiskMicroCrop = [&](int idx) -> bool {
          const cv::Mat& c = crops[(size_t)idx];
          const std::string& txt = results[(size_t)idx].text;
          if (c.empty() || txt.empty() || c.rows > 24) return false;
          if (results[(size_t)idx].score < 0.91) return true;
          // Check neon-saturated highlight background (e.g. #FFFF00 industrial schedule cells).
          if (c.channels() == 3 && c.rows <= 22) {
            int sat = 0, tot = 0;
            const int sy = std::max(1, c.rows / 6);
            const int sx = std::max(1, c.cols / 12);
            for (int y = 0; y < c.rows; y += sy) {
              const uchar* p = c.ptr<uchar>(y);
              for (int x = 0; x < c.cols; x += sx) {
                const int hi = std::max({(int)p[3 * x], (int)p[3 * x + 1], (int)p[3 * x + 2]});
                const int lo = std::min({(int)p[3 * x], (int)p[3 * x + 1], (int)p[3 * x + 2]});
                if (hi >= 175 && hi - lo >= 100) ++sat;
                ++tot;
              }
            }
            if (tot >= 4 && sat * 10 >= tot * 4) return true;
          }
          // Tiny mixed upper-alpha + digit industrial codes (e.g. WPG41/F1, DH23NFMK0050A005).
          if (c.rows <= 20 && txt.size() >= 6) {
            bool hasAlpha = false, hasDigit = false;
            for (unsigned char ch : txt) {
              if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) hasAlpha = true;
              else if (ch >= '0' && ch <= '9') hasDigit = true;
            }
            if (hasAlpha && hasDigit) return true;
          }
          return false;
        };

        std::vector<int> escIdx;
        std::vector<uint8_t> isMicroRisk(polys.size(), 0);
        for (int i = 0; i < (int)polys.size(); ++i) {
          if (results[(size_t)i].text.empty() || crops[(size_t)i].empty()) continue;
          const bool lowConf = results[(size_t)i].score < 0.86;
          const bool microRisk = !lowConf && isHighRiskMicroCrop(i);
          if (lowConf || microRisk) {
            isMicroRisk[(size_t)i] = microRisk ? 1 : 0;
            escIdx.push_back(i);
          }
        }
        if (!escIdx.empty()) {
          // Prioritize lowest-confidence crops and cap at 32 to keep CPU latency bounded.
          std::sort(escIdx.begin(), escIdx.end(), [&](int a, int b) {
            if (isMicroRisk[(size_t)a] != isMicroRisk[(size_t)b])
              return isMicroRisk[(size_t)a] < isMicroRisk[(size_t)b];
            return results[(size_t)a].score < results[(size_t)b].score;
          });
          if (escIdx.size() > 32) escIdx.resize(32);
          std::vector<cv::Mat> escCrops;
          escCrops.reserve(escIdx.size());
          bool needsEnhanced = doRefine;
          for (int idx : escIdx) {
            if (crops[(size_t)idx].rows < 32) needsEnhanced = true;
            if (doRefine || crops[(size_t)idx].rows < 32) {
              int yMin = polys[(size_t)idx][0].y, yMax = yMin;
              for (const auto& p : polys[(size_t)idx]) {
                yMin = std::min(yMin, p.y);
                yMax = std::max(yMax, p.y);
              }
              const int bh = std::max(1, yMax - yMin);
              const int padX = std::clamp(bh / 5, 2, 6);
              const int padY = std::clamp(bh / 8, 1, 4);
              cv::Mat padded = cropByQuadPaddedXY(bgr, polys[(size_t)idx], padX, padY, medianBoxHeight);
              escCrops.push_back(!padded.empty() ? std::move(padded) : crops[(size_t)idx]);
            } else {
              escCrops.push_back(crops[(size_t)idx]);
            }
          }
          try {
            if (!highAccRec_) {
              StageTimer lt("load_high_acc_rec");
              const int workers = recWorkers_ > 0 ? recWorkers_ : detectHardwareProfile().recWorkers;
              // Cap high-acc predictor clones at 2 so large medium/server rec models don't
              // blow past RAM on 16 GB hosts while still saturating CPU via intra-op threads.
              const int hiWorkers = std::min(2, std::max(1, workers));
              EngineOptions opt = recOpt_;
              opt.threads = std::max(1, workers / hiWorkers);
              highAccRec_ = std::make_unique<RecModel>(highAccRecDir_, opt);
              highAccRec_->setWorkers(hiWorkers);
            }
            StageTimer hrt("run_high_acc_rec");
            hrt.note("boxes=" + std::to_string(escCrops.size()));
            std::vector<RecModel::Result> upgraded =
                needsEnhanced ? highAccRec_->recognizeManyEnhanced(escCrops, cancel)
                              : highAccRec_->recognizeMany(escCrops, cancel);
            if (upgraded.size() == escIdx.size()) {
              for (size_t k = 0; k < escIdx.size(); ++k) {
                const int idx = escIdx[k];
                const double minDelta = isMicroRisk[(size_t)idx] ? -0.015 : 0.025;
                if (!upgraded[k].text.empty() &&
                    (!isMicroRisk[(size_t)idx] || upgraded[k].score >= 0.90) &&
                    upgraded[k].score > results[(size_t)idx].score + minDelta) {
                  results[(size_t)idx] = std::move(upgraded[k]);
                }
              }
            }
          } catch (...) {
            // Non-fatal: keep primary rec results if high-acc model cannot load.
            highAccRec_.reset();
            highAccRecDir_.clear();
          }
          if (!reuseModels_) highAccRec_.reset();
        }
      }
    }
    if (!reuseModels_ && !runOpt.deferRecRelease) rec_.reset();

    std::vector<OcrBox> out;
    for (int i = 0; i < (int)polys.size(); ++i) {
      // text_rec_score_thresh = 0: keep everything (including empty text with score 0).
      if (results[i].score < 0.0) continue;
      OcrBox b;
      b.poly = polys[i];
      int x1 = b.poly[0].x, x2 = b.poly[0].x, y1 = b.poly[0].y, y2 = b.poly[0].y;
      for (const auto& p : b.poly) {
        x1 = std::min(x1, p.x); x2 = std::max(x2, p.x);
        y1 = std::min(y1, p.y); y2 = std::max(y2, p.y);
      }
      b.rect = {(double)x1, (double)y1, (double)x2, (double)y2};
      b.text = results[i].text;
      b.score = results[i].score;
      const bool slashCandidate =
          b.text.empty() || b.text == "1" || b.text == "l" || b.text == "L" ||
          b.text == "7" || b.text == "|" ||
          (cropRotated[(size_t)i] && (b.text == "-" || b.text == "\xE2\x80\x94"));
      if (slashCandidate) {
        const cv::Rect bb = cv::Rect(x1 - 1, y1 - 1, (x2 - x1) + 2, (y2 - y1) + 2) &
                            cv::Rect(0, 0, bgr.cols, bgr.rows);
        if (bb.width > 0 && bb.height > 0 &&
            isLoneSlashGlyph(bgr(bb), /*rejectWideTopBar=*/(b.text == "7"))) {
          b.text = "/";
          if (b.score < 0.85) b.score = 0.85;
        }
      }
      out.push_back(std::move(b));
    }
    return out;
  }

  // Text-detection-only probe used by the page-orientation step. Loads det_ like run()
  // but skips recognition and all table stages, honoring the same DB config so the probe
  // sees what run() would see. Its polygons are advisory only and are never fed back into
  // run(), so upright-page detection/output is unchanged.
  std::vector<std::vector<cv::Point>> detectOnly(const cv::Mat& bgr, std::vector<double>* scores,
                                                 const std::atomic<bool>* cancel = nullptr,
                                                 bool keepDetLoaded = false) {
    if (!det_) {
      StageTimer lt("load_det");
      det_ = std::make_unique<DetModel>(detDir_, detOpt_);
    }
    det_->config().limitSideLen = 960;
    det_->config().limitType = "max";
    det_->config().maxSideLimit = 4000;
    const int longSide = std::max(bgr.rows, bgr.cols);
    if (longSide > 1600) det_->config().limitSideLen = highResDetLimit_;
    det_->config().thresh = 0.3;
    det_->config().boxThresh = 0.4;
    det_->config().unclipRatio = 1.5;
    std::vector<std::vector<cv::Point>> polys = detectTextPolys(bgr, cancel, {}, scores);
    if (!reuseModels_ && !keepDetLoaded) det_.reset();
    return polys;
  }

  // Fast neural text-line upside-down (180 deg) fraction probe for whole-page orientation
  // verification. Returns fraction in [0, 1] of sampled horizontal lines classified as 180 deg,
  // or -1.0 when textline_ori model is unavailable or too few horizontal lines were found.
  double probeUpsideDownFraction(const cv::Mat& bgr, const std::atomic<bool>* cancel = nullptr,
                                 int* outSampled = nullptr) {
    if (outSampled) *outSampled = 0;
    if (bgr.empty() || textlineOriDir_.empty()) return -1.0;
    const std::wstring oriOnnx = widenUtf8(textlineOriDir_) + L"\\model.onnx";
    if (GetFileAttributesW(oriOnnx.c_str()) == INVALID_FILE_ATTRIBUTES) return -1.0;
    try {
      std::vector<double> sc;
      auto polys = detectOnly(bgr, &sc, cancel, /*keepDetLoaded=*/true);
      std::vector<cv::Mat> crops;
      crops.reserve(16);
      for (const auto& poly : polys) {
        if (poly.size() < 4) continue;
        const cv::Rect rc = cv::boundingRect(poly) & cv::Rect(0, 0, bgr.cols, bgr.rows);
        if (rc.width < 28 || rc.height < 10 || rc.width < rc.height * 2) continue;
        crops.push_back(bgr(rc).clone());
        if (crops.size() >= 14) break;
      }
      if (crops.size() < 3) return -1.0;
      if (!textlineOri_) {
        StageTimer oriLt("load_textline_ori");
        EngineOptions oriOpt = detOpt_;
        oriOpt.staticInputShape.clear();
        textlineOri_ = std::make_unique<TextlineOriModel>(textlineOriDir_, oriOpt);
      }
      auto preds = textlineOri_->classifyBatch(crops);
      int upside = 0;
      for (const auto& p : preds) {
        if (p.first == 180 && p.second >= 0.72) ++upside;
      }
      if (outSampled) *outSampled = static_cast<int>(preds.size());
      return preds.empty() ? -1.0 : static_cast<double>(upside) / static_cast<double>(preds.size());
    } catch (...) {
      if (cancel && cancel->load()) throw;
      return -1.0;
    }
  }

  // Recognizes pre-cropped BGR text patches directly (used by MinerU fill_blank_rec).
  std::vector<std::pair<std::string, double>> recognizeCrops(
      const std::vector<cv::Mat>& crops, const std::atomic<bool>* cancel = nullptr,
      bool deferRelease = false) {
    std::vector<std::pair<std::string, double>> out;
    if (crops.empty()) return out;
    preloadRec();
    std::vector<RecModel::Result> res = rec_->recognizeMany(crops, cancel);
    if (!reuseModels_ && !deferRelease) rec_.reset();
    out.reserve(res.size());
    for (size_t i = 0; i < res.size(); ++i) {
      std::string txt = std::move(res[i].text);
      double score = res[i].score;
      const bool slashCandidate =
          txt.empty() || txt == "/" || txt == "1" || txt == "l" ||
          txt == "L" || txt == "7" || txt == "|";
      if (slashCandidate && i < crops.size() &&
          isLoneSlashGlyph(crops[i], /*rejectWideTopBar=*/(txt == "7"))) {
        txt = "/";
        if (score < 0.85) score = 0.85;
      }
      out.emplace_back(std::move(txt), score);
    }
    return out;
  }

 private:
  // Geometric disambiguation for a lone thin '/' misread as '1'/'I'/'l'/'|':
  // requires a single tall straight diagonal stroke (bottom-left to top-right,
  // dx/dy in [-0.90, -0.28], tight linear fit, monotonic across top/mid/bot thirds).
  static bool isLoneSlashGlyph(const cv::Mat& uprightBgr, bool rejectWideTopBar = false) {
    if (uprightBgr.empty() || uprightBgr.rows < 8 || uprightBgr.cols < 4) return false;
    cv::Mat gray;
    if (uprightBgr.channels() == 3)
      cv::cvtColor(uprightBgr, gray, cv::COLOR_BGR2GRAY);
    else
      gray = uprightBgr;
    const int h = gray.rows, w = gray.cols;
    std::vector<uchar> samples;
    samples.reserve((size_t)(h * w));
    for (int y = 0; y < h; ++y) {
      const uchar* p = gray.ptr<uchar>(y);
      samples.insert(samples.end(), p, p + w);
    }
    if (samples.size() < 16) return false;
    const size_t i90 = (samples.size() * 90) / 100;
    std::nth_element(samples.begin(), samples.begin() + (std::ptrdiff_t)i90, samples.end());
    const int bg = (int)samples[i90];
    if (bg < 160) return false;

    cv::Mat bin = cv::Mat::zeros(h, w, CV_8U);
    for (int y = 0; y < h; ++y) {
      const uchar* gp = gray.ptr<uchar>(y);
      uchar* bp = bin.ptr<uchar>(y);
      for (int x = 0; x < w; ++x) {
        if (bg - (int)gp[x] >= 28) bp[x] = 255;
      }
    }
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(bin, labels, stats, centroids, 8, CV_32S);
    int bestIdx = -1, bestArea = 0, totalInk = 0;
    for (int i = 1; i < n; ++i) {
      const int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
      const int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
      const int area = stats.at<int>(i, cv::CC_STAT_AREA);
      // Skip thin horizontal/vertical cell border lines, but keep a tight diagonal '/'
      // whose height spans most of a tight detection box.
      const bool isHorizBorder = (bw >= (int)(w * 0.75) && bh <= std::max(4, h / 8));
      const bool isVertBorder = (bh >= (int)(h * 0.85) && bw <= std::max(3, w / 10));
      if (isHorizBorder || isVertBorder) continue;
      totalInk += area;
      if (area > bestArea) {
        bestArea = area;
        bestIdx = i;
      }
    }
    if (bestIdx < 0 || bestArea < 8 || bestArea < (int)(totalInk * 0.85)) return false;

    const int bx = stats.at<int>(bestIdx, cv::CC_STAT_LEFT);
    const int by = stats.at<int>(bestIdx, cv::CC_STAT_TOP);
    const int bw = stats.at<int>(bestIdx, cv::CC_STAT_WIDTH);
    const int bh = stats.at<int>(bestIdx, cv::CC_STAT_HEIGHT);
    if (bh < 8 || bw < 4 || (double)bh < (double)bw * 1.35) return false;

    if (rejectWideTopBar) {
      // Disambiguate '/' misread as '7' from a real '7' with a wide top horizontal bar.
      const int topEnd = by + std::max(2, bh / 4);
      const int maxTopSpan = std::max(4, (int)std::lround((double)bw * 0.65));
      for (int y = by; y < topEnd; ++y) {
        const int* lp = labels.ptr<int>(y);
        int rowMinX = bx + bw, rowMaxX = bx - 1;
        for (int x = bx; x < bx + bw; ++x) {
          if (lp[x] == bestIdx) {
            rowMinX = std::min(rowMinX, x);
            rowMaxX = std::max(rowMaxX, x);
          }
        }
        if (rowMaxX >= rowMinX && (rowMaxX - rowMinX + 1) > maxTopSpan) return false;
      }
    }

    double sumX = 0.0, sumY = 0.0;
    int cnt = 0;
    for (int y = by; y < by + bh; ++y) {
      const int* lp = labels.ptr<int>(y);
      for (int x = bx; x < bx + bw; ++x) {
        if (lp[x] == bestIdx) {
          sumX += (double)x;
          sumY += (double)y;
          ++cnt;
        }
      }
    }
    if (cnt < 8) return false;
    const double xm = sumX / (double)cnt;
    const double ym = sumY / (double)cnt;
    double varY = 0.0, covXY = 0.0;
    const double t1 = (double)by + (double)bh / 3.0;
    const double t2 = (double)by + (double)bh * 2.0 / 3.0;
    double sxTop = 0.0, sxMid = 0.0, sxBot = 0.0;
    int cTop = 0, cMid = 0, cBot = 0;
    for (int y = by; y < by + bh; ++y) {
      const int* lp = labels.ptr<int>(y);
      const double dy = (double)y - ym;
      for (int x = bx; x < bx + bw; ++x) {
        if (lp[x] == bestIdx) {
          const double dx = (double)x - xm;
          varY += dy * dy;
          covXY += dx * dy;
          if ((double)y < t1) { sxTop += (double)x; ++cTop; }
          else if ((double)y <= t2) { sxMid += (double)x; ++cMid; }
          else { sxBot += (double)x; ++cBot; }
        }
      }
    }
    if (varY < 1e-6 || cTop == 0 || cMid == 0 || cBot == 0) return false;
    const double slope = covXY / varY;  // dx/dy: '/' leans top-right to bottom-left => negative
    if (slope > -0.28 || slope < -0.90) return false;

    double sse = 0.0;
    for (int y = by; y < by + bh; ++y) {
      const int* lp = labels.ptr<int>(y);
      const double predX = xm + slope * ((double)y - ym);
      for (int x = bx; x < bx + bw; ++x) {
        if (lp[x] == bestIdx) {
          const double err = (double)x - predX;
          sse += err * err;
        }
      }
    }
    const double rmse = std::sqrt(sse / (double)cnt);
    if (rmse > std::max(0.85, (double)bw * 0.14)) return false;

    const double xTop = sxTop / (double)cTop;
    const double xMid = sxMid / (double)cMid;
    const double xBot = sxBot / (double)cBot;
    return (xTop - xMid >= (double)bh * 0.08) && (xMid - xBot >= (double)bh * 0.08);
  }
  // DB detection resizes the long side to limitSideLen, so an extreme-aspect image
  // (e.g. an 11k-px scrolling screenshot) collapses to ~200 px wide and every glyph
  // disappears before detection. For such images detection runs on full-width bands;
  // each band's long side stays near the image width (0.8-0.9 scale), and the polygons
  // are translated back to full-image coordinates so every downstream stage is unchanged.
  static constexpr int kDetTileCoreHeight = 1024;  // rows owned by one band
  static constexpr int kDetTilePad = 256;          // context above/below the core

  // When DBNet downscales narrow multi-line wrapped CJK cells, inter-line gaps shrink below
  // inter-character gaps and DBNet groups glyphs into bogus vertical strips (h >= 1.5*w),
  // causing cropByQuad to rotate them 90 deg and scramble text column-by-column. Re-detecting
  // only those local vertical-box clusters at 1.5x resolution recovers clean horizontal lines
  // with near-zero cost and leaves genuine vertical text unchanged.
  void repairVerticalClusterPolys(const cv::Mat& img,
                                  std::vector<std::vector<cv::Point>>& polys,
                                  std::vector<double>* scores,
                                  const std::atomic<bool>* cancel) {
    const int n = (int)polys.size();
    if (n < 10 || img.empty()) return;

    std::vector<cv::Rect> bbs((size_t)n);
    std::vector<int> horizHeights;
    horizHeights.reserve((size_t)n);
    int horizCount = 0;
    for (int i = 0; i < n; ++i) {
      if (polys[(size_t)i].empty()) continue;
      bbs[(size_t)i] = cv::boundingRect(polys[(size_t)i]);
      if (bbs[(size_t)i].width >= bbs[(size_t)i].height) {
        ++horizCount;
        if (bbs[(size_t)i].height >= 6) horizHeights.push_back(bbs[(size_t)i].height);
      }
    }
    if (horizCount < 8 || horizHeights.size() < 8) return;
    std::nth_element(horizHeights.begin(),
                     horizHeights.begin() + (std::ptrdiff_t)(horizHeights.size() / 2),
                     horizHeights.end());
    const double medH = (double)horizHeights[horizHeights.size() / 2];
    if (medH < 6.0 || medH > 40.0) return;

    std::vector<int> vertIdx;
    for (int i = 0; i < n; ++i) {
      const cv::Rect& r = bbs[(size_t)i];
      if (r.width <= 0 || r.height <= 0) continue;
      if ((double)r.height >= (double)r.width * 1.45 &&
          (double)r.width <= medH * 2.2 &&
          (double)r.height >= medH * 1.4) {
        vertIdx.push_back(i);
      }
    }
    // Skip genuine vertical-text documents where vertical strips rival horizontal lines.
    if (vertIdx.empty() || horizCount < (int)vertIdx.size() * 2) return;

    const int gapX = std::max(36, (int)std::lround(medH * 2.5));
    const int gapY = std::max(16, (int)std::lround(medH * 1.2));
    const int nv = (int)vertIdx.size();
    std::vector<bool> vis((size_t)nv, false);

    struct VertCluster {
      cv::Rect innerRect;
      int vertCount = 0;
    };
    std::vector<VertCluster> clusters;

    for (int s = 0; s < nv; ++s) {
      if (vis[(size_t)s]) continue;

      std::vector<int> comp;
      std::vector<int> q = {s};
      vis[(size_t)s] = true;
      for (size_t qi = 0; qi < q.size(); ++qi) {
        const int u = q[qi];
        comp.push_back(vertIdx[(size_t)u]);
        const cv::Rect& ru = bbs[(size_t)vertIdx[(size_t)u]];
        for (int v = 0; v < nv; ++v) {
          if (vis[(size_t)v]) continue;
          const cv::Rect& rv = bbs[(size_t)vertIdx[(size_t)v]];
          const int dx = std::max({0, rv.x - (ru.x + ru.width), ru.x - (rv.x + rv.width)});
          const int dy = std::max({0, rv.y - (ru.y + ru.height), ru.y - (rv.y + rv.height)});
          if (dx <= gapX && dy <= gapY) {
            vis[(size_t)v] = true;
            q.push_back(v);
          }
        }
      }

      int minX = img.cols, minY = img.rows, maxX = 0, maxY = 0;
      for (int idx : comp) {
        const cv::Rect& r = bbs[(size_t)idx];
        minX = std::min(minX, r.x);
        minY = std::min(minY, r.y);
        maxX = std::max(maxX, r.x + r.width);
        maxY = std::max(maxY, r.y + r.height);
      }
      // Pull adjacent fragmented horizontal or merged-square boxes in the same narrow cell
      // into the repair ROI so innerRect spans the full cell width. Compare against the
      // original component bounds so adjacent pulls cannot chain-react into neighboring cells.
      const int origMinX = minX, origMinY = minY, origMaxX = maxX, origMaxY = maxY;
      const int nearPadX = std::max(24, (int)std::lround(medH * 2.0));
      const int nearPadY = std::max(12, (int)std::lround(medH * 1.0));
      for (int i = 0; i < n; ++i) {
        const cv::Rect& r = bbs[(size_t)i];
        if (r.width <= 0 || r.height <= 0) continue;
        if (r.width > std::max(140, (int)std::lround(medH * 12.0))) continue;
        if (r.height > std::max(120, (int)std::lround(medH * 6.0))) continue;
        const int dx = std::max({0, r.x - origMaxX, origMinX - (r.x + r.width)});
        const int dy = std::max({0, r.y - origMaxY, origMinY - (r.y + r.height)});
        if (dx <= nearPadX && dy <= nearPadY) {
          minX = std::min(minX, r.x);
          minY = std::min(minY, r.y);
          maxX = std::max(maxX, r.x + r.width);
          maxY = std::max(maxY, r.y + r.height);
        }
      }
      if (comp.size() < 2 && (double)(origMaxY - origMinY) < medH * 3.0) continue;

      const int innerPad = std::max(4, (int)std::lround(medH * 0.4));
      const int ix0 = std::max(0, minX - innerPad);
      const int iy0 = std::max(0, minY - innerPad);
      const int ix1 = std::min(img.cols, maxX + innerPad);
      const int iy1 = std::min(img.rows, maxY + innerPad);
      if (ix1 - ix0 < 8 || iy1 - iy0 < 8) continue;
      clusters.push_back({cv::Rect(ix0, iy0, ix1 - ix0, iy1 - iy0), (int)comp.size()});
    }
    if (clusters.empty()) return;

    // Merge any overlapping innerRects so every region is replaced at most once.
    bool mergedAny = true;
    while (mergedAny) {
      mergedAny = false;
      for (size_t i = 0; i < clusters.size() && !mergedAny; ++i) {
        for (size_t j = i + 1; j < clusters.size(); ++j) {
          if ((clusters[i].innerRect & clusters[j].innerRect).area() > 0) {
            clusters[i].innerRect |= clusters[j].innerRect;
            clusters[i].vertCount += clusters[j].vertCount;
            clusters.erase(clusters.begin() + (std::ptrdiff_t)j);
            mergedAny = true;
            break;
          }
        }
      }
    }

    // Pack disjoint clusters into wide landscape strips (<= 1040x380) so nearby narrow
    // columns on the same rows share a single upscaled DBNet pass with horizontal context.
    std::sort(clusters.begin(), clusters.end(), [](const VertCluster& a, const VertCluster& b) {
      return a.innerRect.y != b.innerRect.y ? a.innerRect.y < b.innerRect.y
                                            : a.innerRect.x < b.innerRect.x;
    });
    const int cropPadX = std::max(48, (int)std::lround(medH * 3.5));
    const int cropPadY = std::max(32, (int)std::lround(medH * 2.5));
    struct RepairStrip {
      cv::Rect span;
      std::vector<size_t> cids;
    };
    std::vector<RepairStrip> strips;
    for (size_t cid = 0; cid < clusters.size(); ++cid) {
      const cv::Rect& ir = clusters[cid].innerRect;
      bool packed = false;
      for (auto& st : strips) {
        const cv::Rect u = st.span | ir;
        if (u.width + 2 * cropPadX <= 1040 && u.height + 2 * cropPadY <= 400) {
          st.span = u;
          st.cids.push_back(cid);
          packed = true;
          break;
        }
      }
      if (!packed && strips.size() < 24) {
        strips.push_back({ir, {cid}});
      }
    }

    std::vector<bool> drop((size_t)n, false);
    std::vector<std::vector<cv::Point>> addedPolys;
    std::vector<double> addedScores;
    const int savedDetLimit = det_->config().limitSideLen;
    if (savedDetLimit < highResDetLimit_) det_->config().limitSideLen = highResDetLimit_;

    for (const auto& st : strips) {
      if (cancel && cancel->load()) {
        det_->config().limitSideLen = savedDetLimit;
        return;
      }
      const int cropY0 = std::max(0, st.span.y - cropPadY);
      const int cropY1 = std::min(img.rows, st.span.y + st.span.height + cropPadY);
      const int minWideW = std::min(img.cols, std::min(1040, std::max(960, (cropY1 - cropY0) * 2)));
      const int desiredW = std::min(img.cols, std::max(st.span.width + 2 * cropPadX, minWideW));
      const int spanCx = st.span.x + st.span.width / 2;
      const int cropX0 = std::clamp(spanCx - desiredW / 2, 0, std::max(0, img.cols - desiredW));
      const int cropX1 = std::min(img.cols, cropX0 + desiredW);
      const cv::Rect cropRect(cropX0, cropY0, cropX1 - cropX0, cropY1 - cropY0);
      if (cropRect.width < 16 || cropRect.height < 16) continue;

      // Isotropic upscaling (up to 2.0x) on wide landscape strips gives DBNet crisp
      // inter-line separation without distorting CJK glyph aspect ratios into vertical bars.
      const double detCap = (double)std::max(960, highResDetLimit_ - 32);
      const double scale =
          std::clamp(detCap / (double)std::max(cropRect.width, cropRect.height), 1.0, 2.0);
      cv::Mat upscaled;
      cv::resize(img(cropRect), upscaled,
                 cv::Size(std::max(1, (int)std::lround(cropRect.width * scale)),
                          std::max(1, (int)std::lround(cropRect.height * scale))),
                 0, 0, cv::INTER_CUBIC);

      std::vector<double> roiScores;
      std::vector<std::vector<cv::Point>> roiPolys = det_->run(upscaled, &roiScores);
      if (cancel && cancel->load()) {
        det_->config().limitSideLen = savedDetLimit;
        return;
      }

      // Map all polygons in this strip back to img coordinates once.
      std::vector<cv::Rect> roiBbs(roiPolys.size());
      for (size_t k = 0; k < roiPolys.size(); ++k) {
        auto& poly = roiPolys[k];
        if (poly.empty()) continue;
        for (auto& pt : poly) {
          pt.x = std::clamp(cropRect.x + (int)std::lround((double)pt.x / scale), 0, img.cols - 1);
          pt.y = std::clamp(cropRect.y + (int)std::lround((double)pt.y / scale), 0, img.rows - 1);
        }
        roiBbs[k] = cv::boundingRect(poly);
      }

      for (size_t cid : st.cids) {
        const cv::Rect& ir = clusters[cid].innerRect;
        std::vector<size_t> keptIdx;
        int newVerts = 0, newHoriz = 0;
        double newArea = 0.0;
        int newMinY = img.rows, newMaxY = 0;
        for (size_t k = 0; k < roiPolys.size(); ++k) {
          const cv::Rect& r = roiBbs[k];
          if (r.width <= 0 || r.height <= 0) continue;
          if (!ir.contains(cv::Point(r.x + r.width / 2, r.y + r.height / 2))) continue;
          if ((double)r.height >= (double)r.width * 1.45 && (double)r.height >= medH * 1.4)
            ++newVerts;
          else if (r.width >= r.height)
            ++newHoriz;
          newArea += (double)r.area();
          newMinY = std::min(newMinY, r.y);
          newMaxY = std::max(newMaxY, r.y + r.height);
          keptIdx.push_back(k);
        }
        double origArea = 0.0;
        int origSpanMinY = img.rows, origSpanMaxY = 0;
        for (int i = 0; i < n; ++i) {
          if (drop[(size_t)i]) continue;
          const cv::Rect& r = bbs[(size_t)i];
          if (r.width <= 0 || r.height <= 0) continue;
          if (!ir.contains(cv::Point(r.x + r.width / 2, r.y + r.height / 2))) continue;
          origArea += (double)r.area();
          origSpanMinY = std::min(origSpanMinY, r.y);
          origSpanMaxY = std::max(origSpanMaxY, r.y + r.height);
        }
        const int origSpanY = std::max(0, origSpanMaxY - origSpanMinY);
        const int newSpanY = std::max(0, newMaxY - newMinY);
        const bool preservesCoverage =
            (origArea <= 0.0 || newArea >= origArea * 0.55) &&
            (origSpanY <= 0 || newSpanY >= (int)std::lround(origSpanY * 0.65));
        if (newHoriz > 0 && newVerts < clusters[cid].vertCount && preservesCoverage) {
          for (int i = 0; i < n; ++i) {
            if (drop[(size_t)i]) continue;
            const cv::Rect& r = bbs[(size_t)i];
            if (ir.contains(cv::Point(r.x + r.width / 2, r.y + r.height / 2))) {
              drop[(size_t)i] = true;
              continue;
            }
            // Also drop any original box whose span significantly overlaps a newly accepted
            // replacement line so wide repaired lines can never duplicate adjacent text.
            const double rArea = (double)r.area();
            if (rArea <= 0.0) continue;
            for (size_t k : keptIdx) {
              const cv::Rect& nr = roiBbs[k];
              const cv::Rect inter = r & nr;
              if (inter.area() <= 0) continue;
              const double minArea = std::min(rArea, (double)nr.area());
              const int minH = std::min(r.height, nr.height);
              if (minArea > 0.0 && minH > 0 &&
                  (double)inter.area() >= minArea * 0.45 &&
                  (double)inter.height >= (double)minH * 0.50) {
                drop[(size_t)i] = true;
                break;
              }
            }
          }
          for (size_t k : keptIdx) {
            addedPolys.push_back(std::move(roiPolys[k]));
            addedScores.push_back(k < roiScores.size() ? roiScores[k] : 1.0);
          }
        }
      }
    }
    det_->config().limitSideLen = savedDetLimit;

    if (addedPolys.empty()) return;
    std::vector<std::vector<cv::Point>> merged;
    merged.reserve((size_t)n + addedPolys.size());
    std::vector<double> mergedScores;
    if (scores) mergedScores.reserve((size_t)n + addedPolys.size());
    for (int i = 0; i < n; ++i) {
      if (drop[(size_t)i]) continue;
      merged.push_back(std::move(polys[(size_t)i]));
      if (scores && (size_t)i < scores->size()) mergedScores.push_back((*scores)[(size_t)i]);
    }
    for (size_t k = 0; k < addedPolys.size(); ++k) {
      merged.push_back(std::move(addedPolys[k]));
      if (scores) mergedScores.push_back(addedScores[k]);
    }
    polys = std::move(merged);
    if (scores) *scores = std::move(mergedScores);
  }

  // Splits 2-4 line horizontal text blocks that DBNet occasionally merges vertically into a
  // single tall polygon (common in narrow multi-line table cells and dense paragraphs).
  // Uses horizontal ink projection with strict body-height and clean-valley guards so large
  // single-line titles/headers are never split.
  static void splitMergedMultilinePolys(const cv::Mat& img,
                                        std::vector<std::vector<cv::Point>>& polys,
                                        std::vector<double>* scores) {
    const int n = (int)polys.size();
    if (n < 8 || img.empty()) return;

    std::vector<cv::Rect> bbs((size_t)n);
    std::vector<int> horizHeights;
    horizHeights.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
      if (polys[(size_t)i].empty()) continue;
      bbs[(size_t)i] = cv::boundingRect(polys[(size_t)i]) & cv::Rect(0, 0, img.cols, img.rows);
      if (bbs[(size_t)i].width >= bbs[(size_t)i].height && bbs[(size_t)i].height >= 6) {
        horizHeights.push_back(bbs[(size_t)i].height);
      }
    }
    if (horizHeights.size() < 8) return;
    std::nth_element(horizHeights.begin(),
                     horizHeights.begin() + (std::ptrdiff_t)(horizHeights.size() / 2),
                     horizHeights.end());
    const double medH = (double)horizHeights[horizHeights.size() / 2];
    if (medH < 8.0 || medH > 40.0) return;

    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    std::vector<std::vector<cv::Point>> outPolys;
    std::vector<double> outScores;
    outPolys.reserve((size_t)n + 16);
    if (scores) outScores.reserve((size_t)n + 16);

    for (int i = 0; i < n; ++i) {
      const cv::Rect& bb = bbs[(size_t)i];
      const double sc = (scores && (size_t)i < scores->size()) ? (*scores)[(size_t)i] : 1.0;
      const bool candidate = bb.width >= 16 &&
                             (double)bb.height >= medH * 1.65 &&
                             (double)bb.height <= medH * 5.5 &&
                             (double)bb.width >= (double)bb.height * 0.70;
      if (!candidate) {
        outPolys.push_back(std::move(polys[(size_t)i]));
        if (scores) outScores.push_back(sc);
        continue;
      }

      const cv::Mat patch = gray(bb);
      double minV = 0.0, maxV = 0.0;
      cv::minMaxLoc(patch, &minV, &maxV);
      if (maxV - minV < 45.0) {
        outPolys.push_back(std::move(polys[(size_t)i]));
        if (scores) outScores.push_back(sc);
        continue;
      }

      // Support both dark ink on light/shaded fill and light ink on dark header fills.
      const double meanV = cv::mean(patch)[0];
      const double midV = (minV + maxV) * 0.5;
      const bool darkInk = meanV >= midV;
      const int inkThresh = darkInk ? (int)std::lround(midV + (maxV - midV) * 0.25)
                                    : (int)std::lround(midV - (midV - minV) * 0.25);

      // Ignore continuous vertical gridline columns (>= 85% of box height, plus
      // immediate anti-aliased neighbors >= 70%) so table borders inside a cell
      // polygon do not mask clean horizontal valleys between text lines.
      std::vector<int> colInk((size_t)bb.width, 0);
      for (int y = 0; y < bb.height; ++y) {
        const uchar* p = patch.ptr<uchar>(y);
        for (int x = 0; x < bb.width; ++x) {
          const bool isInk = darkInk ? ((int)p[x] < inkThresh) : ((int)p[x] > inkThresh);
          if (isInk) ++colInk[(size_t)x];
        }
      }
      const int vLineStrong = std::max(1, (bb.height * 85) / 100);
      const int vLineAdj = std::max(1, (bb.height * 70) / 100);
      std::vector<char> ignoreCol((size_t)bb.width, 0);
      for (int x = 0; x < bb.width; ++x) {
        if (colInk[(size_t)x] >= vLineStrong) {
          ignoreCol[(size_t)x] = 1;
          if (x > 0 && colInk[(size_t)(x - 1)] >= vLineAdj) ignoreCol[(size_t)(x - 1)] = 1;
          if (x + 1 < bb.width && colInk[(size_t)(x + 1)] >= vLineAdj)
            ignoreCol[(size_t)(x + 1)] = 1;
        }
      }

      std::vector<int> rowInk((size_t)bb.height, 0);
      std::vector<int> rowMinX((size_t)bb.height, bb.width);
      std::vector<int> rowMaxX((size_t)bb.height, -1);
      for (int y = 0; y < bb.height; ++y) {
        const uchar* p = patch.ptr<uchar>(y);
        int cnt = 0, xLo = bb.width, xHi = -1;
        for (int x = 0; x < bb.width; ++x) {
          if (ignoreCol[(size_t)x]) continue;
          const bool isInk = darkInk ? ((int)p[x] < inkThresh) : ((int)p[x] > inkThresh);
          if (isInk) {
            ++cnt;
            if (x < xLo) xLo = x;
            if (x > xHi) xHi = x;
          }
        }
        rowInk[(size_t)y] = cnt;
        rowMinX[(size_t)y] = xLo;
        rowMaxX[(size_t)y] = xHi;
      }

      // Extract contiguous ink bands separated by clean valleys (<= 1 ink px).
      struct Band { int y0, y1, x0, x1, peak; };
      std::vector<Band> bands;
      int y = 0;
      while (y < bb.height) {
        while (y < bb.height && rowInk[(size_t)y] <= 1) ++y;
        if (y >= bb.height) break;
        const int y0 = y;
        int peak = 0, x0 = bb.width, x1 = -1;
        while (y < bb.height && rowInk[(size_t)y] > 1) {
          peak = std::max(peak, rowInk[(size_t)y]);
          x0 = std::min(x0, rowMinX[(size_t)y]);
          x1 = std::max(x1, rowMaxX[(size_t)y]);
          ++y;
        }
        const int y1 = y - 1;
        if (y1 - y0 + 1 >= 5 && peak >= 3 && x1 >= x0) {
          bands.push_back({y0, y1, x0, x1, peak});
        }
      }

      // Require >= 2 bands separated by >= 2-row valleys, each consistent with body text height.
      bool validSplit = bands.size() >= 2;
      if (validSplit) {
        for (size_t k = 0; k < bands.size(); ++k) {
          const int bh = bands[k].y1 - bands[k].y0 + 1;
          if ((double)bh > medH * 1.35 || bands[k].x1 - bands[k].x0 + 1 < 5) {
            validSplit = false;
            break;
          }
          if (k > 0) {
            const int gap = bands[k].y0 - bands[k - 1].y1 - 1;
            if (gap < 2 || (double)gap > medH * 0.85) {
              validSplit = false;
              break;
            }
          }
        }
      }

      if (!validSplit) {
        outPolys.push_back(std::move(polys[(size_t)i]));
        if (scores) outScores.push_back(sc);
        continue;
      }

      const int padX = std::clamp((int)std::lround(medH * 0.25), 3, 6);
      for (size_t k = 0; k < bands.size(); ++k) {
        const int prevBot = k > 0 ? bands[k - 1].y1 : -100;
        const int nextTop = (k + 1 < bands.size()) ? bands[k + 1].y0 : bb.height + 100;
        const int padTop = std::min(3, std::max(1, (bands[k].y0 - prevBot) / 2));
        const int padBot = std::min(3, std::max(1, (nextTop - bands[k].y1) / 2));
        const int sx0 = std::max(0, bb.x + bands[k].x0 - padX);
        const int sx1 = std::min(img.cols - 1, bb.x + bands[k].x1 + padX);
        const int sy0 = std::max(0, bb.y + bands[k].y0 - padTop);
        const int sy1 = std::min(img.rows - 1, bb.y + bands[k].y1 + padBot);
        if (sx1 <= sx0 || sy1 <= sy0) continue;
        const cv::Rect subRect(sx0, sy0, sx1 - sx0, sy1 - sy0);
        // Skip if a standalone single-line sibling polygon already covers this line
        // (avoids duplicating a bottom line like '干部' that DBNet also detected separately).
        bool dupSibling = false;
        for (int j = 0; j < n; ++j) {
          if (j == i) continue;
          const cv::Rect& ob = bbs[(size_t)j];
          if (ob.area() <= 0 || (double)ob.height > medH * 1.45) continue;
          const cv::Rect inter = subRect & ob;
          if (inter.area() <= 0) continue;
          const double minArea = (double)std::min(subRect.area(), ob.area());
          const int minH = std::min(subRect.height, ob.height);
          if ((double)inter.area() >= minArea * 0.55 &&
              (double)inter.height >= (double)minH * 0.60) {
            dupSibling = true;
            break;
          }
        }
        if (dupSibling) continue;
        outPolys.push_back(
            {cv::Point(sx0, sy0), cv::Point(sx1, sy0), cv::Point(sx1, sy1), cv::Point(sx0, sy1)});
        if (scores) outScores.push_back(sc);
      }
    }

    polys = std::move(outPolys);
    if (scores) *scores = std::move(outScores);
  }

  // True when a large 2D image (e.g. a dense A3 PDF table rendered at 3500-5000 px) was
  // shrunk so aggressively by single-pass DBNet that glyphs fell below DBNet's ~14 px
  // reliable-detection floor. Ordinary screenshots and standard A4 scans keep medHDet >= 18
  // and bypass 2D tiling with zero overhead or Golden drift.
  static bool needsDense2dTiling(const cv::Mat& bgr,
                                 const std::vector<std::vector<cv::Point>>& coarsePolys,
                                 int detLimit) {
    if (bgr.empty() || isExtremeTall(bgr.rows, bgr.cols)) return false;
    const int longSide = std::max(bgr.rows, bgr.cols);
    const int shortSide = std::min(bgr.rows, bgr.cols);
    const bool largeFormat = (longSide >= 2200 && shortSide >= 1200);
    // Wide dense desktop screenshots (1400..1600px wide) still use detLimit=960, which
    // crushes small table fonts (<=13px in det space) and drops single digits / colored cells.
    const bool wideDenseScreen =
        (detLimit <= 960 && longSide >= 1400 && shortSide >= 300 && bgr.cols > bgr.rows);
    if (!largeFormat && !wideDenseScreen) return false;
    const double detScale = std::min(1.0, (double)detLimit / (double)longSide);
    if (detScale >= 0.70) return false;

    std::vector<int> heights;
    heights.reserve(coarsePolys.size());
    for (const auto& poly : coarsePolys) {
      if (poly.empty()) continue;
      const cv::Rect bb = cv::boundingRect(poly);
      if (bb.height >= 4 && bb.width >= bb.height) {
        heights.push_back(bb.height);
      }
    }
    if (heights.size() < 12) {
      // Very dense/tiny text on a huge page can be missed almost completely in one pass.
      return longSide >= 3000 && shortSide >= 1800;
    }
    std::nth_element(heights.begin(),
                     heights.begin() + (std::ptrdiff_t)(heights.size() / 2),
                     heights.end());
    const double medH = (double)heights[heights.size() / 2];
    const double medHDet = medH * detScale;
    const double maxMedHDet = largeFormat ? 12.0 : 13.0;
    return medHDet <= maxMedHDet;
  }

  // Runs DBNet on an overlapping 2D grid of tiles so dense large-format tables (such as
  // A3 PDFs) are detected near native pixel resolution, equivalent to zooming in and
  // capturing overlapping regions, then stitching boxes cleanly back to full-page space.
  // Any non-overlapping boxes from `coarsePolys` are preserved so tiling never loses
  // isolated short cells that the full-page pass already detected.
  std::vector<std::vector<cv::Point>> detectTextPolysTiled2d(
      const cv::Mat& bgr, const std::vector<std::vector<cv::Point>>& coarsePolys,
      const std::atomic<bool>* cancel, const PolyRefiner& refinePolys,
      std::vector<double>* scores) {
    const int W = bgr.cols;
    const int H = bgr.rows;
    constexpr int kTargetCore = 1400;
    constexpr int kPad = 192;
    int gridCols = std::clamp((W + kTargetCore - 1) / kTargetCore, 1, 8);
    int gridRows = std::clamp((H + kTargetCore - 1) / kTargetCore, 1, 8);
    if (gridCols == 1 && gridRows == 1) {
      if (W >= H) gridCols = 2;
      else gridRows = 2;
    }

    const int savedLimit = det_->config().limitSideLen;
    det_->config().limitSideLen = std::max(savedLimit, 1440);
    const bool useStaticGpuDet = (gridCols * gridRows) >= 4;

    std::vector<std::vector<cv::Point>> out;
    std::vector<cv::Rect> outBbs;
    std::vector<double> outScores;
    if (scores) scores->clear();

    for (int gy = 0; gy < gridRows; ++gy) {
      const int coreY0 = (gy * H) / gridRows;
      const int coreY1 = ((gy + 1) * H) / gridRows;
      const int tileY0 = std::max(0, coreY0 - kPad);
      const int tileY1 = std::min(H, coreY1 + kPad);
      for (int gx = 0; gx < gridCols; ++gx) {
        if (cancel && cancel->load()) {
          det_->config().limitSideLen = savedLimit;
          return {};
        }
        const int coreX0 = (gx * W) / gridCols;
        const int coreX1 = ((gx + 1) * W) / gridCols;
        const int tileX0 = std::max(0, coreX0 - kPad);
        const int tileX1 = std::min(W, coreX1 + kPad);
        const cv::Mat tile = bgr(cv::Rect(tileX0, tileY0, tileX1 - tileX0, tileY1 - tileY0)).clone();

        std::vector<double> tileScores;
        std::vector<std::vector<cv::Point>> tp = det_->run(tile, &tileScores, useStaticGpuDet);
        if (cancel && cancel->load()) {
          det_->config().limitSideLen = savedLimit;
          return {};
        }
        repairVerticalClusterPolys(tile, tp, &tileScores, cancel);
        if (cancel && cancel->load()) {
          det_->config().limitSideLen = savedLimit;
          return {};
        }
        splitMergedMultilinePolys(tile, tp, &tileScores);

        for (size_t k = 0; k < tp.size(); ++k) {
          auto& poly = tp[k];
          if (poly.empty()) continue;
          int xMin = poly[0].x, xMax = poly[0].x;
          int yMin = poly[0].y, yMax = poly[0].y;
          for (const auto& p : poly) {
            xMin = std::min(xMin, p.x);
            xMax = std::max(xMax, p.x);
            yMin = std::min(yMin, p.y);
            yMax = std::max(yMax, p.y);
          }
          const double cx = (double)tileX0 + (xMin + xMax) * 0.5;
          const double cy = (double)tileY0 + (yMin + yMax) * 0.5;
          if (cx < (double)coreX0 || cx >= (double)coreX1 ||
              cy < (double)coreY0 || cy >= (double)coreY1) {
            continue;
          }
          for (auto& p : poly) {
            p.x += tileX0;
            p.y += tileY0;
          }
          const cv::Rect fullBb = cv::boundingRect(poly);
          bool dup = false;
          const bool nearLeftSeam = (coreX0 > 0 && cx - (double)coreX0 <= 48.0);
          const bool nearTopSeam = (coreY0 > 0 && cy - (double)coreY0 <= 48.0);
          if ((nearLeftSeam || nearTopSeam) && fullBb.area() > 0) {
            for (size_t oi = outBbs.size(); oi > 0; --oi) {
              const cv::Rect& prev = outBbs[oi - 1];
              if (prev.x + prev.width < fullBb.x || fullBb.x + fullBb.width < prev.x ||
                  prev.y + prev.height < fullBb.y || fullBb.y + fullBb.height < prev.y) {
                continue;
              }
              const cv::Rect inter = fullBb & prev;
              if (inter.area() <= 0) continue;
              const double minArea = (double)std::min(fullBb.area(), prev.area());
              const int minH = std::min(fullBb.height, prev.height);
              const int minW = std::min(fullBb.width, prev.width);
              if (minArea > 0.0 && minH > 0 && minW > 0 &&
                  (double)inter.area() >= minArea * 0.45 &&
                  (double)inter.height >= (double)minH * 0.50 &&
                  (double)inter.width >= (double)minW * 0.45) {
                dup = true;
                break;
              }
            }
          }
          if (dup) continue;
          outBbs.push_back(fullBb);
          out.push_back(std::move(poly));
          outScores.push_back(k < tileScores.size() ? tileScores[k] : 1.0);
        }
      }
    }

    // Preserve any isolated short-cell box that coarse full-page DBNet found but the
    // tiled pass missed (strictly non-overlapping with all tiled boxes).
    for (const auto& cpoly : coarsePolys) {
      if (cpoly.empty()) continue;
      const cv::Rect cbb = cv::boundingRect(cpoly);
      if (cbb.area() <= 0) continue;
      bool covered = false;
      for (const auto& tbb : outBbs) {
        if (tbb.x + tbb.width < cbb.x || cbb.x + cbb.width < tbb.x ||
            tbb.y + tbb.height < cbb.y || cbb.y + cbb.height < tbb.y) {
          continue;
        }
        const cv::Rect inter = cbb & tbb;
        if (inter.area() <= 0) continue;
        const double minArea = (double)std::min(cbb.area(), tbb.area());
        if (minArea > 0.0 && (double)inter.area() >= minArea * 0.20) {
          covered = true;
          break;
        }
      }
      if (!covered) {
        outBbs.push_back(cbb);
        out.push_back(cpoly);
        outScores.push_back(0.8);
      }
    }

    det_->config().limitSideLen = savedLimit;
    if (scores) *scores = std::move(outScores);
    if (refinePolys) out = refinePolys(bgr, out);
    return out;
  }

  // Returns DB polygons in full-image coordinates. `refinePolys` runs on the image the
  // polygons were detected on, before the band offset is added.
  std::vector<std::vector<cv::Point>> detectTextPolys(
      const cv::Mat& bgr, const std::atomic<bool>* cancel,
      const PolyRefiner& refinePolys, std::vector<double>* scores,
      bool enable2dTiling = false, bool force2dTiling = false) {
    if (!isExtremeTall(bgr.rows, bgr.cols)) {
      std::vector<std::vector<cv::Point>> out = det_->run(bgr, scores);
      if (cancel && cancel->load()) return {};
      const bool shouldTile =
          (force2dTiling && std::max(bgr.rows, bgr.cols) > 1440) ||
          (enable2dTiling && needsDense2dTiling(bgr, out, det_->config().limitSideLen));
      if (shouldTile) {
        return detectTextPolysTiled2d(bgr, out, cancel, refinePolys, scores);
      }
      if (cancel && cancel->load()) return {};
      if (refinePolys) out = refinePolys(bgr, out);
      return out;
    }
    const int H = bgr.rows;
    // splitPolygonsAtGridRules returns early when the image's long side is <= 1600, so
    // narrow tall images keep the old whole-image refine to preserve behavior.
    const bool refinePerBand = bgr.cols > 1600;
    // Upscale narrow/medium-width tall scrolling screenshots by 1.5x per tiled band so
    // tiny (~12-14px) CJK lines reach DBNet's native ~20px sweet spot without merging or
    // fragmenting into vertical columns.
    const bool upscaleBands = bgr.cols <= 1800;
    const double bandScale = upscaleBands ? 1.5 : 1.0;
    const int coreStep = upscaleBands ? 768 : kDetTileCoreHeight;
    const int padStep = upscaleBands ? 192 : kDetTilePad;
    const int savedBandLimit = det_->config().limitSideLen;
    const int tileLimit = std::max(savedBandLimit, upscaleBands ? 2560 : 1664);
    det_->config().limitSideLen = tileLimit;
    const int numBands = (H + coreStep - 1) / coreStep;
    const bool useStaticGpuDet = numBands >= 4;
    const int W = bgr.cols;
    // Precompute per-row ink density and longest horizontal rule run so band seams snap
    // onto horizontal table borders (or clean inter-line whitespace valleys) instead of
    // slicing blindly through multi-line cells and text lines at fixed 768-px multiples.
    cv::Mat fullGray;
    cv::cvtColor(bgr, fullGray, cv::COLOR_BGR2GRAY);
    std::vector<int> rowDark(static_cast<size_t>(H), 0);
    std::vector<int> rowMaxRun(static_cast<size_t>(H), 0);
    const int xIn0 = W / 20;
    const int xIn1 = std::max(xIn0 + 1, W - xIn0);
    for (int y = 0; y < H; ++y) {
      const uchar* gp = fullGray.ptr<uchar>(y);
      int darkCnt = 0;
      for (int x = xIn0; x < xIn1; ++x) {
        if (gp[x] < 205) ++darkCnt;
      }
      rowDark[static_cast<size_t>(y)] = darkCnt;
      int curRun = 0, maxRun = 0, gap = 0;
      for (int x = 0; x < W; ++x) {
        if (gp[x] < 215) {
          curRun += 1 + gap;
          gap = 0;
          if (curRun > maxRun) maxRun = curRun;
        } else if (curRun > 0 && gap == 0) {
          gap = 1;
        } else {
          curRun = 0;
          gap = 0;
        }
      }
      rowMaxRun[static_cast<size_t>(y)] = maxRun;
    }
    fullGray.release();

    std::vector<std::vector<cv::Point>> out;
    std::vector<cv::Rect> outBbs;
    for (int coreTop = 0, coreBot = 0; coreTop < H; coreTop = coreBot) {
      if (cancel && cancel->load()) {
        det_->config().limitSideLen = savedBandLimit;
        return {};
      }
      if (H - coreTop <= coreStep + coreStep / 3) {
        coreBot = H;
      } else {
        const int targetBot = coreTop + coreStep;
        const int rLo = std::max(coreTop + coreStep / 2, targetBot - 240);
        const int rHi = std::min(H - 128, targetBot + 240);
        int bestRuleY = -1;
        int bestRuleDist = H;
        for (int y = rLo; y <= rHi; ++y) {
          if (rowMaxRun[static_cast<size_t>(y)] >= (W * 2) / 5) {
            const int d = std::abs(y - targetBot);
            if (d < bestRuleDist) {
              bestRuleDist = d;
              bestRuleY = y;
            }
          }
        }
        if (bestRuleY >= 0) {
          coreBot = bestRuleY;
        } else {
          const int vLo = std::max(coreTop + coreStep / 2, targetBot - 160);
          const int vHi = std::min(H - 128, targetBot + 160);
          int bestValleyY = std::min(H, targetBot);
          int64_t bestValleyCost = std::numeric_limits<int64_t>::max();
          for (int y = vLo; y <= vHi; ++y) {
            const int inkScore = 2 * rowDark[static_cast<size_t>(y)] +
                                 rowDark[static_cast<size_t>(std::max(0, y - 1))] +
                                 rowDark[static_cast<size_t>(std::min(H - 1, y + 1))];
            const int64_t cost = (static_cast<int64_t>(inkScore) << 12) + std::abs(y - targetBot);
            if (cost < bestValleyCost) {
              bestValleyCost = cost;
              bestValleyY = y;
            }
          }
          coreBot = bestValleyY;
        }
        if (coreBot <= coreTop) coreBot = std::min(H, coreTop + coreStep);
      }
      const int bandTop = std::max(0, coreTop - padStep);
      const int bandBot = std::min(H, coreBot + padStep);
      const cv::Mat band = bgr.rowRange(bandTop, bandBot);
      std::vector<double> bandScores;
      std::vector<std::vector<cv::Point>> bp;
      if (upscaleBands) {
        cv::Mat bandUp;
        cv::resize(band, bandUp,
                   cv::Size(std::max(1, (int)std::lround(band.cols * bandScale)),
                            std::max(1, (int)std::lround(band.rows * bandScale))),
                   0, 0, cv::INTER_CUBIC);
        bp = det_->run(bandUp, &bandScores, useStaticGpuDet);
        cv::Mat bandGray;
        cv::cvtColor(band, bandGray, cv::COLOR_BGR2GRAY);
        std::vector<std::vector<cv::Point>> filtered;
        std::vector<double> filteredScores;
        filtered.reserve(bp.size());
        filteredScores.reserve(bp.size());
        for (size_t k = 0; k < bp.size(); ++k) {
          auto& poly = bp[k];
          if (poly.empty()) continue;
          for (auto& p : poly) {
            p.x = std::clamp((int)std::lround((double)p.x / bandScale), 0, band.cols - 1);
            p.y = std::clamp((int)std::lround((double)p.y / bandScale), 0, band.rows - 1);
          }
          const cv::Rect bb = cv::boundingRect(poly) & cv::Rect(0, 0, band.cols, band.rows);
          if (bb.width < 8 || bb.height < 9) continue;
          double minV = 0.0, maxV = 0.0;
          cv::minMaxLoc(bandGray(bb), &minV, &maxV);
          if (maxV - minV < 28.0) continue;
          filtered.push_back(std::move(poly));
          filteredScores.push_back(k < bandScores.size() ? bandScores[k] : 1.0);
        }
        bp = std::move(filtered);
        bandScores = std::move(filteredScores);
      } else {
        bp = det_->run(band, &bandScores, useStaticGpuDet);
      }
      repairVerticalClusterPolys(band, bp, &bandScores, cancel);
      if (cancel && cancel->load()) {
        det_->config().limitSideLen = savedBandLimit;
        return {};
      }
      splitMergedMultilinePolys(band, bp, &bandScores);
      if (refinePerBand && refinePolys) bp = refinePolys(band, bp);
      for (auto& poly : bp) {
        if (poly.empty()) continue;
        int yMin = poly[0].y, yMax = poly[0].y;
        for (const auto& p : poly) {
          yMin = std::min(yMin, p.y);
          yMax = std::max(yMax, p.y);
        }
        // Core intervals partition [0,H), so a centre-in-core test assigns every text
        // line to exactly one band and drops duplicate detections from the padded seams.
        const double cy = (double)bandTop + (yMin + yMax) * 0.5;
        if (cy >= (double)coreBot) continue;
        const bool upperSeamCandidate =
            (coreTop > 0 && cy < (double)coreTop && cy >= (double)coreTop - 32.0);
        if (cy < (double)coreTop && !upperSeamCandidate) continue;
        for (auto& p : poly) p.y += bandTop;
        cv::Rect fullBb = cv::boundingRect(poly);
        if (upperSeamCandidate) {
          // Rescue a split upper-seam line only if the previous band failed to emit any
          // box covering it (e.g. when band k-1 merged two lines across coreBot and dropped
          // both because the merged center exceeded coreBot).
          bool coveredByPrev = false;
          for (size_t oi = outBbs.size(); oi > 0; --oi) {
            const cv::Rect& prev = outBbs[oi - 1];
            if (prev.y + prev.height < coreTop - 56) continue;
            const cv::Rect inter = fullBb & prev;
            if (inter.area() <= 0) continue;
            const double minArea = (double)std::min(fullBb.area(), prev.area());
            const int minH = std::min(fullBb.height, prev.height);
            const int minW = std::min(fullBb.width, prev.width);
            if (minArea > 0.0 && minH > 0 && minW > 0 &&
                ((double)inter.area() >= minArea * 0.25 ||
                 ((double)inter.height >= (double)minH * 0.45 &&
                  (double)inter.width >= (double)minW * 0.30))) {
              coveredByPrev = true;
              break;
            }
          }
          if (coveredByPrev) continue;
        }
        // Guard against 1-px vertical jitter right on a coreTop seam causing the same line
        // to fall into both band k-1 and band k, while trimming unsplit 2-line seam boxes
        // instead of discarding their uncovered lower line.
        bool dup = false;
        if (!upperSeamCandidate && coreTop > 0 && fullBb.y <= coreTop + 28 && fullBb.area() > 0) {
          for (size_t oi = outBbs.size(); oi > 0; --oi) {
            const cv::Rect& prev = outBbs[oi - 1];
            if (prev.y + prev.height < coreTop - 48) continue;
            const cv::Rect inter = fullBb & prev;
            if (inter.area() <= 0) continue;
            const double minArea = (double)std::min(fullBb.area(), prev.area());
            const int minH = std::min(fullBb.height, prev.height);
            const int minW = std::min(fullBb.width, prev.width);
            if (minArea > 0.0 && minH > 0 &&
                (double)inter.area() >= minArea * 0.50 &&
                (double)inter.height >= (double)minH * 0.55) {
              const int uncoveredBot = (fullBb.y + fullBb.height) - (prev.y + prev.height);
              if (minW > 0 && (double)inter.width >= (double)minW * 0.50 &&
                  fullBb.height > (int)std::lround((double)prev.height * 1.55) &&
                  uncoveredBot >= 12 && prev.y <= fullBb.y + prev.height / 2) {
                const int newTopY = prev.y + prev.height;
                for (auto& p : poly) {
                  if (p.y < newTopY) p.y = newTopY;
                }
                fullBb = cv::boundingRect(poly);
                if (fullBb.height < 10 || fullBb.width < 8) {
                  dup = true;
                  break;
                }
                continue;
              }
              dup = true;
              break;
            }
          }
        }
        if (dup) continue;
        outBbs.push_back(fullBb);
        out.push_back(std::move(poly));
      }
    }
    det_->config().limitSideLen = savedBandLimit;
    if (!refinePerBand && refinePolys) out = refinePolys(bgr, out);
    return out;
  }

  std::string detDir_;
  std::string recDir_;
  bool reuseModels_ = false;
  EngineOptions detOpt_;
  EngineOptions recOpt_;
  int recWorkers_ = 0;
  int highResDetLimit_ = 1440;
  bool refine_ = false;
  std::unique_ptr<DetModel> det_;
  std::unique_ptr<RecModel> rec_;
  std::string highAccRecDir_;
  std::unique_ptr<RecModel> highAccRec_;
  std::string textlineOriDir_;
  std::unique_ptr<TextlineOriModel> textlineOri_;
};

// ---------------------------------------------------------------------------
// Table post-processing (mirrors table_recognition_post_processing_v2.py)
// ---------------------------------------------------------------------------
struct CellBox {
  double x1, y1, x2, y2;
};

inline double computeInter(const CellBox& a, const CellBox& b) {
  double xl = std::max(a.x1, b.x1);
  double yt = std::max(a.y1, b.y1);
  double xr = std::min(a.x2, b.x2);
  double yb = std::min(a.y2, b.y2);
  double iw = std::max(0.0, xr - xl);
  double ih = std::max(0.0, yb - yt);
  double inter = iw * ih;
  double bArea = (b.x2 - b.x1) * (b.y2 - b.y1);
  if (bArea == 0) return 0;
  return inter / bArea;
}

// ---------------------------------------------------------------------------
// combine_rectangles (pipeline_v2.py) — merge rectangles into N by clustering
// their centers with sklearn's KMeans(n_clusters=N, random_state=0, n_init="auto").
//
// sklearn seeds numpy's legacy RandomState(0) (MT19937) for k-means++ and then runs
// Lloyd's algorithm. Both are reproduced here so the merge matches Python exactly.
// ---------------------------------------------------------------------------
class NpRandomState {  // numpy.random.RandomState seeded with an integer
 public:
  explicit NpRandomState(uint32_t seed) {
    mt_[0] = seed;
    for (uint32_t i = 1; i < 624; ++i)
      mt_[i] = 1812433253u * (mt_[i - 1] ^ (mt_[i - 1] >> 30)) + i;
    mti_ = 624;
  }

  // random_sample(): [0, 1) with 53 bits of randomness, as numpy does it.
  double randomSample() {
    uint32_t a = genrand() >> 5;
    uint32_t b = genrand() >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
  }

  // choice(n, p=uniform): p.cumsum(); cdf /= cdf[-1]; cdf.searchsorted(u, side='right').
  int choiceUniform(int n) {
    double u = randomSample();
    double p = 1.0 / n;
    std::vector<double> cdf(n);
    double s = 0.0;
    for (int i = 0; i < n; ++i) cdf[i] = (s += p);
    double total = cdf[n - 1];
    for (int i = 0; i < n; ++i) {
      if (cdf[i] / total > u) return i;
    }
    return n - 1;
  }

 private:
  uint32_t genrand() {
    if (mti_ >= 624) {
      for (uint32_t kk = 0; kk < 624 - 397; ++kk) {
        uint32_t y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7FFFFFFFu);
        mt_[kk] = mt_[kk + 397] ^ (y >> 1) ^ ((y & 1) ? 0x9908B0DFu : 0u);
      }
      for (uint32_t kk = 624 - 397; kk < 623; ++kk) {
        uint32_t y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7FFFFFFFu);
        mt_[kk] = mt_[kk + (397 - 624)] ^ (y >> 1) ^ ((y & 1) ? 0x9908B0DFu : 0u);
      }
      uint32_t y = (mt_[623] & 0x80000000u) | (mt_[0] & 0x7FFFFFFFu);
      mt_[623] = mt_[396] ^ (y >> 1) ^ ((y & 1) ? 0x9908B0DFu : 0u);
      mti_ = 0;
    }
    uint32_t y = mt_[mti_++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9D2C5680u;
    y ^= (y << 15) & 0xEFC60000u;
    y ^= y >> 18;
    return y;
  }

  uint32_t mt_[624];
  uint32_t mti_;
};

struct Pt2 {
  double x, y;
};

// Squared euclidean distance as sklearn's euclidean_distances(squared=True):
// ||a||^2 - 2 a·b + ||b||^2, clamped at 0.
inline double distSq(const Pt2& a, double aNorm, const Pt2& b, double bNorm) {
  double d = aNorm - 2.0 * (a.x * b.x + a.y * b.y) + bNorm;
  return d < 0 ? 0.0 : d;
}

// sklearn _kmeans_plusplus (greedy variant), X already mean-centered.
inline std::vector<Pt2> kmeansPlusPlus(const std::vector<Pt2>& X, int k, NpRandomState* rng) {
  int n = (int)X.size();
  std::vector<double> xn(n);
  for (int i = 0; i < n; ++i) xn[i] = X[i].x * X[i].x + X[i].y * X[i].y;

  int nLocalTrials = 2 + (int)std::log((double)k);
  std::vector<Pt2> centers(k);
  int first = rng->choiceUniform(n);
  centers[0] = X[first];
  std::vector<double> closest(n);
  for (int j = 0; j < n; ++j) closest[j] = distSq(X[first], xn[first], X[j], xn[j]);
  double pot = 0;
  for (int j = 0; j < n; ++j) pot += closest[j];

  for (int c = 1; c < k; ++c) {
    std::vector<double> randVals(nLocalTrials);
    for (int t = 0; t < nLocalTrials; ++t) randVals[t] = rng->randomSample() * pot;
    std::vector<double> cum(n);
    double s = 0;
    for (int j = 0; j < n; ++j) cum[j] = s += closest[j];
    std::vector<int> cand(nLocalTrials);
    for (int t = 0; t < nLocalTrials; ++t) {
      // np.searchsorted(cumsum, rand) (side='left'), then np.clip(..., None, size-1).
      int idx = n - 1;
      for (int j = 0; j < n; ++j)
        if (cum[j] >= randVals[t]) { idx = j; break; }
      cand[t] = idx;
    }
    std::vector<std::vector<double>> d2c(nLocalTrials, std::vector<double>(n));
    for (int t = 0; t < nLocalTrials; ++t)
      for (int j = 0; j < n; ++j)
        d2c[t][j] = distSq(X[cand[t]], xn[cand[t]], X[j], xn[j]);
    int bestT = 0;
    double bestPot = 0;
    for (int t = 0; t < nLocalTrials; ++t) {
      double p = 0;
      for (int j = 0; j < n; ++j) p += (d2c[t][j] = std::min(closest[j], d2c[t][j]));
      if (t == 0 || p < bestPot) { bestPot = p; bestT = t; }
    }
    pot = bestPot;
    closest = d2c[bestT];
    centers[c] = X[cand[bestT]];
  }
  return centers;
}

// sklearn _kmeans_single_lloyd for 2-D points (no sample weights).
inline std::vector<int> kmeansLloyd(const std::vector<Pt2>& X,
                                    std::vector<Pt2> centers, double tol) {
  int n = (int)X.size(), k = (int)centers.size();
  std::vector<double> xn(n);
  for (int i = 0; i < n; ++i) xn[i] = X[i].x * X[i].x + X[i].y * X[i].y;
  std::vector<int> labels(n, -1), labelsOld(n, -1);

  // sklearn's chunk update compares ||C||² - 2 X·Cᵀ (the ||X||² term is constant per
  // row and is never added), so it is left out here to keep ties identical.
  auto eStep = [&](const std::vector<Pt2>& c) {
    std::vector<double> cn(k);
    for (int j = 0; j < k; ++j) cn[j] = c[j].x * c[j].x + c[j].y * c[j].y;
    for (int i = 0; i < n; ++i) {
      int best = 0;
      double md = cn[0] - 2.0 * (X[i].x * c[0].x + X[i].y * c[0].y);
      for (int j = 1; j < k; ++j) {
        double d = cn[j] - 2.0 * (X[i].x * c[j].x + X[i].y * c[j].y);
        if (d < md) { md = d; best = j; }
      }
      labels[i] = best;
    }
  };

  bool strict = false;
  for (int it = 0; it < 300; ++it) {
    eStep(centers);
    std::vector<Pt2> newc(k, {0.0, 0.0});
    std::vector<double> w(k, 0.0);
    for (int i = 0; i < n; ++i) {
      w[labels[i]] += 1.0;
      newc[labels[i]].x += X[i].x;
      newc[labels[i]].y += X[i].y;
    }
    // _relocate_empty_clusters_dense
    std::vector<int> empty;
    for (int j = 0; j < k; ++j)
      if (w[j] == 0) empty.push_back(j);
    if (!empty.empty()) {
      std::vector<double> dists(n);
      for (int i = 0; i < n; ++i) {
        const Pt2& c = centers[labels[i]];
        dists[i] = (X[i].x - c.x) * (X[i].x - c.x) + (X[i].y - c.y) * (X[i].y - c.y);
      }
      if (*std::max_element(dists.begin(), dists.end()) != 0) {
        std::vector<int> order(n);
        for (int i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return dists[a] > dists[b]; });
        for (size_t idx = 0; idx < empty.size(); ++idx) {
          int farIdx = order[idx];
          int oldId = labels[farIdx];
          newc[oldId].x -= X[farIdx].x;
          newc[oldId].y -= X[farIdx].y;
          newc[empty[idx]] = X[farIdx];
          w[empty[idx]] = 1.0;
          w[oldId] -= 1.0;
        }
      }
    }
    // _average_centers
    int argmaxW = 0;
    for (int j = 1; j < k; ++j)
      if (w[j] > w[argmaxW]) argmaxW = j;
    for (int j = 0; j < k; ++j) {
      if (w[j] > 0) {
        double a = 1.0 / w[j];
        newc[j].x *= a;
        newc[j].y *= a;
      } else {
        newc[j] = newc[argmaxW];
      }
    }
    double shift = 0;
    for (int j = 0; j < k; ++j) {
      double dx = newc[j].x - centers[j].x, dy = newc[j].y - centers[j].y;
      shift += dx * dx + dy * dy;
    }
    centers = newc;
    if (labels == labelsOld) { strict = true; break; }
    if (shift <= tol) break;
    labelsOld = labels;
  }
  if (!strict) eStep(centers);  // make labels match the final centers
  return labels;
}

// combine_rectangles(rectangles, N) from pipeline_v2.py.
inline std::vector<CellBox> combineRectangles(const std::vector<CellBox>& rects, int N) {
  if (N <= 0) return {};  // sklearn would raise; an empty table beats a crash
  if (N >= (int)rects.size()) return rects;
  int n = (int)rects.size();
  std::vector<Pt2> raw(n), X(n);
  for (int i = 0; i < n; ++i) {
    raw[i] = {(rects[i].x1 + rects[i].x2) / 2.0, (rects[i].y1 + rects[i].y2) / 2.0};
  }
  // KMeans.fit: tol is measured on the raw data, then the mean is subtracted
  // before initialization and iterations (for numerical accuracy).
  double meanX = 0, meanY = 0;
  for (int i = 0; i < n; ++i) { meanX += raw[i].x; meanY += raw[i].y; }
  meanX /= n;
  meanY /= n;
  double varX = 0, varY = 0;
  for (int i = 0; i < n; ++i) {
    varX += (raw[i].x - meanX) * (raw[i].x - meanX);
    varY += (raw[i].y - meanY) * (raw[i].y - meanY);
  }
  double tol = (varX / n + varY / n) / 2.0 * 1e-4;
  for (int i = 0; i < n; ++i) X[i] = {raw[i].x - meanX, raw[i].y - meanY};

  NpRandomState rng(0);
  std::vector<int> labels = kmeansLloyd(X, kmeansPlusPlus(X, N, &rng), tol);

  std::vector<CellBox> out;
  for (int c = 0; c < N; ++c) {
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    bool any = false;
    for (int i = 0; i < n; ++i) {
      if (labels[i] != c) continue;
      if (!any) {
        x1 = rects[i].x1; y1 = rects[i].y1; x2 = rects[i].x2; y2 = rects[i].y2;
        any = true;
      } else {
        x1 = std::min(x1, rects[i].x1);
        y1 = std::min(y1, rects[i].y1);
        x2 = std::max(x2, rects[i].x2);
        y2 = std::max(y2, rects[i].y2);
      }
    }
    if (any) out.push_back({x1, y1, x2, y2});
  }
  return out;
}

// cells_det_results_reprocessing (pipeline_v2.py): reconcile the detected cell count
// with the number of boxes predicted by the table-structure model.
inline std::vector<CellBox> cellsDetResultsReprocessing(std::vector<CellBox> cellsDet,
                                                        const std::vector<CellBox>& ocrDet,
                                                        int htmlBoxes) {
  if ((int)cellsDet.size() == htmlBoxes) return cellsDet;
  bool moreCellsFlag = false;
  if ((int)cellsDet.size() > htmlBoxes) {
    moreCellsFlag = true;
    // RT-DETR output is score-ordered, so truncation keeps the top scores
    // (Python sorts by score explicitly).
    cellsDet.resize(htmlBoxes);
  }

  // When cellsDet already covers a multi-cell table and has MORE boxes than htmlBoxes,
  // combineRectangles(cellsDet U ocrMiss, htmlBoxes) merges boxes via K-Means. On embedded
  // tables surrounded by document paragraphs/headers/footnotes, out-of-table OCR boxes
  // would otherwise steal K-Means slots and force real table cells to merge together.
  bool filterOutOfTableMiss = false;
  double tblYMin = 1e18, tblYMax = -1e18, tblMedH = 24.0;
  if (moreCellsFlag && cellsDet.size() >= 6) {
    std::vector<double> hs;
    hs.reserve(cellsDet.size());
    for (const auto& c : cellsDet) {
      tblYMin = std::min(tblYMin, c.y1);
      tblYMax = std::max(tblYMax, c.y2);
      if (c.y2 > c.y1) hs.push_back(c.y2 - c.y1);
    }
    if (!hs.empty()) {
      std::sort(hs.begin(), hs.end());
      tblMedH = hs[hs.size() / 2];
      filterOutOfTableMiss = true;
    }
  }

  const double iouThreshold = 0.6;
  std::vector<CellBox> ocrMiss;
  for (const auto& ocrRect : ocrDet) {
    if (filterOutOfTableMiss) {
      const double cy = (ocrRect.y1 + ocrRect.y2) * 0.5;
      if (cy < tblYMin - tblMedH * 1.5 || cy > tblYMax + tblMedH * 1.5) continue;
    }
    bool hasLarge = false;
    double sumIou = 0;
    for (const auto& cellRect : cellsDet) {
      double iou = computeInter(cellRect, ocrRect);  // divided by the OCR box area
      if (iou > 0) sumIou += iou;
      if (iou >= iouThreshold || sumIou >= iouThreshold) { hasLarge = true; break; }
    }
    if (!hasLarge) ocrMiss.push_back(ocrRect);
  }

  std::vector<CellBox> finalResults;
  if (ocrMiss.empty()) {
    finalResults = cellsDet;
  } else if (moreCellsFlag) {
    std::vector<CellBox> all = cellsDet;
    all.insert(all.end(), ocrMiss.begin(), ocrMiss.end());
    finalResults = combineRectangles(all, htmlBoxes);
  } else {
    std::vector<CellBox> supp = combineRectangles(ocrMiss, htmlBoxes - (int)cellsDet.size());
    finalResults = cellsDet;
    finalResults.insert(finalResults.end(), supp.begin(), supp.end());
  }
  if ((double)finalResults.size() <= 0.6 * htmlBoxes)
    finalResults = combineRectangles(ocrDet, htmlBoxes);
  return finalResults;
}

// sort_table_cells_boxes: group into rows using adaptive tolerance on y1, sort each row by x1.
inline void sortTableCellsBoxes(const std::vector<CellBox>& boxes, std::vector<CellBox>* sorted,
                                std::vector<int>* flag) {
  double rowTol = 10.0;
  if (boxes.size() >= 3) {
    std::vector<double> heights;
    heights.reserve(boxes.size());
    for (const auto& b : boxes) {
      if (b.y2 > b.y1) heights.push_back(b.y2 - b.y1);
    }
    if (!heights.empty()) {
      std::sort(heights.begin(), heights.end());
      rowTol = std::clamp(heights[heights.size() / 2] * 0.45, 6.0, 25.0);
    }
  }
  std::vector<CellBox> byY = boxes;
  std::stable_sort(byY.begin(), byY.end(), [](const CellBox& a, const CellBox& b) { return a.y1 < b.y1; });
  std::vector<std::vector<CellBox>> rows;
  std::vector<CellBox> currentRow;
  bool haveY = false;
  double currentY = 0;
  for (const auto& box : byY) {
    if (!haveY) { currentRow.push_back(box); currentY = box.y1; haveY = true; }
    else if (std::fabs(box.y1 - currentY) <= rowTol) currentRow.push_back(box);
    else {
      std::stable_sort(currentRow.begin(), currentRow.end(),
                       [](const CellBox& a, const CellBox& b) { return a.x1 < b.x1; });
      rows.push_back(currentRow);
      currentRow = {box};
      currentY = box.y1;
    }
  }
  if (!currentRow.empty()) {
    std::stable_sort(currentRow.begin(), currentRow.end(),
                     [](const CellBox& a, const CellBox& b) { return a.x1 < b.x1; });
    rows.push_back(currentRow);
  }
  sorted->clear();
  flag->clear();
  flag->push_back(0);
  for (size_t i = 0; i < rows.size(); ++i) {
    sorted->insert(sorted->end(), rows[i].begin(), rows[i].end());
    flag->push_back(flag->back() + (int)rows[i].size());
  }
}

inline std::vector<int> findRowStartIndex(const std::vector<std::string>& html) {
  std::vector<int> rowStart;
  int current = 0;
  bool insideRow = false;
  for (const auto& kw : html) {
    if (kw == "<tr>") insideRow = true;
    else if (kw == "</tr>") insideRow = false;
    else if ((kw == "<td></td>" || kw == "</td>") && insideRow) {
      rowStart.push_back(current);
      insideRow = false;
    }
    if (kw == "<td></td>" || kw == "</td>") current++;
  }
  return rowStart;
}

inline std::vector<int> mapAndGetMax(const std::vector<int>& tableCellsFlag,
                                     const std::vector<int>& rowStartIndex) {
  std::vector<int> maxValues;
  int i = 0;
  bool haveMax = false;
  int maxValue = 0;
  for (size_t j = 0; j < rowStartIndex.size(); ++j) {
    while (i < (int)tableCellsFlag.size() && tableCellsFlag[i] <= rowStartIndex[j]) {
      if (!haveMax || tableCellsFlag[i] > maxValue) { maxValue = tableCellsFlag[i]; haveMax = true; }
      i++;
    }
    maxValues.push_back(haveMax ? maxValue : rowStartIndex[j]);
  }
  return maxValues;
}

inline std::vector<std::map<int, std::vector<int>>> matchTableAndOcr(
    const std::vector<CellBox>& cells, const std::vector<CellBox>& ocrBoxes,
    const std::vector<int>& flags, const std::vector<int>& rowStart) {
  // Exclusive best-cell assignment: when overlapping boxes both cover an OCR box (> 0.7),
  // assign the OCR box only to the single best-fitting (highest coverage, tie-breaking by
  // smallest cell area) cell so container boxes never duplicate text from inner cells.
  // On non-overlapping grids each OCR box hits at most one cell, preserving exact parity.
  const int nOcr = (int)ocrBoxes.size();
  std::vector<int> bestK((size_t)nOcr, -1);
  std::vector<int> bestI((size_t)nOcr, -1);
  std::vector<double> bestCov((size_t)nOcr, 0.7);
  std::vector<double> bestArea((size_t)nOcr, 1e30);
  for (int k = 0; k < (int)flags.size() - 1; ++k) {
    for (int i = 0; i < flags[k + 1] - flags[k]; ++i) {
      const CellBox& tb = cells[(size_t)(flags[k] + i)];
      const double area = std::max(1.0, (tb.x2 - tb.x1) * (tb.y2 - tb.y1));
      for (int j = 0; j < nOcr; ++j) {
        const double cov = computeInter(tb, ocrBoxes[(size_t)j]);
        if (cov <= 0.7) continue;
        if (bestK[(size_t)j] < 0 || cov > bestCov[(size_t)j] + 0.05 ||
            (std::fabs(cov - bestCov[(size_t)j]) <= 0.05 && area < bestArea[(size_t)j])) {
          bestK[(size_t)j] = k;
          bestI[(size_t)j] = i;
          bestCov[(size_t)j] = cov;
          bestArea[(size_t)j] = area;
        }
      }
    }
  }

  std::vector<std::map<int, std::vector<int>>> allMatched;
  std::vector<char> claimed((size_t)nOcr, 0);
  for (int k = 0; k < (int)flags.size() - 1; ++k) {
    std::map<int, std::vector<int>> matched;
    for (int i = 0; i < flags[k + 1] - flags[k]; ++i) {
      for (int j = 0; j < nOcr; ++j) {
        if (bestK[(size_t)j] == k && bestI[(size_t)j] == i) {
          matched[i].push_back(j);
          claimed[(size_t)j] = 1;
        }
      }
    }
    int realLen = matched.empty() ? 0 : (matched.rbegin()->first + 1);
    if (flags[k + 1] < rowStart[k + 1]) {
      for (int s = 0; s < rowStart[k + 1] - flags[k + 1]; ++s) matched[realLen + s] = {};
    } else if (flags[k + 1] > rowStart[k + 1]) {
      for (int s = 0; s < flags[k + 1] - rowStart[k + 1]; ++s) {
        // Python appends the (possibly missing) list object itself; replicate faithfully.
        auto it = matched.find(realLen + s);
        if (it != matched.end()) matched[realLen - 1].insert(matched[realLen - 1].end(),
                                                             it->second.begin(), it->second.end());
      }
    }
    allMatched.push_back(matched);
  }

  // Center-point fallback for OCR boxes that straddled a border (< 0.7 area inside any
  // single cell) so narrow digits and single characters are not silently dropped.
  for (int j = 0; j < (int)ocrBoxes.size(); ++j) {
    if (claimed[(size_t)j]) continue;
    const double cx = (ocrBoxes[(size_t)j].x1 + ocrBoxes[(size_t)j].x2) * 0.5;
    const double cy = (ocrBoxes[(size_t)j].y1 + ocrBoxes[(size_t)j].y2) * 0.5;
    int bestCellK = -1, bestCellI = -1;
    double bestScore = 0.0;
    for (int k = 0; k < (int)flags.size() - 1; ++k) {
      for (int i = 0; i < flags[k + 1] - flags[k]; ++i) {
        const CellBox& tb = cells[(size_t)(flags[k] + i)];
        const bool centerIn = (cx >= tb.x1 && cx <= tb.x2 && cy >= tb.y1 && cy <= tb.y2);
        const double cov = computeInter(tb, ocrBoxes[(size_t)j]);
        if (!centerIn && cov <= 0.35) continue;
        const double score = (centerIn ? 1.0 : 0.0) + cov;
        if (score > bestScore) {
          bestScore = score;
          bestCellK = k;
          bestCellI = i;
        }
      }
    }
    if (bestCellK >= 0 && bestCellI >= 0) {
      allMatched[(size_t)bestCellK][bestCellI].push_back(j);
      claimed[(size_t)j] = 1;
    }
  }
  // Order multi-box cells locally into visual lines (top-to-bottom, left-to-right) so
  // global multi-column sortQuadBoxes order never scrambles fragmented fragments on one line.
  for (auto& cellMap : allMatched) {
    for (auto& kv : cellMap) {
      auto& idxs = kv.second;
      if (idxs.size() <= 1) continue;
      std::vector<double> hs;
      hs.reserve(idxs.size());
      for (int id : idxs) hs.push_back(ocrBoxes[(size_t)id].y2 - ocrBoxes[(size_t)id].y1);
      std::sort(hs.begin(), hs.end());
      const double lineTol = std::max(3.0, hs[hs.size() / 2] * 0.55);
      std::stable_sort(idxs.begin(), idxs.end(), [&](int a, int b) {
        const double cya = (ocrBoxes[(size_t)a].y1 + ocrBoxes[(size_t)a].y2) * 0.5;
        const double cyb = (ocrBoxes[(size_t)b].y1 + ocrBoxes[(size_t)b].y2) * 0.5;
        if (cya != cyb) return cya < cyb;
        return ocrBoxes[(size_t)a].x1 < ocrBoxes[(size_t)b].x1;
      });
      for (size_t ls = 0; ls < idxs.size();) {
        const double anchorCy =
            (ocrBoxes[(size_t)idxs[ls]].y1 + ocrBoxes[(size_t)idxs[ls]].y2) * 0.5;
        size_t le = ls + 1;
        while (le < idxs.size()) {
          const double candCy =
              (ocrBoxes[(size_t)idxs[le]].y1 + ocrBoxes[(size_t)idxs[le]].y2) * 0.5;
          if (candCy - anchorCy > lineTol) break;
          ++le;
        }
        if (le - ls > 1) {
          std::stable_sort(idxs.begin() + (std::ptrdiff_t)ls, idxs.begin() + (std::ptrdiff_t)le,
                           [&](int a, int b) {
                             return ocrBoxes[(size_t)a].x1 < ocrBoxes[(size_t)b].x1;
                           });
        }
        ls = le;
      }
    }
  }
  return allMatched;
}

inline std::string getHtmlResult(const std::vector<std::map<int, std::vector<int>>>& allMatched,
                                 const std::vector<std::string>& ocrTexts,
                                 const std::vector<std::string>& structure,
                                 const std::vector<int>& tableCellsFlag) {
  std::string predHtml;
  int tdIndex = 0, tdCount = 0, matchedListIndex = 0;
  for (int i = 0; i < 3; ++i) predHtml += structure[i];
  std::vector<std::string> tableStructure(structure.begin() + 3, structure.end() - 3);
  for (const auto& tag : tableStructure) {
    const auto& matchedIndex = allMatched[matchedListIndex];
    if (tag.find("</td>") != std::string::npos) {
      if (tag == "<td></td>") predHtml += "<td>";
      auto it = matchedIndex.find(tdIndex);
      if (it != matchedIndex.end() && !it->second.empty()) {
        bool bWith = false;
        const std::string& firstContent = ocrTexts[it->second[0]];
        if (firstContent.find("<b>") != std::string::npos && it->second.size() > 1) {
          bWith = true;
          predHtml += "<b>";
        }
        for (size_t k = 0; k < it->second.size(); ++k) {
          std::string content = ocrTexts[it->second[k]];
          if (it->second.size() > 1) {
            if (content.empty()) continue;
            if (content[0] == ' ') content = content.substr(1);
            if (content.find("<b>") != std::string::npos) content = content.substr(3);
            if (content.find("</b>") != std::string::npos) content = content.substr(0, content.size() - 4);
            if (content.empty()) continue;
            if (k != it->second.size() - 1 && (content.empty() || content.back() != ' ')) content += " ";
          }
          predHtml += content;
        }
        if (bWith) predHtml += "</b>";
      }
      if (tag == "<td></td>") predHtml += "</td>";
      else predHtml += tag;
      tdIndex++;
      tdCount++;
      if (tdCount >= tableCellsFlag[matchedListIndex + 1] &&
          matchedListIndex < (int)allMatched.size() - 1) {
        matchedListIndex++;
        tdIndex = 0;
      }
    } else {
      predHtml += tag;
    }
  }
  for (int i = (int)structure.size() - 3; i < (int)structure.size(); ++i) predHtml += structure[i];
  return predHtml;
}

}  // namespace tr

