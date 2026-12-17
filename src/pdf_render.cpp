#include "pdf_render.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <fpdfview.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "pdf_merge.h"  // isPdfPath / hasPdfMagic
#include "win_path.h"   // readFileBytes

namespace tr {

std::mutex& pdfiumMutex() {
  static std::mutex mu;
  return mu;
}

namespace {

// PDFium's library init is process-global and reference-counted; guard with call_once so
// the preview thread and the recognition worker can't race the first use. pdf_text.cpp
// also initializes it for text-layer extraction, which is safe (calls just add a ref).
void ensurePdfium() {
  static std::once_flag once;
  std::call_once(once, [] { FPDF_InitLibrary(); });
}

// Owns the PDFium handle plus the memory block backing it. FPDF_LoadMemDocument does NOT
// copy the input bytes — they must stay valid until FPDF_CloseDocument.
struct PdfHandle {
  FPDF_DOCUMENT doc = nullptr;
  std::string bytes;
  int pageCount = 0;
  bool encrypted = false;
  ~PdfHandle() {
    if (doc) {
      std::lock_guard<std::mutex> lock(pdfiumMutex());
      FPDF_CloseDocument(doc);
    }
  }
};

}  // namespace

PdfRenderPlan computePdfRenderPlan(double pageWpt, double pageHpt, int dpi, int maxLongEdgePx) {
  PdfRenderPlan plan;
  if (pageWpt <= 0.0 || pageHpt <= 0.0) return plan;

  const int clampedDpi = std::clamp(dpi, kPdfDpiMin, kPdfDpiMax);
  const bool autoMaxEdge = (maxLongEdgePx <= 0);
  const int clampedMaxEdge =
      autoMaxEdge ? kPdfMaxEdgeMax : std::clamp(maxLongEdgePx, kPdfMaxEdgeMin, kPdfMaxEdgeMax);

  const double pageLongPt = std::max(pageWpt, pageHpt);
  int effectiveDpi = clampedDpi;
  int effectiveMaxEdge = clampedMaxEdge;

  // Large-format pages (e.g. A3 = 1191x842 pt, B4, Tabloid) lose fine table text when
  // rendered at default 200 DPI or clamped to the A4-oriented 3200 px cap. When rendering
  // for recognition (auto mode or cap >= 3000) at >= 200 DPI, keep at least 300 DPI and
  // allow at least 5400 px so dense A3 tables retain crisp glyphs without altering standard
  // A4/Letter output or fast 150 DPI drafts.
  if (pageLongPt > 900.0 && clampedDpi >= 200 && (autoMaxEdge || clampedMaxEdge >= 3000)) {
    effectiveDpi = std::max(clampedDpi, 300);
    if (!autoMaxEdge && clampedMaxEdge < 5400) {
      const int desiredLongPx = static_cast<int>(std::lround(pageLongPt * effectiveDpi / 72.0));
      effectiveMaxEdge = std::clamp(std::max(clampedMaxEdge, desiredLongPx), clampedMaxEdge, 5400);
    }
  }

  const double scale = static_cast<double>(effectiveDpi) / 72.0;
  double targetW = pageWpt * scale;
  double targetH = pageHpt * scale;
  const double longEdge = std::max(targetW, targetH);
  if (longEdge > static_cast<double>(effectiveMaxEdge)) {
    const double shrink = static_cast<double>(effectiveMaxEdge) / longEdge;
    targetW *= shrink;
    targetH *= shrink;
  }

  // Enforce a unified total-pixel memory budget (64 MP in auto mode, 96 MP even when an
  // explicit large cap is requested) so extreme-aspect or 600 DPI A2/A3 pages never OOM.
  const double maxPixels =
      autoMaxEdge ? static_cast<double>(kPdfAutoPixelBudget) : 96000000.0;
  const double curPixels = targetW * targetH;
  if (curPixels > maxPixels && curPixels > 0.0) {
    const double shrink = std::sqrt(maxPixels / curPixels);
    targetW *= shrink;
    targetH *= shrink;
  }

  plan.dstW = std::max(1, static_cast<int>(std::lround(targetW)));
  plan.dstH = std::max(1, static_cast<int>(std::lround(targetH)));
  plan.effectiveDpi = std::max(
      1, static_cast<int>(std::lround(static_cast<double>(std::max(plan.dstW, plan.dstH)) * 72.0 /
                                      pageLongPt)));
  // BGRA (4 B) + BGR (3 B) peak during conversion = ~7 bytes/pixel.
  plan.estRamMb =
      (static_cast<double>(plan.dstW) * static_cast<double>(plan.dstH) * 7.0) / (1024.0 * 1024.0);
  return plan;
}

namespace {

// Renders one page to an opaque-white BGR Mat using computePdfRenderPlan sizing rules.
bool renderPageToBgr(FPDF_DOCUMENT doc, int pageIndex, int dpi, int maxLongEdgePx,
                     cv::Mat* outBgr, std::wstring* why, const std::atomic<bool>* cancel) {
  auto fail = [&](const std::wstring& msg) {
    if (why) *why = msg;
    return false;
  };
  if (cancel && cancel->load()) return fail(L"已取消");

  std::lock_guard<std::mutex> pdfLock(pdfiumMutex());
  if (cancel && cancel->load()) return fail(L"已取消");

  FPDF_PAGE page = FPDF_LoadPage(doc, pageIndex);
  if (!page) return fail(L"无法读取 PDF 第 " + std::to_wstring(pageIndex + 1) + L" 页");
  struct PageGuard {
    FPDF_PAGE p;
    ~PageGuard() {
      if (p) FPDF_ClosePage(p);
    }
  } pageGuard{page};

  // PDFium reports page size in points (1/72 inch).
  const double pageW = FPDF_GetPageWidthF(page);
  const double pageH = FPDF_GetPageHeightF(page);
  if (pageW <= 0.0 || pageH <= 0.0) return fail(L"无法获取 PDF 页面尺寸");

  const PdfRenderPlan plan = computePdfRenderPlan(pageW, pageH, dpi, maxLongEdgePx);
  const int dstW = plan.dstW;
  const int dstH = plan.dstH;
  FPDF_BITMAP bmp = FPDFBitmap_Create(dstW, dstH, 0);
  if (!bmp) return fail(L"无法创建 PDF 渲染位图");
  struct BitmapGuard {
    FPDF_BITMAP b;
    ~BitmapGuard() {
      if (b) FPDFBitmap_Destroy(b);
    }
  } bmpGuard{bmp};

  FPDFBitmap_FillRect(bmp, 0, 0, dstW, dstH, 0xFFFFFFFF);  // opaque white background
  FPDF_RenderPageBitmap(bmp, page, 0, 0, dstW, dstH, 0, FPDF_ANNOT);
  if (cancel && cancel->load()) return fail(L"已取消");

  const void* buf = FPDFBitmap_GetBuffer(bmp);
  if (!buf) return fail(L"无法读取 PDF 渲染结果");
  const int stride = FPDFBitmap_GetStride(bmp);
  cv::Mat bgra(dstH, dstW, CV_8UC4, const_cast<void*>(buf), static_cast<size_t>(stride));
  cv::Mat bgr;
  cv::cvtColor(bgra, bgr, cv::COLOR_BGRA2BGR);
  *outBgr = std::move(bgr);
  return true;
}

}  // namespace

struct PdfDoc::Impl {
  std::unique_ptr<PdfHandle> h;
};

PdfDoc::PdfDoc() = default;
PdfDoc::~PdfDoc() = default;
PdfDoc::PdfDoc(PdfDoc&&) noexcept = default;
PdfDoc& PdfDoc::operator=(PdfDoc&&) noexcept = default;

bool PdfDoc::isOpen() const {
  return impl_ && impl_->h && impl_->h->doc && impl_->h->pageCount > 0;
}
int PdfDoc::pageCount() const { return impl_ && impl_->h ? impl_->h->pageCount : 0; }
bool PdfDoc::isPasswordProtected() const { return impl_ && impl_->h && impl_->h->encrypted; }

PdfDoc PdfDoc::open(const std::string& utf8Path, const std::string& password,
                    PdfOpenStatus* status, std::wstring* why,
                    const std::atomic<bool>* cancel) {
  auto fail = [&](PdfOpenStatus st, const std::wstring& msg) {
    if (status) *status = st;
    if (why) *why = msg;
    return PdfDoc();
  };

  std::string bytes;
  std::wstring ioWhy;
  if (!readFileBytes(utf8Path, bytes, &ioWhy)) {
    return fail(PdfOpenStatus::Error, ioWhy.empty() ? L"无法读取文件" : ioWhy);
  }
  if (bytes.empty()) return fail(PdfOpenStatus::Error, L"文件为空（0 字节）");
  if (!hasPdfMagic(bytes)) return fail(PdfOpenStatus::Error, L"文件不是有效的 PDF 文档");
  if (cancel && cancel->load()) return fail(PdfOpenStatus::Error, L"已取消");

  auto h = std::make_unique<PdfHandle>();
  h->encrypted = bytes.find("/Encrypt") != std::string::npos;
  h->bytes = std::move(bytes);  // keep the buffer alive for the doc's lifetime

  FPDF_DOCUMENT rawDoc = nullptr;
  int count = 0;
  unsigned long loadErr = 0;
  bool emptyDoc = false;
  {
    std::lock_guard<std::mutex> lock(pdfiumMutex());
    ensurePdfium();
    rawDoc = FPDF_LoadMemDocument(h->bytes.data(), static_cast<int>(h->bytes.size()),
                                  password.empty() ? nullptr : password.c_str());
    if (!rawDoc) {
      loadErr = FPDF_GetLastError();
    } else {
      count = FPDF_GetPageCount(rawDoc);
      if (count <= 0) {
        emptyDoc = true;
        FPDF_CloseDocument(rawDoc);
        rawDoc = nullptr;
      }
    }
  }
  if (!rawDoc) {
    if (loadErr == FPDF_ERR_PASSWORD) {
      return fail(PdfOpenStatus::PasswordRequired,
                  password.empty() ? L"PDF 已加密，请输入打开密码" : L"PDF 密码错误");
    }
    if (emptyDoc) {
      return fail(PdfOpenStatus::Error, L"PDF 不包含任何页面");
    }
    return fail(PdfOpenStatus::Error, L"无法解析 PDF 文档（文件可能已损坏）");
  }
  h->doc = rawDoc;
  h->pageCount = count;

  PdfDoc result;
  result.impl_ = std::make_unique<Impl>();
  result.impl_->h = std::move(h);
  if (status) *status = PdfOpenStatus::Ok;
  return result;
}

bool PdfDoc::renderPageToPngBytes(int pageIndex, int dpi, int maxLongEdgePx, std::string* outPng,
                                  std::wstring* why, const std::atomic<bool>* cancel) const {
  auto fail = [&](const std::wstring& msg) {
    if (why) *why = msg;
    if (outPng) outPng->clear();
    return false;
  };
  if (!isOpen()) return fail(L"PDF 文档未打开");
  if (pageIndex < 0 || pageIndex >= impl_->h->pageCount) return fail(L"PDF 页码越界");
  if (!outPng) return fail(L"输出缓冲区无效");

  cv::Mat bgr;
  if (!renderPageToBgr(impl_->h->doc, pageIndex, dpi, maxLongEdgePx, &bgr, why, cancel)) {
    return false;
  }
  std::vector<uchar> png;
  if (!cv::imencode(".png", bgr, png)) return fail(L"PDF 页面 PNG 编码失败");
  outPng->assign(reinterpret_cast<const char*>(png.data()), png.size());
  return true;
}

bool PdfDoc::renderPageBgr(int pageIndex, int dpi, int maxLongEdgePx, cv::Mat* outBgr,
                           std::wstring* why, const std::atomic<bool>* cancel) const {
  if (!outBgr) return false;
  outBgr->release();
  if (!isOpen()) {
    if (why) *why = L"PDF 文档未打开";
    return false;
  }
  if (pageIndex < 0 || pageIndex >= impl_->h->pageCount) {
    if (why) *why = L"PDF 页码越界";
    return false;
  }
  return renderPageToBgr(impl_->h->doc, pageIndex, dpi, maxLongEdgePx, outBgr, why, cancel);
}

bool PdfDoc::getPageSizePt(int pageIndex, double* outWpt, double* outHpt) const {
  if (outWpt) *outWpt = 0.0;
  if (outHpt) *outHpt = 0.0;
  if (!isOpen() || pageIndex < 0 || pageIndex >= impl_->h->pageCount) return false;
  std::lock_guard<std::mutex> pdfLock(pdfiumMutex());
  FS_SIZEF sz{};
  if (!FPDF_GetPageSizeByIndexF(impl_->h->doc, pageIndex, &sz)) return false;
  if (sz.width <= 0.0f || sz.height <= 0.0f) return false;
  if (outWpt) *outWpt = static_cast<double>(sz.width);
  if (outHpt) *outHpt = static_cast<double>(sz.height);
  return true;
}

bool PdfDoc::renderPageRegionsBgr(int pageIndex, const std::vector<PdfNormRegion>& regions, int dpi,
                                  int maxRegionEdgePx, std::vector<cv::Mat>* outCrops,
                                  const std::atomic<bool>* cancel) const {
  if (!outCrops) return false;
  outCrops->clear();
  if (!isOpen() || pageIndex < 0 || pageIndex >= impl_->h->pageCount) return false;
  outCrops->resize(regions.size());
  if (regions.empty()) return true;
  if (cancel && cancel->load()) return false;

  const int clampedDpi = std::clamp(dpi, kPdfDpiMin, kPdfDpiMax);
  const int maxEdge = std::clamp(maxRegionEdgePx, 128, 3200);

  std::lock_guard<std::mutex> pdfLock(pdfiumMutex());
  if (cancel && cancel->load()) return false;

  FPDF_PAGE page = FPDF_LoadPage(impl_->h->doc, pageIndex);
  if (!page) return false;
  struct PageGuard {
    FPDF_PAGE p;
    ~PageGuard() {
      if (p) FPDF_ClosePage(p);
    }
  } pageGuard{page};

  const double pageW = FPDF_GetPageWidthF(page);
  const double pageH = FPDF_GetPageHeightF(page);
  if (pageW <= 0.0 || pageH <= 0.0) return false;

  const double scale = static_cast<double>(clampedDpi) / 72.0;
  const double fullW = pageW * scale;
  const double fullH = pageH * scale;
  const int fullWi = std::max(1, static_cast<int>(std::lround(fullW)));
  const int fullHi = std::max(1, static_cast<int>(std::lround(fullH)));

  for (size_t i = 0; i < regions.size(); ++i) {
    if (cancel && cancel->load()) return false;
    const PdfNormRegion& r = regions[i];
    const double nx0 = std::clamp(r.x0, 0.0, 1.0);
    const double ny0 = std::clamp(r.y0, 0.0, 1.0);
    const double nx1 = std::clamp(r.x1, 0.0, 1.0);
    const double ny1 = std::clamp(r.y1, 0.0, 1.0);
    if (nx1 <= nx0 || ny1 <= ny0) continue;

    int x0 = std::clamp(static_cast<int>(std::floor(nx0 * fullWi)), 0, fullWi - 1);
    int y0 = std::clamp(static_cast<int>(std::floor(ny0 * fullHi)), 0, fullHi - 1);
    int x1 = std::clamp(static_cast<int>(std::ceil(nx1 * fullWi)), x0 + 1, fullWi);
    int y1 = std::clamp(static_cast<int>(std::ceil(ny1 * fullHi)), y0 + 1, fullHi);
    int roiW = x1 - x0;
    int roiH = y1 - y0;
    if (roiW < 4 || roiH < 4) continue;

    int renderFullW = fullWi;
    int renderFullH = fullHi;
    if (std::max(roiW, roiH) > maxEdge) {
      const double shrink = static_cast<double>(maxEdge) / static_cast<double>(std::max(roiW, roiH));
      renderFullW = std::max(1, static_cast<int>(std::lround(fullWi * shrink)));
      renderFullH = std::max(1, static_cast<int>(std::lround(fullHi * shrink)));
      x0 = std::clamp(static_cast<int>(std::floor(nx0 * renderFullW)), 0, renderFullW - 1);
      y0 = std::clamp(static_cast<int>(std::floor(ny0 * renderFullH)), 0, renderFullH - 1);
      x1 = std::clamp(static_cast<int>(std::ceil(nx1 * renderFullW)), x0 + 1, renderFullW);
      y1 = std::clamp(static_cast<int>(std::ceil(ny1 * renderFullH)), y0 + 1, renderFullH);
      roiW = x1 - x0;
      roiH = y1 - y0;
      if (roiW < 4 || roiH < 4) continue;
    }

    FPDF_BITMAP bmp = FPDFBitmap_Create(roiW, roiH, 0);
    if (!bmp) continue;
    FPDFBitmap_FillRect(bmp, 0, 0, roiW, roiH, 0xFFFFFFFF);
    FPDF_RenderPageBitmap(bmp, page, -x0, -y0, renderFullW, renderFullH, 0, FPDF_ANNOT);
    const void* buf = FPDFBitmap_GetBuffer(bmp);
    if (buf) {
      const int stride = FPDFBitmap_GetStride(bmp);
      cv::Mat bgra(roiH, roiW, CV_8UC4, const_cast<void*>(buf), static_cast<size_t>(stride));
      cv::Mat bgr;
      cv::cvtColor(bgra, bgr, cv::COLOR_BGRA2BGR);
      (*outCrops)[i] = std::move(bgr);
    }
    FPDFBitmap_Destroy(bmp);
  }
  return true;
}

}  // namespace tr
