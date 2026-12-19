#pragma once
// Native PDF loader and high-DPI page rasterizer built on the vendored PDFium library.
//
// Uses PDFium (third_party/pdfium, shipped as pdfium.dll) for both loading and rasterizing,
// so recognition never touches Windows.Data.Pdf's Direct3D renderer. That matters on some
// Intel iGPU drivers, where Windows.Data.Pdf's D3D device teardown spins forever during
// process exit (the GUI would hang after close). Supports electronic/vector PDFs (online
// banking app exports) and scanned/image PDFs (offline self-service terminal printouts),
// including password-protected statements.
namespace cv {
class Mat;
}

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tr {

constexpr int kPdfDpiMin = 72;
constexpr int kPdfDpiMax = 600;
constexpr int kPdfMaxEdgeMin = 512;
constexpr int kPdfMaxEdgeMax = 12000;
constexpr int64_t kPdfAutoPixelBudget = 64000000LL;  // ~64 MP (~256 MB BGRA peak)

struct PdfRenderPlan {
  int effectiveDpi = 200;
  int dstW = 0;
  int dstH = 0;
  double estRamMb = 0.0;
};

struct PdfNormRegion {
  double x0 = 0.0;
  double y0 = 0.0;
  double x1 = 1.0;
  double y1 = 1.0;
};

// Computes effective DPI, pixel dimensions, and estimated BGRA+BGR memory footprint for a
// PDF page of size (pageWpt x pageHpt) points. `maxLongEdgePx <= 0` means automatic sizing
// driven by `dpi` and `kPdfAutoPixelBudget`.
PdfRenderPlan computePdfRenderPlan(double pageWpt, double pageHpt, int dpi, int maxLongEdgePx);

// Process-wide mutex serializing PDFium calls across preview and recognition threads.
std::mutex& pdfiumMutex();

// Initializes PDFium once per process (thread-safe).
void ensurePdfiumInit();

enum class PdfOpenStatus {
  Ok = 0,
  PasswordRequired = 1,  // PDF is encrypted and password is missing or wrong
  Error = 2,             // IO error, corrupt PDF, or unsupported OS/runtime
};

class PdfDoc {
 public:
  PdfDoc();
  ~PdfDoc();
  PdfDoc(PdfDoc&&) noexcept;
  PdfDoc& operator=(PdfDoc&&) noexcept;
  PdfDoc(const PdfDoc&) = delete;
  PdfDoc& operator=(const PdfDoc&) = delete;

  // Opens a PDF from a UTF-8 file path. `password` may be empty for unencrypted PDFs.
  // On failure returns an invalid PdfDoc, sets `*status`, and populates `*why` with a
  // concise Chinese reason.
  static PdfDoc open(const std::string& utf8Path, const std::string& password,
                     PdfOpenStatus* status, std::wstring* why,
                     const std::atomic<bool>* cancel = nullptr);

  bool isOpen() const;
  int pageCount() const;
  bool isPasswordProtected() const;

  // Queries 0-based `pageIndex` physical size in PDF points (1/72 inch).
  bool getPageSizePt(int pageIndex, double* outWpt, double* outHpt) const;

  // Renders 0-based `pageIndex` at `dpi` (clamped to 72..600; `maxLongEdgePx <= 0` uses
  // automatic DPI + pixel-budget sizing) into PNG-encoded bytes on an opaque white background.
  bool renderPageToPngBytes(int pageIndex, int dpi, int maxLongEdgePx, std::string* outPng,
                            std::wstring* why,
                            const std::atomic<bool>* cancel = nullptr) const;

  // Renders 0-based `pageIndex` directly to a 3-channel BGR cv::Mat for recognition.
  bool renderPageBgr(int pageIndex, int dpi, int maxLongEdgePx, cv::Mat* outBgr,
                     std::wstring* why,
                     const std::atomic<bool>* cancel = nullptr) const;

  // Batch-renders normalized [0..1] page sub-regions at high DPI (e.g. 600 DPI) using a
  // single FPDF_LoadPage call for adaptive tiny-text supersampling.
  bool renderPageRegionsBgr(int pageIndex, const std::vector<PdfNormRegion>& regions, int dpi,
                            int maxRegionEdgePx, std::vector<cv::Mat>* outCrops,
                            const std::atomic<bool>* cancel = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tr
