#pragma once
// Complex Document (PDF / Image) -> Word (.docx) converter.
//
// Reconstructs mixed-element pages containing headings, body paragraphs, native Word tables,
// high-DPI embedded figures, and—when structured chart data can be reliably extracted—native
// editable Word charts backed by embedded Excel workbooks.
//
// Electronic PDFs use PDFium's text layer + vector path/image object inspection first;
// scanned PDFs and standalone images automatically fall back to PP-OCRv6 + OpenCV layout
// segmentation + Snap2Excel-PP table recognition.
#include <opencv2/core.hpp>

#include <atomic>
#include <string>
#include <vector>

#include "doc_docx.h"
#include "recognizer.h"

namespace tr {

enum class DocVlmMode : uint8_t {
  Off = 0,     // Never invoke MinerU VLM during Word conversion
  Auto = 1,    // RAM-gated opportunistic VLM assist on failing formulas, degraded OCR blocks, & charts
  Always = 2,  // Prefer MinerU VLM on formulas, low-conf text blocks, and charts whenever installed
};

enum class DocSpreadSplitMode : uint8_t {
  Off = 0,     // Never split wide landscape scans
  Auto = 1,    // Auto-detect and split scanned two-page book spreads along the center spine gutter
  Always = 2,  // Always split wide landscape pages (W >= 1.22*H) into left & right pages
};

// Normalized [0, 1] user-curated or auto-detected layout region for a single page.
// Used by the GUI visual layout editor (P3) to override automatic layout segmentation.
struct DocLayoutBox {
  int pageIndex = 0;  // 0-based PDF page index (0 for standalone images)
  double x0 = 0.0;    // normalized [0, 1]
  double y0 = 0.0;
  double x1 = 0.0;
  double y1 = 0.0;
  // Supported kinds: "text", "title", "table", "formula", "image", "chart", "ignore"
  std::string kind = "text";
  int readingOrder = -1;
};

struct DocConvertOptions {
  PdfOptions pdf;
  bool tryEditableCharts = true;  // attempt bar/line/pie chart data -> native editable Word chart
  int renderDpi = 200;            // DPI for scanned PDFs and chart/image crops
  DocVlmMode vlmMode = DocVlmMode::Auto;
  DocSpreadSplitMode spreadSplit = DocSpreadSplitMode::Auto;
  bool nativeLists = true;        // emit native Word <w:numPr> lists for bullets & numbered lists
  std::vector<DocLayoutBox> layoutOverrides;  // optional per-page user-edited layout regions
};

// Runs fast page-level layout detection (PP-DocLayoutV4 / morphological fallback) on a rendered
// BGR page image and returns normalized DocLayoutBox items for interactive GUI proofreading.
std::vector<DocLayoutBox> detectDocumentPageLayout(const cv::Mat& pageBgr, const ModelDirs& dirs,
                                                   int pageIndex = 0,
                                                   const std::atomic<bool>* cancel = nullptr);

// Deterministic contextual OCR post-correction (file extensions, CJK bracket pairing, checkbox
// glyphs, digit/letter year confusions). Exposed for direct unit testing.
std::string correctScannedOcrText(const std::string& raw);

// Converts an input PDF or image file into a rich Word (.docx) document at `outDocxPath`.
// Uses `dirs` when OCR or table recognition models are needed (scanned PDFs / images).
// Throws Cancelled or std::runtime_error on failure.
DocWriteStats convertDocumentToDocx(const std::string& inputPath, const std::string& outDocxPath,
                                    const ModelDirs& dirs, const DocConvertOptions& opt,
                                    const ProgressFn& progress = nullptr,
                                    const std::atomic<bool>* cancel = nullptr,
                                    const Recognizer::ProvisionFn& provision = nullptr);

}  // namespace tr
