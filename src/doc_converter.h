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
#include <atomic>
#include <string>

#include "doc_docx.h"
#include "recognizer.h"

namespace tr {

struct DocConvertOptions {
  PdfOptions pdf;
  bool tryEditableCharts = true;  // attempt bar/line/pie chart data -> native editable Word chart
  int renderDpi = 200;            // DPI for scanned PDFs and chart/image crops
};

// Converts an input PDF or image file into a rich Word (.docx) document at `outDocxPath`.
// Uses `dirs` when OCR or table recognition models are needed (scanned PDFs / images).
// Throws Cancelled or std::runtime_error on failure.
DocWriteStats convertDocumentToDocx(const std::string& inputPath, const std::string& outDocxPath,
                                    const ModelDirs& dirs, const DocConvertOptions& opt,
                                    const ProgressFn& progress = nullptr,
                                    const std::atomic<bool>* cancel = nullptr,
                                    const Recognizer::ProvisionFn& provision = nullptr);

}  // namespace tr
