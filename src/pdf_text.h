#pragma once
// PDF text-layer table extraction via Google PDFium.
//
// Bank statements exported by online-banking apps are "electronic" PDFs whose
// transaction tables are real text (with an embedded ToUnicode/CID font layer),
// not pixels. OCR-ing a rasterised page loses full-width punctuation, exact
// spacing and line-wrapping, so for such documents we read the text layer
// directly and reconstruct the table geometry. Scanned/printed statements have
// no text layer and return `false` here so the caller falls back to OCR.
#include <string>
#include <vector>

#include "xlsx.h"

namespace tr {

// One reconstructed, clean electronic-PDF table (header row + data rows, repeated
// page headers / page footers / watermarks already removed across pages).
struct PdfTextTable {
  std::vector<std::vector<std::string>> grid;
  std::vector<std::vector<CellSpan>> spans;  // optional merge metadata (empty = no merges)
  std::vector<double> colPx;                 // column widths (page points) for XLSX layout
  std::vector<double> rowPx;                 // optional row heights (page points)
  int pageStart = 0;                         // 1-based first source page
  int pageEnd = 0;                           // 1-based last source page
};

// Normalized [0..1] top-down page rectangle of a detected table region.
struct PdfNormRect {
  double x0 = 0.0;
  double y0 = 0.0;
  double x1 = 0.0;
  double y1 = 0.0;
};

// Fast electronic-PDF page layout summary used by the rasterized table recognizer
// to crop actual table regions (excluding surrounding prose) and skip prose-only pages.
struct PdfPageLayoutInfo {
  bool hasTextLayer = false;
  std::vector<PdfNormRect> tableBoxes;  // detected table regions in [0..1] page coords
  int nonTableTextLines = 0;            // text lines outside all tableBoxes
};

std::vector<PdfPageLayoutInfo> inspectPdfPagesLayout(const std::string& utf8Path,
                                                     const std::string& password,
                                                     const std::vector<int>& pages0Based);

// Attempts to build clean tables from the PDF text layer. `pageRange` uses the
// same 1-based syntax as the OCR path ("1-5,8", "2-", empty = all pages).
// Returns true only when at least one text-layer table was reconstructed; on
// false the caller must fall back to rendering + OCR (e.g. scanned PDFs).
bool extractPdfTextTables(const std::string& utf8Path, const std::string& password,
                          const std::string& pageRange, std::vector<PdfTextTable>* out,
                          std::wstring* why);

}  // namespace tr
