#pragma once
// Native text-layer & vector-geometry table extractor for electronic PDFs.
//
// Exposes two cleanly separated interfaces:
//   1. Spreadsheet (.xlsx) pipeline: `extractPdfTextTables` + `inspectPdfPagesLayout`
//      Extracts genuine tables only (rejecting multi-column prose) across a page range.
//   2. Word (.docx) document pipeline: `extractPdfSinglePageTablesLocked`
//      Extracts per-page tables paired 1-to-1 with their exact [0..1] displayed bounding
//      boxes on an already-open PDFium page without cross-page merging.
#include <string>
#include <vector>

#include "ooxml_common.h"

namespace tr {

struct PdfTextTable {
  std::vector<std::vector<std::string>> grid;
  std::vector<std::vector<CellSpan>> spans;    // empty when no merged cells exist
  std::vector<std::vector<CellAlign>> aligns;  // optional per-cell alignment inferred from geometry
  std::vector<double> colPx;                   // proportional column widths (points)
  std::vector<double> rowPx;                   // proportional row heights (points)
  int pageStart = 0;                           // 1-based first source page
  int pageEnd = 0;                             // 1-based last source page
  bool isBankStatement = false;                // true when reconstructed by bank-statement rules
};

// Normalized [0..1] top-down displayed page rectangle of a detected table region.
struct PdfNormRect {
  double x0 = 0.0;
  double y0 = 0.0;
  double x1 = 0.0;
  double y1 = 0.0;
};

// One single-page table paired with its exact normalized [0..1] displayed bounding box.
struct PdfPageExtractedTable {
  PdfTextTable table;
  PdfNormRect box;
};

// Fast electronic-PDF page layout summary used by the rasterized table recognizer
// to crop actual table regions (excluding surrounding prose) and skip prose-only pages.
struct PdfPageLayoutInfo {
  bool hasTextLayer = false;
  std::vector<PdfNormRect> tableBoxes;  // detected table regions in [0..1] displayed page coords
  int nonTableTextLines = 0;            // text lines outside all tableBoxes
};

std::vector<PdfPageLayoutInfo> inspectPdfPagesLayout(const std::string& utf8Path,
                                                     const std::string& password,
                                                     const std::vector<int>& pages0Based);

// Extracts all structured tables on a single open FPDF_PAGE (caller must hold pdfiumMutex()).
// Coordinates in `out` boxes are normalized [0..1] in displayed (post-/Rotate, post-/CropBox) space.
void extractPdfSinglePageTablesLocked(void* fpdfPageHandle, int pageNum1Based,
                                      std::vector<PdfPageExtractedTable>* out);

// Attempts to build clean tables from the PDF text layer for spreadsheet (.xlsx) export.
// `pageRange` uses 1-based syntax ("1-5,8", "2-", empty = all pages).
// Returns true only when at least one text-layer table was reconstructed.
bool extractPdfTextTables(const std::string& utf8Path, const std::string& password,
                          const std::string& pageRange, std::vector<PdfTextTable>* out,
                          std::wstring* why = nullptr, bool mergePages = true,
                          bool stripPageNoise = true);

}  // namespace tr
