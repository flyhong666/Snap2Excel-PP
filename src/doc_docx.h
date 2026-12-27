#pragma once
// Rich Word (.docx) document writer powered by minidocx + pugixml, cleanly separated
// from the Excel (.xlsx) export module:
//   - Styled headings, body paragraphs, alignment, page breaks
//   - Native Word tables (merged cells, header shading, per-cell alignment, borders)
//   - High-DPI inline PNG images (word/media/imageN.png)
//   - Native editable Word charts (word/charts/chartN.xml + embedded OOXML chart data
//     workbook word/embeddings/Microsoft_Excel_WorksheetN.xlsx) supporting Bar,
//     Horizontal Bar, Line, and Pie charts.
#include <cstdint>
#include <string>
#include <vector>

#include "ooxml_common.h"

namespace tr {

enum class ChartType {
  Bar = 0,       // Clustered vertical column chart (柱状图)
  BarHoriz = 1,  // Clustered horizontal bar chart (条形图)
  Line = 2,      // Line chart (折线图)
  Pie = 3,       // Pie chart (饼图)
};

struct ChartSeries {
  std::string name;
  std::vector<double> values;
  std::string hexColor;  // optional 6-char RGB hex without '#', e.g. "4472C4"
};

struct DocChart {
  ChartType type = ChartType::Bar;
  std::string title;
  std::vector<std::string> categories;
  std::vector<ChartSeries> series;
  double widthIn = 5.6;
  double heightIn = 3.4;
  std::vector<uint8_t> fallbackPng;  // high-DPI crop if confidence is low
  double confidence = 0.0;           // >= 0.55 => emit editable native Word chart
};

struct DocImage {
  std::vector<uint8_t> pngBytes;
  int pixelW = 0;
  int pixelH = 0;
  double widthIn = 5.4;
  double heightIn = 3.4;
  std::string caption;
};

struct DocFormula {
  std::string latex;
  bool display = true;
  std::vector<uint8_t> fallbackPng;
  double widthIn = 3.2;
  double heightIn = 0.7;
};

struct DocRun {
  std::string text;
  double fontSizePt = 0.0;  // 0 = inherit paragraph fontSizePt
  bool bold = false;
  bool italic = false;
  bool underline = false;
  std::string hexColor;  // optional 6-char RGB hex without '#', e.g. "1F4E79"
};

struct DocParagraph {
  std::string text;
  std::vector<DocRun> runs;  // optional per-run styling; falls back to `text` when empty
  int headingLevel = 0;  // 0 = normal body, 1 = H1, 2 = H2, 3 = H3
  double fontSizePt = 10.5;
  bool bold = false;
  CellAlign align = CellAlign::Left;
  bool justify = false;          // true => Word Justified (w:jc w:val="both") for full-width body
  double leftIndentChars = 0.0;  // > 0 => paragraph left indent in chars
  double firstLineChars = 0.0;   // > 0 => first-line indent; < 0 => hanging indent
  double spaceBeforePt = -1.0;   // >= 0 overrides default before-paragraph spacing
  double spaceAfterPt = -1.0;    // >= 0 overrides default after-paragraph spacing
  double lineSpacingMult = 0.0;  // > 0 overrides default line spacing multiplier
};

struct DocTable {
  std::vector<std::vector<std::string>> grid;
  std::vector<std::vector<CellSpan>> spans;
  std::vector<std::vector<CellAlign>> aligns;
  std::vector<double> colPx;
  std::vector<double> rowPx;
  double widthRatio = 1.0;  // table width relative to page printable width (0.45..1.0)
};

struct DocBlock {
  enum class Kind {
    Paragraph = 0,
    Table = 1,
    Image = 2,
    Chart = 3,
    PageBreak = 4,
    Formula = 5,
  };
  Kind kind = Kind::Paragraph;
  DocParagraph para;
  DocTable table;
  DocImage image;
  DocChart chart;
  DocFormula formula;
  double nextPageWidthPt = 0.0;   // optional next-page width for PageBreak section switching
  double nextPageHeightPt = 0.0;  // optional next-page height for PageBreak section switching
};

struct RichDocument {
  std::string title;
  double pageWidthPt = 595.28;   // A4 portrait width in points (72 pt/in)
  double pageHeightPt = 841.89;  // A4 portrait height in points
  double marginTopIn = 0.85;
  double marginBottomIn = 0.85;
  double marginLeftIn = 0.85;
  double marginRightIn = 0.85;
  std::vector<DocBlock> blocks;
};
struct DocWriteStats {
  int paragraphs = 0;
  int headings = 0;
  int tables = 0;
  int editableCharts = 0;
  int formulas = 0;
  int images = 0;
  int pages = 1;
};

// Writes `doc` to `outPath` (.docx) using minidocx + OOXML DrawingML chart/media extensions.
// Throws std::runtime_error on I/O or XML serialization failure.
DocWriteStats writeRichDocx(const std::string& outPath, const RichDocument& doc);

}  // namespace tr
