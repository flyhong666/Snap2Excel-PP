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
  double leftIndentChars = 0.0;  // > 0 => paragraph left indent in chars
  double firstLineChars = 0.0;   // > 0 => first-line indent; < 0 => hanging indent
};

struct DocTable {
  std::vector<std::vector<std::string>> grid;
  std::vector<std::vector<CellSpan>> spans;
  std::vector<std::vector<CellAlign>> aligns;
  std::vector<double> colPx;
  std::vector<double> rowPx;
};

struct DocBlock {
  enum class Kind {
    Paragraph = 0,
    Table = 1,
    Image = 2,
    Chart = 3,
    PageBreak = 4,
  };
  Kind kind = Kind::Paragraph;
  DocParagraph para;
  DocTable table;
  DocImage image;
  DocChart chart;
};

struct RichDocument {
  std::string title;
  std::vector<DocBlock> blocks;
};

struct DocWriteStats {
  int paragraphs = 0;
  int headings = 0;
  int tables = 0;
  int editableCharts = 0;
  int images = 0;
  int pages = 1;
};

// Writes `doc` to `outPath` (.docx) using minidocx + OOXML DrawingML chart/media extensions.
// Throws std::runtime_error on I/O or XML serialization failure.
DocWriteStats writeRichDocx(const std::string& outPath, const RichDocument& doc);

}  // namespace tr
