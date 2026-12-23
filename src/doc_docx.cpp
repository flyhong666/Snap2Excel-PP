#include "doc_docx.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>

#include "minidocx.hpp"
#include "xlsx.h"

namespace tr {
namespace {

constexpr int64_t kEmuPerInch = 914400;

std::string fmtDouble(double v) {
  if (!std::isfinite(v)) return "0";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6g", v);
  return std::string(buf);
}

std::string defaultSeriesHex(size_t idx) {
  static const char* kPalette[] = {
      "4472C4", "ED7D31", "A5A5A5", "FFC000", "5B9BD5", "70AD47", "264478", "9E480E",
  };
  return kPalette[idx % (sizeof(kPalette) / sizeof(kPalette[0]))];
}

std::string sanitizeHexColor(const std::string& hex, size_t fallbackIdx) {
  std::string out;
  for (char c : hex) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'F')) {
      out.push_back(c);
    } else if (c >= 'a' && c <= 'f') {
      out.push_back((char)(c - 'a' + 'A'));
    }
  }
  return (out.size() == 6) ? out : defaultSeriesHex(fallbackIdx);
}

size_t countUtf8CharsDoc(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80 && c > ' ') ++n;
  }
  return n;
}

bool looksLikeDataValueCell(const std::string& s) {
  int digits = 0;
  int nonNum = 0;
  for (unsigned char c : s) {
    if (c <= ' ') continue;
    if (c >= '0' && c <= '9') {
      ++digits;
    } else if (c == '.' || c == '-' || c == '/' || c == ':' || c == '%' || c == ',' || c == '+') {
      // numeric/date punctuation
    } else {
      ++nonNum;
    }
  }
  return digits >= 2 && nonNum == 0;
}

bool looksLikeStructuredHeaderRow(const DocTable& tbl, size_t maxCols) {
  if (tbl.grid.size() < 3 || maxCols < 2) return false;
  const auto& r0 = tbl.grid[0];
  size_t nonEmpty = 0;
  size_t shortCells = 0;
  size_t colonEnding = 0;
  size_t dataValCells = 0;
  for (size_t c = 0; c < r0.size(); ++c) {
    const std::string& s = r0[c];
    if (s.empty()) continue;
    ++nonEmpty;
    const size_t cp = countUtf8CharsDoc(s);
    if (cp <= 14) ++shortCells;
    if (s.back() == ':' || (s.size() >= 3 && s.compare(s.size() - 3, 3, "\xEF\xBC\x9A") == 0)) {
      ++colonEnding;
    }
    if (looksLikeDataValueCell(s)) ++dataValCells;
  }
  if (nonEmpty < 2) return false;
  // Key-value forms (e.g. "姓名 | 张三 | 性别 | 男 | 出生年月 | 1990.05") often have
  // colon-ending labels, empty value cells, or filled numeric/date values on row 0.
  if (colonEnding >= 1 || dataValCells >= 1) return false;
  // If row 0 is a single full-width merged title banner, it's a banner, not a repeating column header.
  if (!tbl.spans.empty() && !tbl.spans[0].empty() &&
      tbl.spans[0][0].colspan >= static_cast<int>(maxCols)) {
    return false;
  }
  // If row 0 has alternating empty cells typical of blank fill-in forms (Label | [blank] | Label | [blank])
  if (maxCols >= 4 && nonEmpty * 2 <= maxCols) return false;
  // If most body rows below row 0 have wide horizontal merges (>= maxCols - 1) while row 0
  // is unmerged across 4+ columns, this is an asymmetric fill-in form rather than a columnar table.
  if (maxCols >= 4 && tbl.spans.size() == tbl.grid.size()) {
    int r0MaxSpan = 1;
    for (const auto& sp : tbl.spans[0]) r0MaxSpan = std::max(r0MaxSpan, sp.colspan);
    if (r0MaxSpan == 1) {
      size_t wideMergedBodyRows = 0;
      const size_t bodyRows = tbl.spans.size() - 1;
      for (size_t r = 1; r < tbl.spans.size(); ++r) {
        int rMax = 1;
        for (const auto& sp : tbl.spans[r]) rMax = std::max(rMax, sp.colspan);
        if (rMax >= static_cast<int>(maxCols) - 1) ++wideMergedBodyRows;
      }
      if (wideMergedBodyRows * 2 >= bodyRows) return false;
    }
  }
  return (shortCells * 4 >= nonEmpty * 3);
}

std::string buildDocxTableXml(const DocTable& tbl, int printableTwips) {
  if (tbl.grid.empty()) return "";
  size_t maxCols = 0;
  for (const auto& r : tbl.grid) maxCols = std::max(maxCols, r.size());
  if (maxCols == 0) return "";

  auto spanAt = [&](size_t r, size_t c) -> CellSpan {
    if (r >= tbl.spans.size() || c >= tbl.spans[r].size()) return {};
    return tbl.spans[r][c];
  };
  auto alignAt = [&](size_t r, size_t c) -> CellAlign {
    if (r >= tbl.aligns.size() || c >= tbl.aligns[r].size()) return CellAlign::Default;
    return tbl.aligns[r][c];
  };

  // Compute proportional column widths in twips against the active section's printable width
  const double widthScale = std::clamp(tbl.widthRatio, 0.55, 1.0);
  const int totalTwips = std::max(4320, static_cast<int>(std::llround(printableTwips * widthScale)));
  const int minColTwips =
      std::min(360, std::max(140, totalTwips / std::max<int>(1, static_cast<int>(maxCols))));
  std::vector<int> colTwips(maxCols, std::max(minColTwips, totalTwips / static_cast<int>(maxCols)));
  if (tbl.colPx.size() == maxCols) {
    double sumPx = 0.0;
    for (double v : tbl.colPx) sumPx += std::max(1.0, v);
    if (sumPx > 1.0) {
      int assigned = 0;
      const int minPropTwips =
          std::min(420, std::max(160, totalTwips / std::max<int>(1, static_cast<int>(maxCols))));
      for (size_t c = 0; c < maxCols; ++c) {
        int w = std::max(
            minPropTwips,
            static_cast<int>(std::round((std::max(1.0, tbl.colPx[c]) / sumPx) * totalTwips)));
        colTwips[c] = w;
        assigned += w;
      }
      if (assigned > 0 && assigned != totalTwips) {
        const double scale = static_cast<double>(totalTwips) / static_cast<double>(assigned);
        for (size_t c = 0; c < maxCols; ++c) {
          colTwips[c] = std::max(minColTwips, static_cast<int>(std::round(colTwips[c] * scale)));
        }
      }
    }
  }
  int sumColTwips = 0;
  for (int w : colTwips) sumColTwips += w;
  if (sumColTwips <= 0) sumColTwips = totalTwips;

  const bool styleHeaderRow = looksLikeStructuredHeaderRow(tbl, maxCols);
  // Adapt cell font size to column density so wide attachment tables avoid excessive vertical wrapping.
  const int cellFontHalfPt = (maxCols >= 11) ? 16 : ((maxCols >= 8) ? 18 : 19);
  const std::string cellSzStr = std::to_string(cellFontHalfPt);

  std::string xml;
  xml += "<w:tbl><w:tblPr>"
         "<w:tblW w:w=\"" + std::to_string(sumColTwips) + "\" w:type=\"dxa\"/>"
         "<w:jc w:val=\"center\"/>"
         "<w:tblLayout w:type=\"fixed\"/>"
         "<w:tblBorders>"
         "<w:top w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"8C8C8C\"/>"
         "<w:left w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"8C8C8C\"/>"
         "<w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"8C8C8C\"/>"
         "<w:right w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"8C8C8C\"/>"
         "<w:insideH w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"8C8C8C\"/>"
         "<w:insideV w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"8C8C8C\"/>"
         "</w:tblBorders>"
         "<w:tblCellMar>"
         "<w:top w:w=\"55\" w:type=\"dxa\"/><w:bottom w:w=\"55\" w:type=\"dxa\"/>"
         "<w:left w:w=\"85\" w:type=\"dxa\"/><w:right w:w=\"85\" w:type=\"dxa\"/>"
         "</w:tblCellMar>"
         "</w:tblPr><w:tblGrid>";
  for (size_t c = 0; c < maxCols; ++c) {
    xml += "<w:gridCol w:w=\"" + std::to_string(colTwips[c]) + "\"/>";
  }
  xml += "</w:tblGrid>";

  for (size_t r = 0; r < tbl.grid.size(); ++r) {
    size_t rowBytes = 0;
    for (const auto& cellText : tbl.grid[r]) rowBytes += cellText.size();
    const bool isHeader = (r == 0 && styleHeaderRow);
    const bool cantSplit = (rowBytes <= 600);

    xml += "<w:tr>";
    if (isHeader || cantSplit) {
      xml += "<w:trPr>";
      if (isHeader) xml += "<w:tblHeader/>";
      if (cantSplit) xml += "<w:cantSplit/>";
      xml += "</w:trPr>";
    }
    size_t c = 0;
    while (c < maxCols) {
      const CellSpan sp = spanAt(r, c);
      if (sp.anchorRow >= 0 && (size_t)sp.anchorRow < r && (size_t)sp.anchorCol == c) {
        // Legitimate vertical continuation of a rowspan anchor in an earlier row.
        const CellSpan anchorSp = spanAt((size_t)sp.anchorRow, (size_t)sp.anchorCol);
        const int cs = std::clamp(anchorSp.colspan, 1, (int)(maxCols - c));
        int wSum = 0;
        for (int k = 0; k < cs; ++k) wSum += colTwips[c + (size_t)k];
        xml += "<w:tc><w:tcPr><w:tcW w:w=\"" + std::to_string(wSum) + "\" w:type=\"dxa\"/>";
        if (cs > 1) xml += "<w:gridSpan w:val=\"" + std::to_string(cs) + "\"/>";
        xml += "<w:vMerge/><w:vAlign w:val=\"center\"/></w:tcPr><w:p/></w:tc>";
        c += (size_t)cs;
        continue;
      }
      if (sp.anchorRow >= 0) {
        // Defensive fallback: any horizontally-covered cell should already have been jumped over
        // by `c += cs` on its anchor. If an inconsistent span matrix lands here, emit a 1-col
        // empty cell so row gridSpan sum ALWAYS equals maxCols in Word.
        xml += "<w:tc><w:tcPr><w:tcW w:w=\"" + std::to_string(colTwips[c]) +
               "\" w:type=\"dxa\"/><w:vAlign w:val=\"center\"/></w:tcPr><w:p/></w:tc>";
        ++c;
        continue;
      }

      const int cs = std::clamp(sp.colspan, 1, (int)(maxCols - c));
      const int rs = std::max(1, sp.rowspan);
      int wSum = 0;
      for (int k = 0; k < cs; ++k) wSum += colTwips[c + (size_t)k];
      const std::string val = (c < tbl.grid[r].size()) ? ooxml::sanitizeXmlText(tbl.grid[r][c]) : "";
      const CellAlign align = alignAt(r, c);

      xml += "<w:tc><w:tcPr><w:tcW w:w=\"" + std::to_string(wSum) + "\" w:type=\"dxa\"/>";
      if (cs > 1) xml += "<w:gridSpan w:val=\"" + std::to_string(cs) + "\"/>";
      if (rs > 1) xml += "<w:vMerge w:val=\"restart\"/>";
      if (isHeader) xml += "<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F2F4F8\"/>";
      xml += "<w:vAlign w:val=\"center\"/></w:tcPr><w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"0\" w:line=\"260\" w:lineRule=\"auto\"/>";
      if (align == CellAlign::Center ||
          (align == CellAlign::Default && (isHeader || cs > 1 || rs > 1))) {
        xml += "<w:jc w:val=\"center\"/>";
      } else if (align == CellAlign::Right) {
        xml += "<w:jc w:val=\"right\"/>";
      } else {
        xml += "<w:jc w:val=\"left\"/>";
      }
      xml += "</w:pPr>";
      if (!val.empty()) {
        xml += "<w:r><w:rPr>";
        if (isHeader) xml += "<w:b/>";
        xml += "<w:rFonts w:ascii=\"Calibri\" w:hAnsi=\"Calibri\" w:eastAsia=\"Microsoft YaHei\"/>"
               "<w:sz w:val=\"" + cellSzStr + "\"/><w:szCs w:val=\"" + cellSzStr + "\"/></w:rPr>";
        size_t pos = 0;
        while (pos <= val.size()) {
          size_t nl = val.find('\n', pos);
          std::string seg = (nl == std::string::npos) ? val.substr(pos) : val.substr(pos, nl - pos);
          if (!seg.empty() && seg.back() == '\r') seg.pop_back();
          if (pos > 0) xml += "<w:br/>";
          xml += "<w:t xml:space=\"preserve\">" + ooxml::xmlEscape(seg) + "</w:t>";
          if (nl == std::string::npos) break;
          pos = nl + 1;
        }
        xml += "</w:r>";
      }
      xml += "</w:p></w:tc>";
      c += (size_t)cs;
    }
    xml += "</w:tr>";
  }
  xml += "</w:tbl><w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"100\"/></w:pPr></w:p>";
  return xml;
}

std::string buildInlineImageParagraphXml(const std::string& relId, int docPrId,
                                         const std::string& name, int64_t cx, int64_t cy) {
  std::string xml;
  xml += "<w:p><w:pPr><w:jc w:val=\"center\"/><w:spacing w:before=\"100\" w:after=\"100\"/></w:pPr>"
         "<w:r><w:drawing>"
         "<wp:inline distT=\"0\" distB=\"0\" distL=\"0\" distR=\"0\" "
         "xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\">"
         "<wp:extent cx=\"" + std::to_string(cx) + "\" cy=\"" + std::to_string(cy) + "\"/>"
         "<wp:effectExtent l=\"0\" t=\"0\" r=\"0\" b=\"0\"/>"
         "<wp:docPr id=\"" + std::to_string(docPrId) + "\" name=\"" + ooxml::xmlEscape(name) + "\"/>"
         "<wp:cNvGraphicFramePr>"
         "<a:graphicFrameLocks xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" noChangeAspect=\"1\"/>"
         "</wp:cNvGraphicFramePr>"
         "<a:graphic xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\">"
         "<a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">"
         "<pic:pic xmlns:pic=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">"
         "<pic:nvPicPr>"
         "<pic:cNvPr id=\"" + std::to_string(docPrId) + "\" name=\"" + ooxml::xmlEscape(name) + "\"/>"
         "<pic:cNvPicPr/>"
         "</pic:nvPicPr>"
         "<pic:blipFill>"
         "<a:blip r:embed=\"" + relId + "\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"/>"
         "<a:stretch><a:fillRect/></a:stretch>"
         "</pic:blipFill>"
         "<pic:spPr>"
         "<a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"" + std::to_string(cx) + "\" cy=\"" + std::to_string(cy) + "\"/></a:xfrm>"
         "<a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom>"
         "</pic:spPr>"
         "</pic:pic>"
         "</a:graphicData>"
         "</a:graphic>"
         "</wp:inline>"
         "</w:drawing></w:r></w:p>";
  return xml;
}

std::string buildInlineChartParagraphXml(const std::string& relId, int docPrId,
                                         const std::string& name, int64_t cx, int64_t cy) {
  std::string xml;
  xml += "<w:p><w:pPr><w:jc w:val=\"center\"/><w:spacing w:before=\"120\" w:after=\"120\"/></w:pPr>"
         "<w:r><w:drawing>"
         "<wp:inline distT=\"0\" distB=\"0\" distL=\"0\" distR=\"0\" "
         "xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\">"
         "<wp:extent cx=\"" + std::to_string(cx) + "\" cy=\"" + std::to_string(cy) + "\"/>"
         "<wp:effectExtent l=\"0\" t=\"0\" r=\"0\" b=\"0\"/>"
         "<wp:docPr id=\"" + std::to_string(docPrId) + "\" name=\"" + ooxml::xmlEscape(name) + "\"/>"
         "<wp:cNvGraphicFramePr/>"
         "<a:graphic xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\">"
         "<a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/chart\">"
         "<c:chart xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" "
         "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" "
         "r:id=\"" + relId + "\"/>"
         "</a:graphicData>"
         "</a:graphic>"
         "</wp:inline>"
         "</w:drawing></w:r></w:p>";
  return xml;
}

// Builds the embedded Excel workbook (.xlsx bytes) backing a native editable Word chart.
std::string buildChartWorkbookBytes(const DocChart& ch) {
  const size_t nCats = ch.categories.size();
  const size_t nSer = ch.series.size();
  std::vector<std::vector<std::string>> grid(nCats + 1, std::vector<std::string>(nSer + 1));
  grid[0][0] = "类别";
  for (size_t s = 0; s < nSer; ++s) {
    grid[0][s + 1] = ch.series[s].name.empty() ? ("系列" + std::to_string(s + 1)) : ch.series[s].name;
  }
  for (size_t i = 0; i < nCats; ++i) {
    grid[i + 1][0] = ch.categories[i];
    for (size_t s = 0; s < nSer; ++s) {
      double v = (i < ch.series[s].values.size()) ? ch.series[s].values[i] : 0.0;
      grid[i + 1][s + 1] = fmtDouble(v);
    }
  }
  XlsxOptions opt;
  opt.smartTypes = true;
  opt.visualStyle = false;
  return buildXlsxBytes(grid, "Sheet1", nullptr, nullptr, opt, nullptr);
}

// Builds standard ECMA-376 DrawingML Chart XML (word/charts/chartN.xml) linked to an
// embedded .xlsx workbook (rId1).
std::string buildChartXml(const DocChart& ch) {
  const size_t nCats = ch.categories.size();
  const size_t nSer = ch.series.size();
  const std::string catRange = "Sheet1!$A$2:$A$" + std::to_string(nCats + 1);

  std::string xml;
  xml += "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
         "<c:chartSpace xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" "
         "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" "
         "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">"
         "<c:lang val=\"zh-CN\"/>"
         "<c:roundedCorners val=\"0\"/>"
         "<c:chart>";

  if (!ch.title.empty()) {
    xml += "<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p>"
           "<a:pPr><a:defRPr sz=\"1200\" b=\"1\">"
           "<a:latin typeface=\"Calibri\"/><a:ea typeface=\"Microsoft YaHei\"/>"
           "</a:defRPr></a:pPr>"
           "<a:r><a:rPr lang=\"zh-CN\" sz=\"1200\" b=\"1\"/>"
           "<a:t>" + ooxml::xmlEscape(ch.title) + "</a:t></a:r>"
           "</a:p></c:rich></c:tx><c:overlay val=\"0\"/></c:title>";
  }
  xml += "<c:autoTitleDeleted val=\"" + std::string(ch.title.empty() ? "1" : "0") + "\"/>";
  xml += "<c:plotArea><c:layout/>";

  auto emitSeries = [&](size_t sIdx, bool isPie) {
    const ChartSeries& ser = ch.series[sIdx];
    const std::string col = ooxml::colName((int)(sIdx + 1));
    const std::string nameRef = "Sheet1!$" + col + "$1";
    const std::string valRef = "Sheet1!$" + col + "$2:$" + col + "$" + std::to_string(nCats + 1);
    const std::string sName = ser.name.empty() ? ("系列" + std::to_string(sIdx + 1)) : ser.name;
    const std::string hex = sanitizeHexColor(ser.hexColor, sIdx);

    xml += "<c:ser><c:idx val=\"" + std::to_string(sIdx) + "\"/><c:order val=\"" +
           std::to_string(sIdx) + "\"/>";
    xml += "<c:tx><c:strRef><c:f>" + nameRef + "</c:f>"
           "<c:strCache><c:ptCount val=\"1\"/><c:pt idx=\"0\"><c:v>" +
           ooxml::xmlEscape(sName) + "</c:v></c:pt></c:strCache></c:strRef></c:tx>";

    if (!isPie) {
      if (ch.type == ChartType::Line) {
        xml += "<c:spPr><a:ln w=\"25400\"><a:solidFill><a:srgbClr val=\"" + hex +
               "\"/></a:solidFill></a:ln></c:spPr>"
               "<c:marker><c:symbol val=\"circle\"/><c:size val=\"5\"/></c:marker>";
      } else {
        xml += "<c:spPr><a:solidFill><a:srgbClr val=\"" + hex + "\"/></a:solidFill></c:spPr>";
      }
    }

    // Categories
    xml += "<c:cat><c:strRef><c:f>" + catRange + "</c:f><c:strCache><c:ptCount val=\"" +
           std::to_string(nCats) + "\"/>";
    for (size_t i = 0; i < nCats; ++i) {
      xml += "<c:pt idx=\"" + std::to_string(i) + "\"><c:v>" +
             ooxml::xmlEscape(ch.categories[i]) + "</c:v></c:pt>";
    }
    xml += "</c:strCache></c:strRef></c:cat>";

    // Values
    xml += "<c:val><c:numRef><c:f>" + valRef + "</c:f><c:numCache><c:formatCode>General</c:formatCode>"
           "<c:ptCount val=\"" + std::to_string(nCats) + "\"/>";
    for (size_t i = 0; i < nCats; ++i) {
      double v = (i < ser.values.size()) ? ser.values[i] : 0.0;
      xml += "<c:pt idx=\"" + std::to_string(i) + "\"><c:v>" + fmtDouble(v) + "</c:v></c:pt>";
    }
    xml += "</c:numCache></c:numRef></c:val>";

    if (ch.type == ChartType::Line) {
      xml += "<c:smooth val=\"0\"/>";
    }
    xml += "</c:ser>";
  };

  if (ch.type == ChartType::Pie) {
    xml += "<c:pieChart><c:varyColors val=\"1\"/>";
    if (nSer > 0) emitSeries(0, true);
    xml += "<c:dLbls><c:showLegendKey val=\"0\"/><c:showVal val=\"0\"/>"
           "<c:showCatName val=\"1\"/><c:showSerName val=\"0\"/><c:showPercent val=\"1\"/>"
           "<c:showBubbleSize val=\"0\"/></c:dLbls>";
    xml += "</c:pieChart>";
  } else if (ch.type == ChartType::Line) {
    xml += "<c:lineChart><c:grouping val=\"standard\"/><c:varyColors val=\"0\"/>";
    for (size_t s = 0; s < nSer; ++s) emitSeries(s, false);
    xml += "<c:dLbls><c:showLegendKey val=\"0\"/><c:showVal val=\"0\"/>"
           "<c:showCatName val=\"0\"/><c:showSerName val=\"0\"/><c:showPercent val=\"0\"/>"
           "<c:showBubbleSize val=\"0\"/></c:dLbls>";
    xml += "<c:axId val=\"1001\"/><c:axId val=\"1002\"/></c:lineChart>";
  } else {
    const char* dir = (ch.type == ChartType::BarHoriz) ? "bar" : "col";
    xml += std::string("<c:barChart><c:barDir val=\"") + dir +
           "\"/><c:grouping val=\"clustered\"/><c:varyColors val=\"0\"/>";
    for (size_t s = 0; s < nSer; ++s) emitSeries(s, false);
    xml += "<c:dLbls><c:showLegendKey val=\"0\"/><c:showVal val=\"1\"/>"
           "<c:showCatName val=\"0\"/><c:showSerName val=\"0\"/><c:showPercent val=\"0\"/>"
           "<c:showBubbleSize val=\"0\"/></c:dLbls>"
           "<c:gapWidth val=\"120\"/>"
           "<c:axId val=\"1001\"/><c:axId val=\"1002\"/></c:barChart>";
  }

  if (ch.type != ChartType::Pie) {
    const char* catPos = (ch.type == ChartType::BarHoriz) ? "l" : "b";
    const char* valPos = (ch.type == ChartType::BarHoriz) ? "b" : "l";
    xml += "<c:catAx><c:axId val=\"1001\"/><c:scaling><c:orientation val=\"minMax\"/></c:scaling>"
           "<c:delete val=\"0\"/><c:axPos val=\"" + std::string(catPos) + "\"/>"
           "<c:majorTickMark val=\"out\"/><c:minorTickMark val=\"none\"/>"
           "<c:tickLblPos val=\"nextTo\"/><c:crossAx val=\"1002\"/>"
           "<c:crosses val=\"autoZero\"/><c:auto val=\"1\"/><c:lblAlgn val=\"ctr\"/>"
           "<c:lblOffset val=\"100\"/></c:catAx>";
    xml += "<c:valAx><c:axId val=\"1002\"/><c:scaling><c:orientation val=\"minMax\"/></c:scaling>"
           "<c:delete val=\"0\"/><c:axPos val=\"" + std::string(valPos) + "\"/>"
           "<c:majorGridlines/><c:numFmt formatCode=\"General\" sourceLinked=\"1\"/>"
           "<c:majorTickMark val=\"out\"/><c:minorTickMark val=\"none\"/>"
           "<c:tickLblPos val=\"nextTo\"/><c:crossAx val=\"1001\"/>"
           "<c:crosses val=\"autoZero\"/><c:crossBetween val=\"between\"/></c:valAx>";
  }

  xml += "</c:plotArea>";
  if (nSer > 1 || ch.type == ChartType::Pie) {
    xml += "<c:legend><c:legendPos val=\"b\"/><c:overlay val=\"0\"/></c:legend>";
  }
  xml += "<c:plotVisOnly val=\"1\"/><c:dispBlanksAs val=\"gap\"/></c:chart>"
         "<c:externalData r:id=\"rId1\"><c:autoUpdate val=\"0\"/></c:externalData>"
         "</c:chartSpace>";
  return xml;
}

}  // namespace

DocWriteStats writeRichDocx(const std::string& outPath, const RichDocument& doc) {
  DocWriteStats stats;
  docx::Document md;

  const double mTopIn = std::clamp(doc.marginTopIn, 0.45, 1.35);
  const double mBotIn = std::clamp(doc.marginBottomIn, 0.45, 1.35);
  const double mLeftIn = std::clamp(doc.marginLeftIn, 0.45, 1.35);
  const double mRightIn = std::clamp(doc.marginRightIn, 0.45, 1.35);
  const int marTopTwip = docx::Inch2Twip(mTopIn);
  const int marBotTwip = docx::Inch2Twip(mBotIn);
  const int marLeftTwip = docx::Inch2Twip(mLeftIn);
  const int marRightTwip = docx::Inch2Twip(mRightIn);

  auto clampPagePt = [](double pt, double fallback) {
    return (pt >= 200.0 && pt <= 2400.0) ? pt : fallback;
  };
  double curPageWPt = clampPagePt(doc.pageWidthPt, 595.28);
  double curPageHPt = clampPagePt(doc.pageHeightPt, 841.89);

  auto calcPrintableTwips = [&](double pwPt) -> int {
    const int pwTwips = static_cast<int>(std::llround(pwPt * 20.0));
    return std::max(4320, pwTwips - marLeftTwip - marRightTwip);
  };
  auto buildSectPrXml = [&](double pwPt, double phPt) -> std::string {
    const int pwTwips = static_cast<int>(std::llround(pwPt * 20.0));
    const int phTwips = static_cast<int>(std::llround(phPt * 20.0));
    const bool landscape = (pwTwips > phTwips);
    std::string s = "<w:p><w:pPr><w:sectPr><w:pgSz w:w=\"" + std::to_string(pwTwips) +
                    "\" w:h=\"" + std::to_string(phTwips) + "\"";
    if (landscape) s += " w:orient=\"landscape\"";
    s += "/><w:pgMar w:top=\"" + std::to_string(marTopTwip) +
         "\" w:right=\"" + std::to_string(marRightTwip) +
         "\" w:bottom=\"" + std::to_string(marBotTwip) +
         "\" w:left=\"" + std::to_string(marLeftTwip) +
         "\" w:header=\"720\" w:footer=\"720\" w:gutter=\"0\"/>"
         "</w:sectPr></w:pPr></w:p>";
    return s;
  };

  int curPrintableTwips = calcPrintableTwips(curPageWPt);

  std::vector<ooxml::ZipEntry> extraEntries;
  std::string extraDocRels;
  std::string extraContentTypes;
  bool hasPng = false;
  bool hasXlsx = false;
  int nextRelId = 10;  // minidocx reserves rId1 (footer), rId2 (settings)
  int nextDocPrId = 1;
  int imageIdx = 0;
  int chartIdx = 0;

  auto appendImageBytes = [&](const std::vector<uint8_t>& png, double widthIn, double heightIn,
                              const std::string& caption) {
    if (png.empty()) return;
    ++imageIdx;
    const std::string relId = "rId" + std::to_string(nextRelId++);
    const std::string mediaPath = "word/media/image" + std::to_string(imageIdx) + ".png";
    const std::string target = "media/image" + std::to_string(imageIdx) + ".png";
    extraEntries.push_back({mediaPath, std::string(reinterpret_cast<const char*>(png.data()), png.size())});
    extraDocRels += "<Relationship Id=\"" + relId +
                    "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" "
                    "Target=\"" + target + "\"/>";
    hasPng = true;

    const double maxImgW = std::max(3.5, static_cast<double>(curPrintableTwips) / 1440.0);
    const double clampedW = std::clamp(widthIn, 1.0, maxImgW);
    const double clampedH = std::clamp(heightIn, 0.6, 8.8);
    const int64_t cx = (int64_t)std::llround(clampedW * kEmuPerInch);
    const int64_t cy = (int64_t)std::llround(clampedH * kEmuPerInch);
    if (!md.AppendRawBodyXml(buildInlineImageParagraphXml(
            relId, nextDocPrId++, "Image " + std::to_string(imageIdx), cx, cy))) {
      throw std::runtime_error("写入 Word 插图 XML 节点失败");
    }
    ++stats.images;

    const std::string cleanCaption = ooxml::sanitizeXmlText(caption);
    if (!cleanCaption.empty()) {
      docx::Paragraph cp = md.AppendParagraph(cleanCaption, 9.5, "Calibri", "Microsoft YaHei");
      cp.SetAlignment(docx::Paragraph::Alignment::Centered);
      cp.SetAfterSpacing(100);
    }
  };

  for (const DocBlock& blk : doc.blocks) {
    switch (blk.kind) {
      case DocBlock::Kind::Paragraph: {
        bool hasRunText = false;
        for (const auto& r : blk.para.runs) {
          if (!ooxml::sanitizeXmlText(r.text).empty()) {
            hasRunText = true;
            break;
          }
        }
        const std::string cleanParaText = ooxml::sanitizeXmlText(blk.para.text);
        if (!hasRunText && cleanParaText.empty()) break;
        docx::Paragraph p = md.AppendParagraph();
        double sz = blk.para.fontSizePt;
        bool bold = blk.para.bold;
        if (blk.para.headingLevel == 1) {
          sz = std::max(sz, 16.0);
          bold = true;
          p.SetBeforeSpacing(blk.para.spaceBeforePt >= 0.0
                                 ? static_cast<int>(std::llround(blk.para.spaceBeforePt * 20.0))
                                 : 200);
          p.SetAfterSpacing(blk.para.spaceAfterPt >= 0.0
                                ? static_cast<int>(std::llround(blk.para.spaceAfterPt * 20.0))
                                : 120);
          ++stats.headings;
        } else if (blk.para.headingLevel == 2) {
          sz = std::max(sz, 13.5);
          bold = true;
          p.SetBeforeSpacing(blk.para.spaceBeforePt >= 0.0
                                 ? static_cast<int>(std::llround(blk.para.spaceBeforePt * 20.0))
                                 : 160);
          p.SetAfterSpacing(blk.para.spaceAfterPt >= 0.0
                                ? static_cast<int>(std::llround(blk.para.spaceAfterPt * 20.0))
                                : 80);
          ++stats.headings;
        } else if (blk.para.headingLevel == 3) {
          sz = std::max(sz, 11.5);
          bold = true;
          p.SetBeforeSpacing(blk.para.spaceBeforePt >= 0.0
                                 ? static_cast<int>(std::llround(blk.para.spaceBeforePt * 20.0))
                                 : 120);
          p.SetAfterSpacing(blk.para.spaceAfterPt >= 0.0
                                ? static_cast<int>(std::llround(blk.para.spaceAfterPt * 20.0))
                                : 60);
          ++stats.headings;
        } else {
          if (sz <= 0.0) sz = 10.5;
          if (blk.para.spaceBeforePt >= 0.0) {
            p.SetBeforeSpacing(static_cast<int>(std::llround(blk.para.spaceBeforePt * 20.0)));
          }
          p.SetAfterSpacing(blk.para.spaceAfterPt >= 0.0
                                ? static_cast<int>(std::llround(blk.para.spaceAfterPt * 20.0))
                                : 70);
          const double mult = (blk.para.lineSpacingMult > 0.5) ? blk.para.lineSpacingMult : 1.25;
          p.SetLineSpacingLines(mult);
          ++stats.paragraphs;
        }

        if (blk.para.align == CellAlign::Center) {
          p.SetAlignment(docx::Paragraph::Alignment::Centered);
        } else if (blk.para.align == CellAlign::Right) {
          p.SetAlignment(docx::Paragraph::Alignment::Right);
        } else if (blk.para.justify && blk.para.headingLevel == 0) {
          p.SetAlignment(docx::Paragraph::Alignment::Justified);
        } else {
          p.SetAlignment(docx::Paragraph::Alignment::Left);
        }

        const double charTwips = std::clamp(sz, 8.0, 22.0) * 20.0;
        if (blk.para.leftIndentChars > 0.05) {
          p.SetLeftIndent(static_cast<int>(std::llround(blk.para.leftIndentChars * charTwips)));
          p.SetLeftIndentChars(blk.para.leftIndentChars);
        }
        if (blk.para.firstLineChars > 0.05) {
          p.SetFirstLine(static_cast<int>(std::llround(blk.para.firstLineChars * charTwips)));
          p.SetFirstLineChars(blk.para.firstLineChars);
        } else if (blk.para.firstLineChars < -0.05) {
          const double hangChars = -blk.para.firstLineChars;
          p.SetHanging(static_cast<int>(std::llround(hangChars * charTwips)));
          p.SetHangingChars(hangChars);
        }

        auto emitStyledText = [&](const std::string& rawText, double runSz, bool runBold,
                                  bool runItalic, bool runUnderline, const std::string& hexColor) {
          const double effSz = (runSz > 0.0) ? runSz : sz;
          unsigned int styleBits = 0;
          if (runBold) styleBits |= static_cast<unsigned int>(docx::Run::Bold);
          if (runItalic) styleBits |= static_cast<unsigned int>(docx::Run::Italic);
          if (runUnderline) styleBits |= static_cast<unsigned int>(docx::Run::Underline);

          size_t pos = 0;
          while (pos <= rawText.size()) {
            size_t nl = rawText.find('\n', pos);
            std::string seg = (nl == std::string::npos) ? rawText.substr(pos)
                                                        : rawText.substr(pos, nl - pos);
            if (!seg.empty() && seg.back() == '\r') seg.pop_back();
            docx::Run run = p.AppendRun(seg, effSz, "Calibri", "Microsoft YaHei");
            if (styleBits != 0) {
              run.SetFontStyle(static_cast<docx::Run::FontStyle>(styleBits));
            }
            if (hexColor.size() == 6) {
              run.SetFontColor(hexColor);
            }
            if (nl != std::string::npos) run.AppendLineBreak();
            if (nl == std::string::npos) break;
            pos = nl + 1;
          }
        };

        if (hasRunText) {
          for (const auto& r : blk.para.runs) {
            const std::string cleanRun = ooxml::sanitizeXmlText(r.text);
            if (cleanRun.empty()) continue;
            double runSz = (r.fontSizePt > 0.0) ? r.fontSizePt : sz;
            if (blk.para.headingLevel > 0) runSz = std::max(runSz, sz);
            const bool runBold = (blk.para.headingLevel > 0) ? true : r.bold;
            emitStyledText(cleanRun, runSz, runBold, r.italic, r.underline, r.hexColor);
          }
        } else {
          emitStyledText(cleanParaText, sz, bold, false, false, "");
        }
        break;
      }

      case DocBlock::Kind::Table: {
        std::string tblXml = buildDocxTableXml(blk.table, curPrintableTwips);
        if (!tblXml.empty()) {
          if (!md.AppendRawBodyXml(tblXml)) {
            throw std::runtime_error("写入 Word 表格 XML 节点失败");
          }
          ++stats.tables;
        }
        break;
      }

      case DocBlock::Kind::Image: {
        appendImageBytes(blk.image.pngBytes, blk.image.widthIn, blk.image.heightIn,
                         blk.image.caption);
        break;
      }

      case DocBlock::Kind::Chart: {
        const DocChart& ch = blk.chart;
        const bool canEmitNative =
            ch.confidence >= 0.55 && ch.categories.size() >= 2 && !ch.series.empty();
        if (canEmitNative) {
          ++chartIdx;
          const std::string relId = "rId" + std::to_string(nextRelId++);
          const std::string chartPart = "word/charts/chart" + std::to_string(chartIdx) + ".xml";
          const std::string chartRelsPart =
              "word/charts/_rels/chart" + std::to_string(chartIdx) + ".xml.rels";
          const std::string embedFile =
              "Microsoft_Excel_Worksheet" + std::to_string(chartIdx) + ".xlsx";
          const std::string embedPart = "word/embeddings/" + embedFile;

          extraEntries.push_back({chartPart, buildChartXml(ch)});
          extraEntries.push_back({embedPart, buildChartWorkbookBytes(ch)});
          const std::string chartRels =
              "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
              "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
              "<Relationship Id=\"rId1\" "
              "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/package\" "
              "Target=\"../embeddings/" + embedFile + "\"/>"
              "</Relationships>";
          extraEntries.push_back({chartRelsPart, chartRels});

          extraDocRels += "<Relationship Id=\"" + relId +
                          "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart\" "
                          "Target=\"charts/chart" + std::to_string(chartIdx) + ".xml\"/>";
          extraContentTypes += "<Override PartName=\"/" + chartPart +
                               "\" ContentType=\"application/vnd.openxmlformats-officedocument.drawingml.chart+xml\"/>";
          hasXlsx = true;

          const double maxChartW = std::max(3.5, static_cast<double>(curPrintableTwips) / 1440.0);
          const double clampedW = std::clamp(ch.widthIn, 2.5, maxChartW);
          const double clampedH = std::clamp(ch.heightIn, 2.0, 5.2);
          const int64_t cx = (int64_t)std::llround(clampedW * kEmuPerInch);
          const int64_t cy = (int64_t)std::llround(clampedH * kEmuPerInch);
          if (!md.AppendRawBodyXml(buildInlineChartParagraphXml(
                  relId, nextDocPrId++, "Chart " + std::to_string(chartIdx), cx, cy))) {
            throw std::runtime_error("写入 Word 图表 XML 节点失败");
          }
          ++stats.editableCharts;
        } else if (!ch.fallbackPng.empty()) {
          appendImageBytes(ch.fallbackPng, ch.widthIn, ch.heightIn, ch.title);
        }
        break;
      }

      case DocBlock::Kind::PageBreak: {
        const double nextW = (blk.nextPageWidthPt >= 200.0 && blk.nextPageWidthPt <= 2400.0)
                                 ? blk.nextPageWidthPt
                                 : curPageWPt;
        const double nextH = (blk.nextPageHeightPt >= 200.0 && blk.nextPageHeightPt <= 2400.0)
                                 ? blk.nextPageHeightPt
                                 : curPageHPt;
        const bool sizeChanged =
            (std::fabs(nextW - curPageWPt) > 36.0 || std::fabs(nextH - curPageHPt) > 36.0);
        if (sizeChanged) {
          if (!md.AppendRawBodyXml(buildSectPrXml(curPageWPt, curPageHPt))) {
            throw std::runtime_error("写入 Word 分节符 XML 节点失败");
          }
          curPageWPt = nextW;
          curPageHPt = nextH;
          curPrintableTwips = calcPrintableTwips(curPageWPt);
        } else {
          docx::Paragraph bp = md.AppendParagraph();
          bp.AppendPageBreak();
        }
        ++stats.pages;
        break;
      }
    }
  }

  // Finalize the trailing document section with the active page size, orientation, and margins.
  docx::Section sec = md.LastSection();
  if (sec) {
    const int pwTwips = static_cast<int>(std::llround(curPageWPt * 20.0));
    const int phTwips = static_cast<int>(std::llround(curPageHPt * 20.0));
    if (pwTwips > phTwips) {
      sec.SetPageSize(phTwips, pwTwips);
      sec.SetPageOrient(docx::Section::Orientation::Landscape);
    } else {
      sec.SetPageSize(pwTwips, phTwips);
    }
    sec.SetPageMargin(marTopTwip, marBotTwip, marLeftTwip, marRightTwip);
  }
  // Assemble the complete OOXML .docx package from minidocx's serialized DOM + media/chart parts
  const std::string rootRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
      "<Relationship Id=\"rId1\" "
      "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" "
      "Target=\"word/document.xml\"/>"
      "</Relationships>";

  const std::string docRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
      "<Relationship Id=\"rId2\" "
      "Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings\" "
      "Target=\"settings.xml\"/>" +
      extraDocRels + "</Relationships>";

  std::string contentTypes =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
      "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
      "<Default Extension=\"xml\" ContentType=\"application/xml\"/>";
  if (hasPng) {
    contentTypes += "<Default Extension=\"png\" ContentType=\"image/png\"/>";
  }
  if (hasXlsx) {
    contentTypes +=
        "<Default Extension=\"xlsx\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\"/>";
  }
  contentTypes +=
      "<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>"
      "<Override PartName=\"/word/settings.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml\"/>" +
      extraContentTypes + "</Types>";

  std::vector<ooxml::ZipEntry> entries;
  entries.reserve(5 + extraEntries.size());
  entries.push_back({"[Content_Types].xml", contentTypes});
  entries.push_back({"_rels/.rels", rootRels});
  entries.push_back({"word/_rels/document.xml.rels", docRels});
  entries.push_back({"word/document.xml", md.GetDocumentXml()});
  entries.push_back({"word/settings.xml", md.GetSettingsXml()});
  for (auto& e : extraEntries) entries.push_back(std::move(e));

  ooxml::writeZipFile(outPath, entries);
  return stats;
}

}  // namespace tr
