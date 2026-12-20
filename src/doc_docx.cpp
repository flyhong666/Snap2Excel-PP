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

std::string buildDocxTableXml(const DocTable& tbl) {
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

  // Compute proportional column widths in twips (total printable width = 9000 twips ~ 6.25 in)
  const int totalTwips = 9000;
  const int minColTwips = std::min(360, std::max(120, totalTwips / std::max<int>(1, (int)maxCols)));
  std::vector<int> colTwips(maxCols, std::max(minColTwips, totalTwips / (int)maxCols));
  if (tbl.colPx.size() == maxCols) {
    double sumPx = 0.0;
    for (double v : tbl.colPx) sumPx += std::max(1.0, v);
    if (sumPx > 1.0) {
      int assigned = 0;
      const int minPropTwips = std::min(420, std::max(140, totalTwips / std::max<int>(1, (int)maxCols)));
      for (size_t c = 0; c < maxCols; ++c) {
        int w = std::max(minPropTwips,
                         (int)std::round((std::max(1.0, tbl.colPx[c]) / sumPx) * totalTwips));
        colTwips[c] = w;
        assigned += w;
      }
      if (assigned > 0 && assigned != totalTwips) {
        double scale = (double)totalTwips / (double)assigned;
        for (size_t c = 0; c < maxCols; ++c) {
          colTwips[c] = std::max(minColTwips, (int)std::round(colTwips[c] * scale));
        }
      }
    }
  }
  int sumColTwips = 0;
  for (int w : colTwips) sumColTwips += w;
  if (sumColTwips <= 0) sumColTwips = totalTwips;

  std::string xml;
  xml += "<w:tbl><w:tblPr>"
         "<w:tblW w:w=\"" + std::to_string(sumColTwips) + "\" w:type=\"dxa\"/>"
         "<w:jc w:val=\"center\"/>"
         "<w:tblBorders>"
         "<w:top w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BFBFBF\"/>"
         "<w:left w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BFBFBF\"/>"
         "<w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BFBFBF\"/>"
         "<w:right w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BFBFBF\"/>"
         "<w:insideH w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BFBFBF\"/>"
         "<w:insideV w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BFBFBF\"/>"
         "</w:tblBorders>"
         "<w:tblCellMar>"
         "<w:top w:w=\"60\" w:type=\"dxa\"/><w:bottom w:w=\"60\" w:type=\"dxa\"/>"
         "<w:left w:w=\"100\" w:type=\"dxa\"/><w:right w:w=\"100\" w:type=\"dxa\"/>"
         "</w:tblCellMar>"
         "</w:tblPr><w:tblGrid>";
  for (size_t c = 0; c < maxCols; ++c) {
    xml += "<w:gridCol w:w=\"" + std::to_string(colTwips[c]) + "\"/>";
  }
  xml += "</w:tblGrid>";

  for (size_t r = 0; r < tbl.grid.size(); ++r) {
    xml += "<w:tr>";
    if (r == 0) xml += "<w:trPr><w:tblHeader/></w:trPr>";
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
      if (r == 0) xml += "<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"EDF2F7\"/>";
      xml += "<w:vAlign w:val=\"center\"/></w:tcPr><w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"0\"/>";
      if (align == CellAlign::Center || (align == CellAlign::Default && (cs > 1 || rs > 1 || r == 0))) {
        xml += "<w:jc w:val=\"center\"/>";
      } else if (align == CellAlign::Right) {
        xml += "<w:jc w:val=\"right\"/>";
      } else if (align == CellAlign::Left) {
        xml += "<w:jc w:val=\"left\"/>";
      }
      xml += "</w:pPr>";
      if (!val.empty()) {
        xml += "<w:r><w:rPr>";
        if (r == 0) xml += "<w:b/>";
        xml += "<w:rFonts w:ascii=\"Calibri\" w:hAnsi=\"Calibri\" w:eastAsia=\"Microsoft YaHei\"/>"
               "<w:sz w:val=\"19\"/><w:szCs w:val=\"19\"/></w:rPr>";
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
  xml += "</w:tbl><w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"120\"/></w:pPr></w:p>";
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

  // Configure A4 page with clean 1-inch margins
  docx::Section sec = md.FirstSection();
  if (sec) {
    sec.SetPageSize(docx::Inch2Twip(8.27), docx::Inch2Twip(11.69));
    sec.SetPageMargin(docx::Inch2Twip(0.9), docx::Inch2Twip(0.9),
                      docx::Inch2Twip(0.95), docx::Inch2Twip(0.95));
  }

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

    const double clampedW = std::clamp(widthIn, 1.0, 6.3);
    const double clampedH = std::clamp(heightIn, 0.6, 8.5);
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
          p.SetBeforeSpacing(200);
          p.SetAfterSpacing(100);
          ++stats.headings;
        } else if (blk.para.headingLevel == 2) {
          sz = std::max(sz, 13.5);
          bold = true;
          p.SetBeforeSpacing(160);
          p.SetAfterSpacing(80);
          ++stats.headings;
        } else if (blk.para.headingLevel == 3) {
          sz = std::max(sz, 11.5);
          bold = true;
          p.SetBeforeSpacing(120);
          p.SetAfterSpacing(60);
          ++stats.headings;
        } else {
          if (sz <= 0.0) sz = 10.5;
          p.SetAfterSpacing(80);
          p.SetLineSpacingLines(1.15);
          ++stats.paragraphs;
        }

        if (blk.para.align == CellAlign::Center) {
          p.SetAlignment(docx::Paragraph::Alignment::Centered);
        } else if (blk.para.align == CellAlign::Right) {
          p.SetAlignment(docx::Paragraph::Alignment::Right);
        } else {
          p.SetAlignment(docx::Paragraph::Alignment::Left);
        }

        if (blk.para.leftIndentChars > 0.05) {
          p.SetLeftIndentChars(blk.para.leftIndentChars);
        }
        if (blk.para.firstLineChars > 0.05) {
          p.SetFirstLineChars(blk.para.firstLineChars);
        } else if (blk.para.firstLineChars < -0.05) {
          p.SetHangingChars(-blk.para.firstLineChars);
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
        std::string tblXml = buildDocxTableXml(blk.table);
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

          const double clampedW = std::clamp(ch.widthIn, 2.5, 6.2);
          const double clampedH = std::clamp(ch.heightIn, 2.0, 5.0);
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
        docx::Paragraph bp = md.AppendParagraph();
        bp.AppendPageBreak();
        ++stats.pages;
        break;
      }
    }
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
