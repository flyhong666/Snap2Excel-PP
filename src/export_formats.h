#pragma once
// Additional table export formats: Markdown (.md), Plain Text (.txt/.tsv), and Word (.docx).
// Reuses xlsx_detail::writeZipFile and xlsx_detail::xmlEscape from xlsx.h so zero extra
// dependencies are required.
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

#include "win_path.h"
#include "xlsx.h"

namespace tr {

enum class ExportFormat {
  Xlsx = 0,
  Docx = 1,
  Markdown = 2,
  PlainText = 3,
};

inline ExportFormat detectExportFormat(const std::string& path) {
  const size_t dot = path.find_last_of('.');
  if (dot == std::string::npos) return ExportFormat::Xlsx;
  std::string ext = path.substr(dot + 1);
  for (char& c : ext) c = (char)std::tolower((unsigned char)c);
  if (ext == "docx") return ExportFormat::Docx;
  if (ext == "md" || ext == "markdown") return ExportFormat::Markdown;
  if (ext == "txt" || ext == "tsv") return ExportFormat::PlainText;
  return ExportFormat::Xlsx;
}

namespace export_detail {

inline void writeUtf8File(const std::string& path, const std::string& content) {
  std::wstring why;
  if (!writeFileBytes(path, content.data(), content.size(), &why)) {
    throw std::runtime_error("无法写入文件：" + path +
                             (why.empty() ? "" : ("（" + narrowUtf8(why) + "）")));
  }
}

inline std::string escapeMdCell(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c == '|') {
      out += "\\|";
    } else if (c == '\r') {
      continue;
    } else if (c == '\n') {
      out += "<br>";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

inline std::string escapeTxtCell(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\r') continue;
    if (c == '\t' || c == '\n') out.push_back(' ');
    else out.push_back(c);
  }
  return out;
}

inline std::string xmlEscapeDocxText(const std::string& s) {
  // Emit <w:t xml:space="preserve">...</w:t> split by <w:br/> on newlines.
  std::string out;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t nl = s.find('\n', pos);
    std::string seg = (nl == std::string::npos) ? s.substr(pos) : s.substr(pos, nl - pos);
    if (!seg.empty() && seg.back() == '\r') seg.pop_back();
    if (pos > 0) out += "<w:br/>";
    out += "<w:t xml:space=\"preserve\">" + xlsx_detail::xmlEscape(seg) + "</w:t>";
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }
  return out;
}

}  // namespace export_detail

inline void writeMarkdownTables(const std::string& path, const std::vector<SheetSpec>& sheets) {
  if (sheets.empty()) throw std::runtime_error("没有可导出的表格");
  std::string out;
  for (size_t si = 0; si < sheets.size(); ++si) {
    const SheetSpec& spec = sheets[si];
    if (!spec.rows || spec.rows->empty()) continue;
    if (sheets.size() > 1) {
      if (!out.empty()) out += "\n";
      out += "## " + (spec.name.empty() ? ("Table " + std::to_string(si + 1)) : spec.name) + "\n\n";
    }
    const auto& rows = *spec.rows;
    size_t maxCols = 0;
    for (const auto& r : rows) maxCols = std::max(maxCols, r.size());
    if (maxCols == 0) continue;

    for (size_t r = 0; r < rows.size(); ++r) {
      out += "|";
      for (size_t c = 0; c < maxCols; ++c) {
        std::string val = c < rows[r].size() ? rows[r][c] : "";
        out += " " + export_detail::escapeMdCell(val) + " |";
      }
      out += "\n";
      if (r == 0) {
        out += "|";
        for (size_t c = 0; c < maxCols; ++c) out += " --- |";
        out += "\n";
      }
    }
  }
  export_detail::writeUtf8File(path, out);
}

inline void writePlainTextTables(const std::string& path, const std::vector<SheetSpec>& sheets) {
  if (sheets.empty()) throw std::runtime_error("没有可导出的表格");
  std::string out;
  for (size_t si = 0; si < sheets.size(); ++si) {
    const SheetSpec& spec = sheets[si];
    if (!spec.rows || spec.rows->empty()) continue;
    if (sheets.size() > 1) {
      if (!out.empty()) out += "\n";
      out += "=== " + (spec.name.empty() ? ("Table " + std::to_string(si + 1)) : spec.name) + " ===\n";
    }
    for (const auto& row : *spec.rows) {
      for (size_t c = 0; c < row.size(); ++c) {
        if (c > 0) out.push_back('\t');
        out += export_detail::escapeTxtCell(row[c]);
      }
      out.push_back('\n');
    }
  }
  export_detail::writeUtf8File(path, out);
}

inline void writeDocxTables(const std::string& path, const std::vector<SheetSpec>& sheets) {
  if (sheets.empty()) throw std::runtime_error("没有可导出的表格");

  std::string body;
  for (size_t si = 0; si < sheets.size(); ++si) {
    const SheetSpec& spec = sheets[si];
    if (!spec.rows || spec.rows->empty()) continue;
    const auto& rows = *spec.rows;
    const auto* spans = spec.spans;
    size_t maxCols = 0;
    for (const auto& r : rows) maxCols = std::max(maxCols, r.size());
    if (maxCols == 0) continue;

    if (sheets.size() > 1) {
      const std::string heading =
          spec.name.empty() ? ("Table " + std::to_string(si + 1)) : spec.name;
      body += "<w:p><w:pPr><w:spacing w:before=\"160\" w:after=\"80\"/></w:pPr>"
              "<w:r><w:rPr><w:b/><w:sz w:val=\"24\"/></w:rPr>"
              "<w:t>" + xlsx_detail::xmlEscape(heading) + "</w:t></w:r></w:p>";
    }

    auto spanAt = [&](size_t r, size_t c) -> CellSpan {
      if (!spans || r >= spans->size() || c >= (*spans)[r].size()) return {};
      return (*spans)[r][c];
    };

    const int tableWidthTwips = 9360;  // 6.5 inches (Letter/A4 printable width)
    const int colTwips = std::max(360, tableWidthTwips / (int)maxCols);

    body += "<w:tbl><w:tblPr>"
            "<w:tblW w:w=\"" + std::to_string(tableWidthTwips) + "\" w:type=\"dxa\"/>"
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
      body += "<w:gridCol w:w=\"" + std::to_string(colTwips) + "\"/>";
    }
    body += "</w:tblGrid>";

    for (size_t r = 0; r < rows.size(); ++r) {
      body += "<w:tr>";
      if (r == 0) body += "<w:trPr><w:tblHeader/></w:trPr>";
      size_t c = 0;
      while (c < maxCols) {
        const CellSpan sp = spanAt(r, c);
        if (sp.anchorRow >= 0) {
          // Covered by horizontal merge on the same row: skip emitting a <w:tc>.
          if ((size_t)sp.anchorRow == r && (size_t)sp.anchorCol < c) {
            ++c;
            continue;
          }
          // Covered by vertical merge from an earlier row: emit continuation <w:tc>
          // with matching gridSpan if the anchor spans multiple columns.
          const CellSpan anchorSp = spanAt((size_t)sp.anchorRow, (size_t)sp.anchorCol);
          if ((size_t)sp.anchorCol < c) {
            ++c;
            continue;
          }
          const int cs = std::max(1, anchorSp.colspan);
          body += "<w:tc><w:tcPr>";
          body += "<w:tcW w:w=\"" + std::to_string(colTwips * cs) + "\" w:type=\"dxa\"/>";
          if (cs > 1) body += "<w:gridSpan w:val=\"" + std::to_string(cs) + "\"/>";
          body += "<w:vMerge/><w:vAlign w:val=\"center\"/></w:tcPr><w:p/></w:tc>";
          c += (size_t)cs;
          continue;
        }

        const int cs = std::max(1, sp.colspan);
        const int rs = std::max(1, sp.rowspan);
        const std::string val = (c < rows[r].size()) ? rows[r][c] : "";
        CellAlign align = CellAlign::Default;
        if (spec.aligns && r < spec.aligns->size() && c < (*spec.aligns)[r].size()) {
          align = (*spec.aligns)[r][c];
        }
        body += "<w:tc><w:tcPr>";
        body += "<w:tcW w:w=\"" + std::to_string(colTwips * cs) + "\" w:type=\"dxa\"/>";
        if (cs > 1) body += "<w:gridSpan w:val=\"" + std::to_string(cs) + "\"/>";
        if (rs > 1) body += "<w:vMerge w:val=\"restart\"/>";
        if (r == 0) body += "<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"EDF2F7\"/>";
        body += "<w:vAlign w:val=\"center\"/></w:tcPr>";
        body += "<w:p><w:pPr><w:spacing w:before=\"0\" w:after=\"0\"/>";
        if (align == CellAlign::Center || (align == CellAlign::Default && (cs > 1 || rs > 1))) {
          body += "<w:jc w:val=\"center\"/>";
        } else if (align == CellAlign::Right) {
          body += "<w:jc w:val=\"right\"/>";
        } else if (align == CellAlign::Left) {
          body += "<w:jc w:val=\"left\"/>";
        }
        body += "</w:pPr>";
        if (!val.empty()) {
          body += "<w:r><w:rPr>";
          if (r == 0) body += "<w:b/>";
          body += "<w:rFonts w:ascii=\"Calibri\" w:hAnsi=\"Calibri\" w:eastAsia=\"Microsoft YaHei\"/>"
                  "<w:sz w:val=\"20\"/><w:szCs w:val=\"20\"/></w:rPr>" +
                  export_detail::xmlEscapeDocxText(val) + "</w:r>";
        }
        body += "</w:p></w:tc>";
        c += (size_t)cs;
      }
      body += "</w:tr>";
    }
    body += "</w:tbl><w:p/>";
  }

  const std::string contentTypes =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
      "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
      "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
      "<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>"
      "</Types>";

  const std::string rootRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
      "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/>"
      "</Relationships>";

  const std::string docRels =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"/>";

  const std::string documentXml =
      "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
      "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
      "<w:body>" + body +
      "<w:sectPr><w:pgSz w:w=\"11906\" w:h=\"16838\"/>"
      "<w:pgMar w:top=\"1134\" w:right=\"1134\" w:bottom=\"1134\" w:left=\"1134\"/></w:sectPr>"
      "</w:body></w:document>";

  std::vector<xlsx_detail::ZipEntry> entries = {
      {"[Content_Types].xml", contentTypes},
      {"_rels/.rels", rootRels},
      {"word/_rels/document.xml.rels", docRels},
      {"word/document.xml", documentXml},
  };
  xlsx_detail::writeZipFile(path, entries);
}

inline void writeTablesByExtension(const std::string& path,
                                   const std::vector<SheetSpec>& sheets,
                                   const XlsxOptions& opt = XlsxOptions{}) {
  switch (detectExportFormat(path)) {
    case ExportFormat::Docx:
      writeDocxTables(path, sheets);
      return;
    case ExportFormat::Markdown:
      writeMarkdownTables(path, sheets);
      return;
    case ExportFormat::PlainText:
      writePlainTextTables(path, sheets);
      return;
    case ExportFormat::Xlsx:
    default:
      if (sheets.size() == 1 && sheets[0].rows) {
        writeXlsx(path, *sheets[0].rows, sheets[0].name, sheets[0].spans, sheets[0].layout, opt,
                  sheets[0].aligns);
      } else {
        writeXlsxMultiSheet(path, sheets, opt);
      }
      return;
  }
}

}  // namespace tr
