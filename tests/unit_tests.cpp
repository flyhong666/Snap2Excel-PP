// Fast, zero-external-dependency C++17 unit tests for Snap2Excel-PP core modules.
// Build & run in ~2 seconds with MSVC /W4 /WX (no ONNX/OpenCV/PDFium binaries required).
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "doc_docx.h"
#include "export_formats.h"
#include "github_direct.h"
#include "xlsx.h"

namespace {

int gPassed = 0;
int gFailed = 0;

void check(bool cond, const char* expr, int line) {
  if (cond) {
    ++gPassed;
  } else {
    ++gFailed;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void testSmartNumberParsing() {
  using tr::xlsx_detail::tryParseExcelNumber;

  auto p1 = tryParseExcelNumber("42");
  CHECK(p1.ok && std::abs(p1.value - 42.0) < 1e-9 && !p1.isPercent && !p1.hasCommaOrCurrency);

  auto p2 = tryParseExcelNumber("1,234.56");
  CHECK(p2.ok && std::abs(p2.value - 1234.56) < 1e-9 && p2.hasCommaOrCurrency);

  auto p3 = tryParseExcelNumber("12.5%");
  CHECK(p3.ok && std::abs(p3.value - 0.125) < 1e-9 && p3.isPercent);

  auto p4 = tryParseExcelNumber("-¥100");
  CHECK(p4.ok && std::abs(p4.value + 100.0) < 1e-9 && p4.hasCommaOrCurrency);

  auto p5 = tryParseExcelNumber("-$12.50");
  CHECK(p5.ok && std::abs(p5.value + 12.50) < 1e-9 && p5.hasCommaOrCurrency);

  auto p6 = tryParseExcelNumber("¥-88.50");
  CHECK(p6.ok && std::abs(p6.value + 88.50) < 1e-9 && p6.hasCommaOrCurrency);

  auto p7 = tryParseExcelNumber("+￥1,000");
  CHECK(p7.ok && std::abs(p7.value - 1000.0) < 1e-9 && p7.hasCommaOrCurrency);

  // Leading-zero codes and >=12-digit IDs must stay text.
  CHECK(!tryParseExcelNumber("00123").ok);
  CHECK(!tryParseExcelNumber("138001380001").ok);
  CHECK(!tryParseExcelNumber("abc").ok);
  CHECK(!tryParseExcelNumber("").ok);
}

void testXlsxGenerationAndSheetNames() {
  const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "snap2excel_ut";
  std::filesystem::create_directories(tmpDir);
  const std::string outPath = (tmpDir / "multi.xlsx").string();

  std::vector<std::vector<std::string>> rows1 = {
      {"Item", "Amount"},
      {"A", "-¥100"},
      {"B", "12.5%"},
  };
  std::vector<std::vector<std::string>> rows2 = {
      {"Col1", "Col2"},
      {"<xml>&\"'", "00123"},
  };
  tr::SheetSpec s1{"History", &rows1, nullptr, nullptr, nullptr};
  tr::SheetSpec s2{"Bad:Name/With?Invalid*Chars[1234567890]", &rows2, nullptr, nullptr, nullptr};
  tr::SheetSpec s3{"Bad:Name/With?Invalid*Chars[1234567890]", &rows2, nullptr, nullptr, nullptr};

  tr::XlsxOptions opt;
  opt.smartTypes = true;
  opt.visualStyle = true;
  tr::writeXlsxMultiSheet(outPath, {s1, s2, s3}, opt);

  std::ifstream in(outPath, std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  CHECK(bytes.size() > 500);
  CHECK(bytes[0] == 'P' && bytes[1] == 'K');
  CHECK(bytes.find("<v>-100</v>") != std::string::npos);
  CHECK(bytes.find("<v>0.125</v>") != std::string::npos);
  CHECK(bytes.find("&lt;xml&gt;&amp;&quot;&apos;") != std::string::npos);
  // Reserved name "History" must be sanitized to Sheet1.
  CHECK(bytes.find("name=\"History\"") == std::string::npos);
  CHECK(bytes.find("name=\"Sheet1\"") != std::string::npos);
}

void testMarkdownAndTextExport() {
  const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "snap2excel_ut";
  std::filesystem::create_directories(tmpDir);
  const std::string mdPath = (tmpDir / "t.md").string();
  const std::string txtPath = (tmpDir / "t.txt").string();

  std::vector<std::vector<std::string>> rows = {
      {"Col|1", "Col2"},
      {"Line1\nLine2", "Val"},
  };
  tr::SheetSpec spec{"Sheet1", &rows, nullptr, nullptr, nullptr};
  tr::writeMarkdownTables(mdPath, {spec});
  tr::writePlainTextTables(txtPath, {spec});

  std::ifstream mdIn(mdPath, std::ios::binary);
  std::string md((std::istreambuf_iterator<char>(mdIn)), std::istreambuf_iterator<char>());
  CHECK(md.find("Col\\|1") != std::string::npos);
  CHECK(md.find("Line1<br>Line2") != std::string::npos);

  std::ifstream txtIn(txtPath, std::ios::binary);
  std::string txt((std::istreambuf_iterator<char>(txtIn)), std::istreambuf_iterator<char>());
  CHECK(txt.find("Col|1\tCol2") != std::string::npos);
}

void testDocxTableAndChartOoxml() {
  const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "snap2excel_ut";
  std::filesystem::create_directories(tmpDir);
  const std::string docxPath = (tmpDir / "rich.docx").string();

  tr::RichDocument doc;
  {
    tr::DocBlock h;
    h.kind = tr::DocBlock::Kind::Paragraph;
    h.para.text = "Quarterly Report";
    h.para.headingLevel = 1;
    h.para.fontSizePt = 16.0;
    h.para.bold = true;
    doc.blocks.push_back(std::move(h));
  }
  {
    tr::DocBlock p;
    p.kind = tr::DocBlock::Kind::Paragraph;
    p.para.text = "Note: Revenue grew 18% YoY.";
    p.para.fontSizePt = 10.5;
    p.para.runs = {
        {"Note: ", 10.5, true, false, false, "1F4E79"},
        {"Revenue grew ", 10.5, false, false, false, ""},
        {"18% YoY.", 10.5, false, true, true, "C00000"},
    };
    doc.blocks.push_back(std::move(p));
  }
  {
    tr::DocBlock li;
    li.kind = tr::DocBlock::Kind::Paragraph;
    li.para.text = "1. Key highlight item with hanging indent";
    li.para.fontSizePt = 10.5;
    li.para.leftIndentChars = 2.0;
    li.para.firstLineChars = -2.0;
    doc.blocks.push_back(std::move(li));
  }
  {
    tr::DocBlock t;
    t.kind = tr::DocBlock::Kind::Table;
    t.table.grid = {
        {"Header", "", "Notes"},
        {"R1C1", "R1C2", "Memo"},
        {"R2C1", "R2C2", ""},
    };
    t.table.spans.assign(3, std::vector<tr::CellSpan>(3));
    t.table.spans[0][0].colspan = 2;
    t.table.spans[0][1].anchorRow = 0;
    t.table.spans[0][1].anchorCol = 0;
    t.table.spans[1][2].rowspan = 2;
    t.table.spans[2][2].anchorRow = 1;
    t.table.spans[2][2].anchorCol = 2;
    doc.blocks.push_back(std::move(t));
  }
  {
    tr::DocBlock c;
    c.kind = tr::DocBlock::Kind::Chart;
    c.chart.type = tr::ChartType::Bar;
    c.chart.title = "Revenue";
    c.chart.categories = {"Q1", "Q2", "Q3"};
    c.chart.series.push_back({"2026", {100.0, 150.0, 200.0}, "3380CC"});
    c.chart.confidence = 0.95;
    doc.blocks.push_back(std::move(c));
  }

  tr::DocWriteStats stats = tr::writeRichDocx(docxPath, doc);
  CHECK(stats.headings == 1);
  CHECK(stats.paragraphs == 2);
  CHECK(stats.tables == 1);
  CHECK(stats.editableCharts == 1);

  std::ifstream in(docxPath, std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  CHECK(bytes.size() > 1000);
  CHECK(bytes[0] == 'P' && bytes[1] == 'K');
  CHECK(bytes.find("word/charts/chart1.xml") != std::string::npos);
  CHECK(bytes.find("word/embeddings/Microsoft_Excel_Worksheet1.xlsx") != std::string::npos);
  CHECK(bytes.find("footer1.xml") == std::string::npos);
}
void testGithubDirectHostMatching() {
  CHECK(tr::isGithubDirectHost(L"github.com"));
  CHECK(tr::isGithubDirectHost(L"GitHub.COM"));
  CHECK(tr::isGithubDirectHost(L"api.github.com"));
  CHECK(tr::isGithubDirectHost(L"codeload.github.com"));
  CHECK(tr::isGithubDirectHost(L"release-assets.githubusercontent.com"));
  CHECK(tr::isGithubDirectHost(L"objects.githubusercontent.com"));
  CHECK(tr::isGithubDirectHost(L"raw.githubusercontent.com"));
  CHECK(!tr::isGithubDirectHost(L"evilgithub.com"));
  CHECK(!tr::isGithubDirectHost(L"githubusercontent.com"));
  CHECK(!tr::isGithubDirectHost(L"example.com"));

  CHECK(tr::isGithubDirectUrl(
      L"https://github.com/x500x/Snap2Excel-PP/releases/latest/download/update.json"));
  CHECK(tr::isGithubDirectUrl(L"https://release-assets.githubusercontent.com/abc"));
  CHECK(!tr::isGithubDirectUrl(L"http://github.com/x500x/Snap2Excel-PP"));
  CHECK(!tr::isGithubDirectUrl(L"https://gh-proxy.com/https://github.com/x500x/Snap2Excel-PP"));
}

void testGithubDirectLive() {
  const auto ips = tr::resolveGithubHostIps(L"github.com");
  CHECK(!ips.empty());
  if (!ips.empty()) {
    std::printf("[LIVE] DoH github.com -> %s (%zu IPs)\n", ips[0].c_str(), ips.size());
  }

  // 1) Full manifest fetch across 302 redirects (github.com -> release-assets.githubusercontent.com)
  tr::DirectRequestOptions opt;
  opt.connectTimeoutMs = 6000;
  opt.ioTimeoutMs = 8000;
  opt.noCache = true;
  tr::DirectResponseHeaders hdrs;
  std::string body;
  std::wstring err;
  const bool ok = tr::githubDirectGetStream(
      L"https://github.com/x500x/Snap2Excel-PP/releases/latest/download/update.json", opt,
      [&](const tr::DirectResponseHeaders& h, std::wstring& /*e*/) {
        hdrs = h;
        return h.status == 200;
      },
      [&](const char* data, size_t len, std::wstring& /*e*/) {
        body.append(data, len);
        return true;
      },
      err);
  CHECK(ok);
  CHECK(hdrs.status == 200);
  CHECK(body.find("\"version\"") != std::string::npos);
  CHECK(body.find("\"sha256\"") != std::string::npos);
  std::printf("[LIVE] update.json: status=%d bytes=%zu\n", hdrs.status, body.size());

  // 2) Range request (206 Partial Content) over empty-SNI SChannel TLS
  opt.rangeHeader = L"Range: bytes=0-63\r\n";
  tr::DirectResponseHeaders rHdrs;
  std::string rBody;
  std::wstring rErr;
  const bool rok = tr::githubDirectGetStream(
      L"https://github.com/x500x/Snap2Excel-PP/releases/latest/download/update.json", opt,
      [&](const tr::DirectResponseHeaders& h, std::wstring& /*e*/) {
        rHdrs = h;
        return h.status == 206;
      },
      [&](const char* data, size_t len, std::wstring& /*e*/) {
        rBody.append(data, len);
        return true;
      },
      rErr);
  CHECK(rok);
  CHECK(rHdrs.status == 206);
  CHECK(rBody.size() == 64);
  CHECK(!rHdrs.contentRange.empty());
  CHECK(body.size() >= 64 && rBody == body.substr(0, 64));
  std::printf("[LIVE] Range 0-63: status=%d bytes=%zu match=%d\n", rHdrs.status, rBody.size(),
              (int)(body.size() >= 64 && rBody == body.substr(0, 64)));
}

}  // namespace

int main(int argc, char** argv) {
  testSmartNumberParsing();
  testXlsxGenerationAndSheetNames();
  testMarkdownAndTextExport();
  testDocxTableAndChartOoxml();
  testGithubDirectHostMatching();
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--live-github") {
      testGithubDirectLive();
    }
  }
  std::printf("Unit tests complete: %d passed, %d failed\n", gPassed, gFailed);
  return gFailed == 0 ? 0 : 1;
}
