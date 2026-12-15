#pragma once
// One-click offline portable package builder for Snap2Excel-PP.
//
// Plans and packages the running Snap2Excel-PP installation (exe, runtime DLLs,
// llama plugins, docs) together with the selected local models (downloading and
// SHA-256 verifying any missing ones first), a clean offline settings.json
// (autoCheckUpdate=false, ocrSource="local"), and an offline usage guide into
// either a standalone .zip archive (ZIP64) or a ready-to-run folder.
#include <atomic>
#include <string>
#include <vector>

#include "model_fetch.h"

namespace tr {

enum class OfflineModelPreset {
  RecommendedOcr = 0,    // Default SLANet_plus + PP-OCRv6 + aux models (~356 MB)
  FullWithVlm = 1,       // RecommendedOcr + MinerU2.5-Pro-1.2B VLM (~1.6 GB)
  CurrentSelection = 2,  // Only models needed by the current sidebar configuration
};

enum class OfflineOutputFormat {
  Zip = 0,     // Single portable .zip archive (default)
  Folder = 1,  // Unpacked portable directory
};

struct OfflineSelectionContext {
  int tableAlgorithm = 0;  // 0=self, 1=mineru, 2=mineru-standard, 3=mineru-advanced
  std::string structureModel;
  std::string detModel;
  std::string recModel;
};

struct OfflinePlan {
  std::vector<std::string> onnxModelIds;
  bool includeVlm = false;
  std::vector<std::string> missingOnnxIds;
  bool missingVlm = false;
  long long estimatedRuntimeBytes = 0;
  long long estimatedModelsBytes = 0;
  long long estimatedDownloadBytes = 0;
  std::wstring summaryText;
};

struct OfflineBuildRequest {
  std::wstring exeDirectory;
  std::wstring modelsDirectory;
  std::wstring outputPath;  // Target .zip path (Zip) or target directory (Folder)
  OfflineModelPreset preset = OfflineModelPreset::RecommendedOcr;
  OfflineOutputFormat format = OfflineOutputFormat::Zip;
  OfflineSelectionContext selection;
  std::string appVersion;
};

struct OfflineBuildResult {
  bool ok = false;
  bool cancelled = false;
  std::wstring outputPath;
  long long outputBytes = 0;
  int fileCount = 0;
  std::wstring error;
};

// Format a byte count into a concise human-readable wide string (e.g. "356 MB", "1.62 GB").
std::wstring formatOfflineBytes(long long bytes);

// Compute the model list, local readiness, and size estimates for a given preset.
OfflinePlan planOfflineBundle(const AppConfig& cfg, const ModelCatalog& cat,
                              const std::wstring& exeDirectory,
                              const std::wstring& modelsDirectory,
                              OfflineModelPreset preset,
                              const OfflineSelectionContext& sel);

// Download any missing models in the selected preset and package everything into
// either a .zip archive or a folder. Thread-safe; call from a background worker.
OfflineBuildResult buildOfflineBundle(const AppConfig& cfg, const ModelCatalog& cat,
                                      const OfflineBuildRequest& req,
                                      const FetchProgress& progress,
                                      const std::atomic<bool>* cancel);

}  // namespace tr
