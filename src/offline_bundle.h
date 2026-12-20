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
  Custom = 3,            // Arbitrary user-selected combination of models
};

enum class OfflineModelGroup {
  Structure = 0,  // Table structure models (SLANet / SLANeXt)
  Det = 1,        // Text detection models (PP-OCRv6 / v5 det)
  Rec = 2,        // Text recognition models (PP-OCRv6 / v5 rec)
  Aux = 3,        // Auxiliary table classification & cell detection models
  Vlm = 4,        // Multimodal VLM (MinerU2.5-Pro-1.2B)
};

struct OfflineModelItem {
  std::string id;        // Model id / directory name (or VLM dir for VLM)
  std::wstring label;    // Human-readable label shown in the picker
  OfflineModelGroup group = OfflineModelGroup::Structure;
  bool isVlm = false;
  bool isDefault = false;
  bool ready = false;    // True when already downloaded and verified locally
  long long bytes = 0;   // Local byte size if ready, otherwise estimated download size
};

struct OfflineCustomSelection {
  std::vector<std::string> onnxModelIds;
  bool includeVlm = false;
};

enum class OfflineOutputFormat {
  Zip = 0,     // Single portable .zip archive (default)
  Folder = 1,  // Unpacked portable directory
};

struct OfflineSelectionContext {
  int tableAlgorithm = 4;  // 0=self, 1=mineru, 2=mineru-standard, 3=mineru-advanced, 4=auto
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
  OfflineCustomSelection customSelection;  // Used when preset == OfflineModelPreset::Custom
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

// Enumerate all selectable local models (structure, det, rec, aux, and VLM) with
// local readiness status and size estimates, ordered by group.
std::vector<OfflineModelItem> listOfflineModelItems(const AppConfig& cfg,
                                                    const ModelCatalog& cat,
                                                    const std::wstring& modelsDirectory);

// Compute the model list, local readiness, and size estimates for a given preset.
OfflinePlan planOfflineBundle(const AppConfig& cfg, const ModelCatalog& cat,
                              const std::wstring& exeDirectory,
                              const std::wstring& modelsDirectory,
                              OfflineModelPreset preset,
                              const OfflineSelectionContext& sel);

// Compute the model list, local readiness, and size estimates for a custom model selection.
OfflinePlan planOfflineBundleCustom(const AppConfig& cfg, const ModelCatalog& cat,
                                    const std::wstring& exeDirectory,
                                    const std::wstring& modelsDirectory,
                                    const OfflineCustomSelection& customSel);

// Download any missing models in the selected preset and package everything into
// either a .zip archive or a folder. Thread-safe; call from a background worker.
OfflineBuildResult buildOfflineBundle(const AppConfig& cfg, const ModelCatalog& cat,
                                      const OfflineBuildRequest& req,
                                      const FetchProgress& progress,
                                      const std::atomic<bool>* cancel);

}  // namespace tr
