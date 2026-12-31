#pragma once
// Unified physical-evidence candidate tournament and periodic closed-grid analysis.
//
// Core geometry & tournament predicates are OpenCV-free so zero-dependency unit tests
// (`tests/unit_tests.cpp`) verify exact edge cases directly under `/W4 /WX`.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace tr {
namespace table_candidates {

struct PeriodicGridMetrics {
  int totalCols = 0;
  int totalRows = 0;
  int periodicCols = 0;  // longest run of uniform-width columns
  int periodicRows = 0;  // longest run of uniform-height rows
  double medianColStep = 0.0;
  double medianRowStep = 0.0;

  // True for genuine structured blank/fillable matrices (e.g. 31-day monthly trackers,
  // weekly attendance grids, multi-row ledger templates) where empty cells are real
  // physical boxes rather than over-segmented text-line noise.
  bool isPeriodicGrid() const {
    return (periodicCols >= 8 && totalRows >= 4) ||
           (periodicRows >= 10 && totalCols >= 4 && periodicCols >= 3);
  }
};

namespace detail {

inline int longestUniformIntervalRun(const std::vector<int>& coords, double* bestMedianOut) {
  if (bestMedianOut) *bestMedianOut = 0.0;
  if (coords.size() < 4) return 0;
  std::vector<int> diffs;
  diffs.reserve(coords.size() - 1);
  for (size_t i = 1; i < coords.size(); ++i) {
    diffs.push_back(coords[i] - coords[i - 1]);
  }

  int bestRun = 0;
  double bestMed = 0.0;
  const size_t n = diffs.size();
  for (size_t i = 0; i < n; ++i) {
    const int anchor = diffs[i];
    if (anchor < 12) continue;
    const double tol = std::max(3.0, static_cast<double>(anchor) * 0.18);
    int run = 0;
    double sum = 0.0;
    for (size_t j = i; j < n; ++j) {
      if (std::fabs(static_cast<double>(diffs[j] - anchor)) <= tol) {
        ++run;
        sum += static_cast<double>(diffs[j]);
      } else {
        break;
      }
    }
    if (run > bestRun) {
      bestRun = run;
      bestMed = run > 0 ? (sum / static_cast<double>(run)) : 0.0;
    }
  }
  if (bestMedianOut) *bestMedianOut = bestMed;
  return bestRun;
}

}  // namespace detail

inline PeriodicGridMetrics analyzeGridPeriodicity(const std::vector<int>& xs,
                                                  const std::vector<int>& ys) {
  PeriodicGridMetrics m;
  m.totalCols = xs.size() >= 2 ? static_cast<int>(xs.size()) - 1 : 0;
  m.totalRows = ys.size() >= 2 ? static_cast<int>(ys.size()) - 1 : 0;
  m.periodicCols = detail::longestUniformIntervalRun(xs, &m.medianColStep);
  m.periodicRows = detail::longestUniformIntervalRun(ys, &m.medianRowStep);
  return m;
}

struct CandidateScoreSummary {
  int rows = 0;
  int cols = 0;
  int nonEmptyRows = 0;
  int nonEmptyCells = 0;
  int totalChars = 0;
  int ocrTotalChars = 0;
  int totalNonEmptyOcr = 0;
  int matchedOcrBoxes = 0;
  int unmatchedOcrBoxes = 0;
  int crossRuleCellMerges = 0;
  int spatialOrderViolations = 0;
  int interiorBlankRows = 0;
  bool isPeriodicGrid = false;

  double structuralEnergy() const {
    return crossRuleCellMerges * 10.0 + spatialOrderViolations * 8.0 +
           unmatchedOcrBoxes * 6.0;
  }

  double effectiveEnergy() const {
    return structuralEnergy() + (isPeriodicGrid ? 0.0 : interiorBlankRows * 4.0);
  }
};

// Evaluates whether a newly generated recovery candidate `cand` strictly improves over
// `currentBest` (where `baseNeural` is always the original Model-First neural baseline).
// Replaces greedy `if (!improved)` short-circuiting with fair physical-energy arbitration.
inline bool shouldSelectOverCurrentBest(const CandidateScoreSummary& baseNeural,
                                        const CandidateScoreSummary& currentBest,
                                        bool currentIsNeural,
                                        const CandidateScoreSummary& cand,
                                        int ocrRows,
                                        bool allowRowReduction,
                                        int outerDenseRows) {
  if (cand.rows < 2 || cand.cols < 2) return false;

  const int refChars = (baseNeural.ocrTotalChars > 0)
                           ? std::min(baseNeural.totalChars, baseNeural.ocrTotalChars)
                           : baseNeural.totalChars;

  // Periodic closed-grid recovery (e.g. scanned A3 Habit Tracker / blank attendance matrix):
  // neural SLANet (488 px) collapses dozens of empty periodic columns/rows. Accept a verified
  // periodic physical grid when it unlocks >= 6 collapsed columns or rows with zero cross-rule
  // merges and preserves >= 90% of recognized text.
  const bool periodicGridRescue =
      cand.isPeriodicGrid && cand.crossRuleCellMerges == 0 &&
      (cand.cols >= currentBest.cols + 6 || cand.rows >= currentBest.rows + 6) &&
      cand.nonEmptyCells >= static_cast<int>(currentBest.nonEmptyCells * 0.90) &&
      cand.effectiveEnergy() + 12.0 <= currentBest.effectiveEnergy() &&
      cand.spatialOrderViolations <= currentBest.spatialOrderViolations + 1 &&
      (refChars == 0 || cand.totalChars >= static_cast<int>(refChars * 0.90)) &&
      (baseNeural.matchedOcrBoxes == 0 ||
       cand.matchedOcrBoxes >= static_cast<int>(baseNeural.matchedOcrBoxes * 0.88));
  if (periodicGridRescue) return true;

  if (currentIsNeural) {
    const int gainedRows = cand.rows - baseNeural.rows;
    const int gainedCols = cand.cols - baseNeural.cols;
    const bool isRowReduction = allowRowReduction && gainedRows <= -2;
    if (!isRowReduction && baseNeural.nonEmptyCells > 0 &&
        cand.nonEmptyCells <
            static_cast<int>(baseNeural.nonEmptyCells * (cand.isPeriodicGrid ? 0.90 : 0.85))) {
      return false;
    }
    const bool severeCollapse =
        (baseNeural.crossRuleCellMerges >= 6 || baseNeural.spatialOrderViolations >= 6 ||
         (ocrRows >= 25 && baseNeural.rows < static_cast<int>(ocrRows * 0.45)));
    const double charKeep = isRowReduction ? 0.98 : (severeCollapse ? 0.88 : 0.94);
    const double boxKeep = severeCollapse ? 0.85 : 0.94;
    if (refChars > 0 && cand.totalChars < static_cast<int>(refChars * charKeep)) return false;
    if (baseNeural.matchedOcrBoxes > 0 &&
        cand.matchedOcrBoxes < static_cast<int>(baseNeural.matchedOcrBoxes * boxKeep)) {
      return false;
    }
    if (!cand.isPeriodicGrid && !severeCollapse &&
        cand.interiorBlankRows > baseNeural.interiorBlankRows &&
        !(baseNeural.spatialOrderViolations >= 4 || baseNeural.crossRuleCellMerges >= 4)) {
      return false;
    }
    if (isRowReduction) {
      if (gainedCols < 0) return false;
      if (outerDenseRows > 0 && cand.rows < outerDenseRows) return false;
      return cand.effectiveEnergy() <= baseNeural.effectiveEnergy() + 1e-6;
    }
    if (cand.effectiveEnergy() + 1e-6 < baseNeural.effectiveEnergy()) {
      return true;
    }
    if ((gainedRows >= 2 || gainedCols >= 2) &&
        cand.effectiveEnergy() <= baseNeural.effectiveEnergy() + 1e-6) {
      if (baseNeural.effectiveEnergy() <= 1e-6) {
        if (gainedCols <= 0 && gainedRows >= 2 &&
            cand.nonEmptyCells <= baseNeural.nonEmptyCells + gainedRows) {
          return false;
        }
        if (gainedRows <= 0 && gainedCols >= 2 &&
            cand.nonEmptyCells <= baseNeural.nonEmptyCells + gainedCols) {
          return false;
        }
      }
      if (!cand.isPeriodicGrid && gainedRows >= 2 && ocrRows >= 2 &&
          cand.rows > static_cast<int>(ocrRows * 1.55 + 4)) {
        return false;
      }
      return true;
    }
    return false;
  }

  // Competing against an already-accepted non-neural recovery candidate:
  // require high character retention and either strictly lower violation energy or
  // genuine column/cell recovery at equal-or-lower energy.
  const int bestRefChars = std::max(refChars, currentBest.totalChars);
  if (bestRefChars > 0 && cand.totalChars < static_cast<int>(bestRefChars * 0.94)) {
    return false;
  }
  if (currentBest.matchedOcrBoxes > 0 &&
      cand.matchedOcrBoxes < static_cast<int>(currentBest.matchedOcrBoxes * 0.94)) {
    return false;
  }
  if (!cand.isPeriodicGrid && cand.interiorBlankRows > currentBest.interiorBlankRows + 1) {
    return false;
  }

  const double candE = cand.effectiveEnergy();
  const double bestE = currentBest.effectiveEnergy();
  if (candE + 4.0 <= bestE) {
    return cand.nonEmptyCells >= static_cast<int>(currentBest.nonEmptyCells * 0.90);
  }
  if (candE <= bestE + 1e-6) {
    const bool recoversMoreCols =
        (cand.cols >= currentBest.cols + 2 &&
         cand.nonEmptyCells >= currentBest.nonEmptyCells + 2);
    const bool recoversMoreCells =
        (cand.cols >= currentBest.cols &&
         cand.nonEmptyCells >= currentBest.nonEmptyCells + std::max(4, currentBest.rows / 4));
    if (!cand.isPeriodicGrid && ocrRows >= 2 &&
        cand.rows > static_cast<int>(ocrRows * 1.55 + 4)) {
      return false;
    }
    return recoversMoreCols || recoversMoreCells;
  }
  return false;
}

}  // namespace table_candidates
}  // namespace tr
