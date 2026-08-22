#!/usr/bin/env bash
# Copy generated figures into paper/figures/ under the names the LaTeX expects.
# The notebook writes figures named after its own sections; the paper uses
# axum_figNN_* names. Run this after executing final_analysis.ipynb, then
# compile the paper from paper/.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=figures
DST=paper/figures
mkdir -p "$DST"

declare -A MAP=(
  [01_architecture]=axum_fig01_architecture
  [02_rq1_same_model]=axum_fig02_rq1_same_model
  [R2F_02_architecture_matters]=axum_fig03_architecture_matters
  [03_rq2_punch_above_weight]=axum_fig04_rq2_punch_above_weight
  [R2F_01_token_efficiency]=axum_fig05_token_efficiency
  [05_armA_sweep]=axum_fig06_armA_sweep
  [R2F_04_n1_fair_comparison]=axum_fig07_n1_fair_comparison
  [17_coverage_per_wave]=axum_fig08_coverage_per_wave
  [R2F_10_token_breakdown]=axum_fig09_token_breakdown
  [R2F_03_redundancy_split]=axum_fig10_redundancy_split
  [09_axum_only_moves]=axum_fig11_axum_only_moves
  [R2F_09_latency_comparison]=axum_fig12_latency
  [R2F_07_within_config_variance]=axum_fig13_within_config_variance
)

for src in "${!MAP[@]}"; do
  dst="${MAP[$src]}"
  for ext in png pdf; do
    if [ -f "$SRC/$src.$ext" ]; then
      cp "$SRC/$src.$ext" "$DST/$dst.$ext"
    else
      echo "missing $SRC/$src.$ext (run the notebook first)" >&2
      exit 1
    fi
  done
done

echo "Copied ${#MAP[@]} figures to $DST"
