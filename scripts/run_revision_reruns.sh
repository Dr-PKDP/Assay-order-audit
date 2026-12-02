#!/usr/bin/env bash
# Reruns every step that depends on the raw matrices, after three corrections:
#   1. brains profiled in both GSE33000 and GSE44770 are detected and kept once
#      (data_prep/donor_overlap.py -> data/raw/gene_data_unique.csv);
#   2. GSE5281 MAS5 signal is log2-transformed before probe averaging;
#   3. the Stage-2 feature definition is audited and GSE134379 is re-aggregated
#      under the TSS1500 rule.
# Then every fusion-layer table is regenerated from the new out-of-fold files.
#
# Run inside tmux from anywhere:  bash scripts/run_revision_reruns.sh
# Needs data/raw/ populated as in data/README.md. Writes logs/revision_reruns/
# and packs results/ plus the logs into revision_reruns_results.tar.gz.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=logs/revision_reruns
mkdir -p "$LOG"
status=0
step() {
  local name="$1"; shift
  echo; echo "==== $name  ($(date '+%H:%M:%S'))"
  if "$@" > "$LOG/$name.log" 2>&1; then
    echo "     ok"; tail -n 5 "$LOG/$name.log"
  else
    echo "     FAILED (see $LOG/$name.log)"; tail -n 20 "$LOG/$name.log"; status=1
  fi
}

step 00_versions           python -c "import sys, numpy, scipy, sklearn, pandas, statsmodels; print(sys.version); print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'scikit-learn', sklearn.__version__, 'pandas', pandas.__version__, 'statsmodels', statsmodels.__version__)"
step 01_donor_overlap       python data_prep/donor_overlap.py
step 02_leave_one_series    python analysis/leave_one_series_out.py --gene-data data/raw/gene_data.csv
step 03_classifiers         bash scripts/run_external_validation.sh
step 04_fusion_cost         python scripts/07_fusion_and_cost_pareto.py
step 05_ablation            python scripts/15_ablation_study.py
step 05b_statistics         python scripts/09_statistical_analysis.py
step 06_harmonize_primary   env SOURCE=primary bash data_prep/run_harmonization.sh
step 07_harmonize_biomart   env SOURCE=biomart MODE=drop bash data_prep/run_harmonization.sh
step 08_methylation_audit   python analysis/methylation_feature_audit.py
step 09_demographics        python data_prep/demographics.py
step 10_fusion_audit        python analysis/fusion_audit.py
step 10b_fusion_extras      python analysis/fusion_audit_extras.py
step 11_calibration         python analysis/calibration_metrics.py
step 12_calibration_ci      python analysis/calibration_metrics_ci.py
step 13_multiplicity        python analysis/multiple_comparison_correction_v2.py
step 14_identity_simulation python analysis/gaussian_partner_checks.py
step 15_pool_variance       python analysis/sqrtk_simulation_and_controls.py

tar -czf revision_reruns_results.tar.gz results "$LOG"
echo; echo "packed revision_reruns_results.tar.gz ($(du -h revision_reruns_results.tar.gz | cut -f1))"
[ "$status" -eq 0 ] && echo "all steps ok" || echo "some steps failed; send the tarball anyway"
exit $status
