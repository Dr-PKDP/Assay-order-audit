#!/usr/bin/env bash
# Rebuilds the processed external-validation inputs and re-runs the Stage-1 and
# Stage-2 models, including external validation on GSE118553, GSE5281 and
# GSE134379. Run from anywhere; paths resolve to the repository root.
#
# Requires data/raw/ to be populated (see data/README.md):
#   gene_data.csv, methylation_data.csv, the five GEO series matrices,
#   GPL570.annot.gz, GPL10558.annot.gz, GPL13534_manifest.csv.gz and the two
#   GSE134379_processedSamples_*.txt.gz files.
#
# The existing results/ folder is copied to data/processed/_results_snapshot
# before anything is overwritten, and the regenerated files are compared with
# the snapshot at the end.
set -euo pipefail
cd "$(dirname "$0")/.."

required=(
  data/raw/gene_data.csv data/raw/methylation_data.csv
  data/raw/GSE33000_series_matrix.txt.gz data/raw/GSE44770_series_matrix.txt.gz
  data/raw/GSE80970_series_matrix.txt.gz data/raw/GSE118553_series_matrix.txt.gz
  data/raw/GSE5281_series_matrix.txt.gz
  data/raw/GPL570.annot.gz data/raw/GPL10558.annot.gz data/raw/GPL13534_manifest.csv.gz
  data/raw/GSE134379_processedSamples_mtgAD.txt.gz data/raw/GSE134379_processedSamples_mtgND.txt.gz
)
missing=0
for f in "${required[@]}"; do
  if [ ! -f "$f" ]; then echo "missing: $f" >&2; missing=1; fi
done
[ "$missing" -eq 0 ] || { echo "populate data/raw/ first (python data_prep/download_raw_data.py)" >&2; exit 1; }

snap=data/processed/_results_snapshot
mkdir -p data/processed
rm -rf "$snap"; cp -r results "$snap"

for s in 00_primary_gene_panel 03_process_external_validation 04_align_external_features \
         13_process_gse5281_mrna 12_process_gse134379_methylation \
         05_stage1_mrna_model 06_stage2_methylation_model 14_new_external_validations; do
  echo; echo "==== $s  ($(date '+%H:%M:%S'))"
  python "scripts/$s.py"
done

echo; echo "==== comparison with the previous results"
python - "$snap" <<'PY'
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
old = Path(sys.argv[1]); new = Path("results")
files = ["stage1_mrna_oof_predictions.csv", "stage2_methylation_oof_predictions.csv",
         "stage1_mrna_external_predictions.csv", "stage1_mrna_external2_GSE5281_predictions.csv",
         "stage2_methylation_external_GSE134379_predictions.csv",
         "stage1_summary.json", "stage2_summary.json", "new_external_validations_summary.json"]
for f in files:
    a, b = old / f, new / f
    if not a.exists() or not b.exists():
        print(f"{f}: not present in both"); continue
    if f.endswith(".json"):
        print(f"{f}: {'identical' if json.load(open(a)) == json.load(open(b)) else 'DIFFERS'}"); continue
    A, B = pd.read_csv(a), pd.read_csv(b)
    if A.shape != B.shape:
        print(f"{f}: shape {A.shape} -> {B.shape}"); continue
    num = A.select_dtypes("number").columns
    d = float(np.nanmax(np.abs(A[num].to_numpy() - B[num].to_numpy()))) if len(num) else 0.0
    print(f"{f}: max abs difference {d:.3g}")
PY
echo; echo "done. previous results kept in $snap (delete when no longer needed)"
