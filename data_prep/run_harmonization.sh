#!/usr/bin/env bash
# FSQN and ComBat harmonization and baseline / FSQN / ComBat scoring for the two
# external mRNA cohorts (GSE118553, GSE5281). Run from anywhere; paths resolve to
# the repository root.
#
# SOURCE=primary (default) harmonizes the gene-level matrices produced by
# scripts/04 and scripts/13, so the baseline column equals the primary external
# validation (Table 5); run scripts/run_external_validation.sh first.
# Outputs: SOURCE=primary writes to results/harmonization (matrices in data/processed);
# SOURCE=biomart writes to results/harmonization_biomart (matrices in data/processed/biomart).
# Both keep gzipped mapped matrices and SHA256SUMS.txt under <output dir>/matrices/.
# SOURCE=biomart rebuilds gene-level matrices from independent annotation
# (BioMart for GPL570, Bioconductor or GPL10558.annot.gz for GPL10558) and needs
# data/raw/ only. In that mode GPL10558_FROM_ANNOT=1 builds the GPL10558 table from
# data/raw/GPL10558.annot.gz instead of Bioconductor, and MODE=drop (default) or
# MODE=first sets the handling of probes that map to several genes.
set -euo pipefail
cd "$(dirname "$0")/.."

SOURCE="${SOURCE:-primary}"
MODE="${MODE:-drop}"
R=data/raw
GENE=$R/gene_data.csv
[ -f $R/gene_data_unique.csv ] && GENE=$R/gene_data_unique.csv
if [ "$SOURCE" = biomart ]; then
  P=data/processed/biomart; O=results/harmonization_biomart
else
  P=data/processed; O=results/harmonization
fi
mkdir -p "$P" "$O"

prepare_primary() {
  for f in $P/external_validation_AD_control.csv $P/external_validation2_GSE5281_SFG_AD_control.csv; do
    [ -f "$f" ] || { echo "missing $f; run scripts/run_external_validation.sh first" >&2; exit 1; }
  done
  python - <<'PY'
import pandas as pd
for c, f in [("GSE118553", "external_validation_AD_control.csv"),
             ("GSE5281", "external_validation2_GSE5281_SFG_AD_control.csv")]:
    d = pd.read_csv(f"data/processed/{f}")
    d[["sample", "label"]].to_csv(f"data/processed/{c}_primary_labels.csv", index=False)
    g = d.drop(columns="label").set_index("sample").T
    g.index.name = "gene"
    g.to_csv(f"data/processed/{c}_gene_level.csv")
    print(c, g.shape)
PY
}

prepare_biomart() {
  if [ ! -f "$R/GPL570_annotation.tsv" ]; then
    python data_prep/get_platform_annotation_biomart.py || true
  fi
  [ -f "$R/GPL570_annotation.tsv" ] || { echo "GPL570_annotation.tsv was not created" >&2; exit 1; }

  if [ ! -f "$R/GPL10558_annotation.tsv" ]; then
    if [ "${GPL10558_FROM_ANNOT:-0}" = "1" ]; then
      python - <<'PY'
import gzip
n = 0
with gzip.open("data/raw/GPL10558.annot.gz", "rt", errors="replace") as f, \
     open("data/raw/GPL10558_annotation.tsv", "w") as out:
    out.write("probe\tgene\n"); on = False; head = True
    for line in f:
        line = line.rstrip("\n")
        if line.startswith("!platform_table_begin"): on = True; continue
        if line.startswith("!platform_table_end"): break
        if not on: continue
        if head: head = False; continue
        p = line.split("\t")
        if len(p) > 2 and p[2]: out.write(f"{p[0]}\t{p[2]}\n"); n += 1
print(f"GPL10558_annotation.tsv: {n} probe-to-gene rows")
PY
    else
      command -v Rscript >/dev/null || { echo "Rscript not found; install R or rerun with GPL10558_FROM_ANNOT=1" >&2; exit 1; }
      Rscript data_prep/get_platform_annotation.R
    fi
  fi

  python data_prep/filter_gse118553_samples.py --matrix $R/GSE118553_series_matrix.txt.gz \
    --out-test $P/GSE118553_frontal_ADcontrol_probes.csv --out-asymad $P/GSE118553_frontal_asymAD_probes.csv
  python data_prep/filter_gse5281_samples.py --matrix $R/GSE5281_series_matrix.txt.gz \
    --out $P/GSE5281_sfg_probes.csv
  python data_prep/collapse_probes_to_genes.py --matrix $P/GSE118553_frontal_ADcontrol_probes.csv \
    --annotation $R/GPL10558_annotation.tsv --mode "$MODE" --out $P/GSE118553_gene_level.csv
  python data_prep/collapse_probes_to_genes.py --matrix $P/GSE5281_sfg_probes.csv \
    --annotation $R/GPL570_annotation.tsv --mode "$MODE" --out $P/GSE5281_gene_level.csv
}

case "$SOURCE" in
  primary) prepare_primary ;;
  biomart) prepare_biomart ;;
  *) echo "SOURCE must be primary or biomart" >&2; exit 1 ;;
esac

for c in GSE118553 GSE5281; do
  if [ "$SOURCE" = primary ]; then
    labels=$P/${c}_primary_labels.csv
    case $c in GSE118553) seed=998 ;; GSE5281) seed=1998 ;; esac
  else
    seed=998
    case $c in
      GSE118553) labels=$P/GSE118553_frontal_ADcontrol_probes_labels.csv ;;
      GSE5281)   labels=$P/GSE5281_sfg_probes_labels.csv ;;
    esac
  fi
  python data_prep/fsqn_harmonization.py --reference $GENE --reference-transpose \
    --target $P/${c}_gene_level.csv --method fsqn --out $P/${c}_gene_level_fsqn.csv
  python data_prep/combat_harmonization.py --reference $GENE \
    --target $P/${c}_gene_level.csv --out $P/${c}_gene_level_combat.csv
  python analysis/score_fsqn_vs_baseline.py --gene-data $GENE \
    --external-baseline $P/${c}_gene_level.csv --external-fsqn $P/${c}_gene_level_fsqn.csv \
    --external-combat $P/${c}_gene_level_combat.csv --external-labels "$labels" \
    --cohort-name $c --seed $seed --save-predictions $O/${c}_predictions.csv 2>&1 | tee $O/${c}_scores.log
done
# Retain the mapped gene-level matrices (baseline, FSQN, ComBat) with checksums next to the predictions.
mkdir -p "$O/matrices"
for c in GSE118553 GSE5281; do
  for v in "" _fsqn _combat; do
    gzip -n -c "$P/${c}_gene_level${v}.csv" > "$O/matrices/${c}_gene_level${v}.csv.gz"
  done
done
( cd "$O/matrices" && sha256sum *.csv.gz > SHA256SUMS.txt )
{ echo "source=$SOURCE mode=$MODE"; date -u +"run_utc=%Y-%m-%dT%H:%M:%SZ"; } > "$O/run_info.txt"
echo "done. outputs in $O"
