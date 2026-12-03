#!/usr/bin/env bash
# Three checks that need the raw matrices: GSE5281 marker composition, age/sex and
# sex-chromosome control for the Stage-2 methylation classifier, and donor-link
# discovery between GSE134379 and GSE132903.
#
# Run inside tmux:  bash scripts/run_server_checks.sh
# Packs the outputs into server_checks_results.tar.gz.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=logs/server_checks
mkdir -p "$LOG"
status=0
step() {
  local name="$1"; shift
  echo; echo "==== $name  ($(date '+%H:%M:%S'))"
  if "$@" > "$LOG/$name.log" 2>&1; then
    echo "     ok"; tail -n 25 "$LOG/$name.log"
  else
    echo "     FAILED (see $LOG/$name.log)"; tail -n 25 "$LOG/$name.log"; status=1
  fi
}
step 01_gse5281_markers    python analysis/gse5281_marker_check.py
step 02_methylation_agesex python analysis/methylation_age_sex_check.py
step 03_pairing_discovery  python data_prep/pairing_discovery.py

tar -czf server_checks_results.tar.gz logs/server_checks \
  results/gse5281_marker_check.csv results/gse5281_marker_check_summary.json \
  results/methylation_age_sex_check.json results/stage2_methylation_no_sexchr_oof_predictions.csv \
  results/pairing_discovery.json results/pairing_discovery_fields.csv 2>/dev/null
echo; echo "packed server_checks_results.tar.gz"
[ "$status" -eq 0 ] && echo "all steps ok" || echo "some steps failed; send the tarball anyway"
exit $status
