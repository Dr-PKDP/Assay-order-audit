# Same-Label Partner Averaging Can Inflate Unpaired Multi-Omics Fusion Estimates

Code and results for "Same-Label Partner Averaging Can Inflate Unpaired Multi-Omics Fusion Estimates: A Pairing-Arithmetic Audit Applied to Alzheimer's Disease".

The audit tests a common construction for estimating what a second molecular layer adds when no cohort has both layers measured on the same patients: each sample from one modality is paired with samples from the other modality that share its diagnostic label, and several such partners can be averaged. The repository contains a pairing-arithmetic inflation identity, partner-selection controls, an attainability bound, a single-partner re-simulation, and an Alzheimer's disease case study built on public GEO and Zenodo data. No controlled-access data are used.

## Layout

```
scripts/      classifier training and cohort processing (numbered pipeline)
data_prep/    probe annotation, sample filtering, FSQN and ComBat harmonization
analysis/     the audit: bounds, partner-count sweep, controls, seed-aware inference, calibration
figures/      figure scripts (write to results/figures/)
results/      CSV and JSON outputs of every step
data/         instructions for obtaining the public inputs (raw and processed data are not tracked)
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or later. Data download and preparation are described in `data/README.md` and `data_prep/README.md`. Scripts use NumPy seed 42 unless a script sets a seed count.

## Pipeline

Run from the repository root, in this order.

**1. Classifiers and external validation (`scripts/`)**

| Script | Purpose |
|---|---|
| `00_primary_gene_panel.py` | Build the primary gene panel |
| `01_inspect_data.py`, `02_full_characteristics.py` | Inspect GEO series matrices and label fields |
| `03_process_external_validation.py`, `04_align_external_features.py` | Process GSE118553 and align it to the panel |
| `05_stage1_mrna_model.py` | Stage-1 bootstrap-ensembled mRNA classifier |
| `06_stage2_methylation_model.py` | Stage-2 methylation classifier |
| `07_fusion_and_cost_pareto.py` | Same-label and random-pairing fusion, cost-accuracy ordering |
| `09_statistical_analysis.py` | Bootstrap intervals, DeLong and McNemar tests |
| `12_process_gse134379_methylation.py`, `13_process_gse5281_mrna.py` | Process the Stage-2 and second Stage-1 external cohorts |
| `14_new_external_validations.py` | Score the trained models on GSE5281 and GSE134379 |
| `15_ablation_study.py` | Ensemble size, feature budget, class balancing, meta-model |
| `run_external_validation.sh` | Run the processing and model scripts end to end |

**2. Harmonization (`data_prep/`)** needed only for the cross-platform checks; see `data_prep/README.md`.

**3. Audit (`analysis/`)**

| Script | Output |
|---|---|
| `bayes_error_corrected_bound.py`, `bayes_error_corrected_bound_table11.py` | Attainability bound with bootstrap interval; observed-accuracy sensitivity version |
| `k_sweep.py`, `k_sweep_uncertainty.py` | Partner-count sweep, k = 1 to 50, with seed intervals |
| `k20_seed_sensitivity.py` | Seed distribution at k = 20 |
| `seed_aware_inference.py`, `k1_learned_model_all_thresholds.py` | Single-partner (k = 1) inference and equivalence tests |
| `regenerate_appendix_seed_arrays.py` | Per-seed arrays for Appendix Figure A2 |
| `seed_controls_unified.py` | Same-label, opposite-label, label-permuted, random and predicted-label pairing |
| `gaussian_partner_checks.py`, `sqrtk_simulation_and_controls.py` | Gaussian partner prediction and sqrt(k) simulations |
| `recalibrated_bound.py` | Bound under cross-fitted Platt and isotonic recalibration |
| `multiple_comparison_correction_v2.py` | Holm and Benjamini-Hochberg correction |
| `calibration_metrics.py`, `calibration_metrics_ci.py` | Calibration slope, intercept, ECE, ICI |
| `leave_one_series_out.py` | Leave-one-series-out retrain |
| `score_fsqn_vs_baseline.py` | Baseline, FSQN and ComBat scoring on the external cohorts |

**4. Figures**

```bash
cd figures && for f in build_figure*.py; do python "$f"; done
```

## Data

All inputs are public GEO records and a CC-BY-4.0 Zenodo archive (doi:10.5281/zenodo.13933763); see `data/README.md`.

## Citation

See `CITATION.cff`.

## License

Code: MIT (`LICENSE`). Datasets keep their original licenses and are not redistributed.
