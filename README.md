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

Python 3.10 or later. The fusion-layer outputs in `results/fusion_audit/` were produced with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.0.5 and statsmodels 0.15.0. Data download and preparation are described in `data/README.md` and `data_prep/README.md`. Scripts use NumPy seed 42 unless a script sets a seed count.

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
| `fusion_audit.py` | Every fusion-layer table from the two out-of-fold files (`results/fusion_audit/`): partner-count sweep, partner controls against the matched mRNA-only meta-model with patient-bootstrap intervals, single-partner inference, prediction-level averaging, model-implied accuracy and Eq. 3 bound (raw, Platt, isotonic), Bayes combination, Stage-2 variance check, DeLong calibration |
| `fusion_audit_extras.py` | Holm-adjusted and simultaneous intervals across the five margin subsets, bagging control (mRNA-only meta-model averaged over the same seeds), L2 penalty scale check with features standardized inside each fold, and fused AUC by partner count against the closed form (`results/fusion_audit/multiplicity.csv`, `bagging_control.csv`, `penalty_scale.csv`, `fused_auc.csv`) |
| `two_level_bootstrap.py` | Two-level bootstrap of the same-label contrasts: resamples the Stage-2 pool within class, draws ten partner sets per replicate for k = 1 and k = 20, refits the meta-model on every draw and resamples patients within each margin subset; percentile intervals, MDE and Holm-adjusted p-values (`results/fusion_audit/two_level_bootstrap.csv`; run `python analysis/two_level_bootstrap.py 2000`, about 3 minutes on two cores) |
| `meta_model_sensitivity.py` | Partner arms repeated with five fusion meta-models (L2 logistic, near-unpenalised logistic, gradient boosting, random forest, one-hidden-layer MLP), each against its own matched mRNA-only baseline on the same folds and seeds; k = 20 arms, k = 1 same-label, null, Gaussian and split-pool arms, patient-bootstrap intervals, arm accuracy against the Eq. 3 bound; the L2 logistic rows reproduce `contrasts.csv` (`results/fusion_audit/meta_model_sensitivity.csv`, `meta_model_sensitivity_summary.json`; run `python analysis/meta_model_sensitivity.py 4 2000`, about 10 minutes on two cores) |
| `paired_reversed_recalibration.py` | Model-implied gain of the role-reversed paired control from raw and from cross-fitted Platt and isotonic recalibrated methylation posteriors, next to the observed true-pair gain (`results/paired_reversed_recalibration.csv`; seconds) |
| `gse5281_marker_check.py` | Neuronal, astrocytic, oligodendrocytic and microglial marker composites in the training brains and GSE5281, their AUC for AD, and their dependence with the Stage-1 probability (`results/gse5281_marker_check.csv`) |
| `methylation_age_sex_check.py` | Age and sex in GSE80970, age + sex only AUC, diagnosis model adjusted for age and sex, and the Stage-2 classifier rerun without sex-chromosome genes (`results/methylation_age_sex_check.json`) |
| `paired_control.py`, `paired_control_contrasts.py` | Positive control on the 195 donors profiled in both GSE132903 (expression) and GSE134379 (methylation): true pairs, single-partner and k = 20 same-label pairing, random partner, within-class correlation, and model-implied gain (`results/paired_control*.csv`, `paired_control.json`, `paired_donor_scores.csv`) |
| `paired_control_reversed.py` | Role-reversed paired control on the same 195 donors: methylation as the first assay and mRNA as the partner, so a conditionally independent partner adds a large gain; true pairs, single-partner and k = 20 same-label pairing, random partner (`results/paired_control_reversed.csv`; needs only `paired_donor_scores.csv`) |
| `data_prep/pairing_discovery.py`, `data_prep/pairing_link.py` | Donor linkage of GSE134379 to GSE132903 through the case number in the sample records, with diagnosis, sex and age agreement checks (`results/pairing_link.json`) |
| `gaussian_partner_checks.py` | Controlled simulation of the identity with Gaussian and Gamma(2) scores |
| `sqrtk_simulation_and_controls.py` | Variance against partner count on the Stage-2 pool; finite-pool simulation |
| `multiple_comparison_correction_v2.py` | Holm and Benjamini-Hochberg correction of the harmonization tests under both probe-to-gene mappings |
| `calibration_metrics.py`, `calibration_metrics_ci.py` | Calibration slope, intercept, ECE, ICI |
| `leave_one_series_out.py` | Leave-one-series-out retrain, excluding brains profiled in both series |
| `methylation_feature_audit.py` | Audit of the methylation feature matrix; GSE134379 under the TSS1500 rule |
| `score_fsqn_vs_baseline.py` | Baseline, FSQN and ComBat scoring on the external cohorts |

**Reruns that need the raw matrices.** `bash scripts/run_revision_reruns.sh` (inside tmux) detects brains profiled in both GSE33000 and GSE44770 (`data_prep/donor_overlap.py`), keeps one profile per brain, log2-transforms the GSE5281 MAS5 signal, reruns the classifiers, harmonization and external validation, audits the methylation features, tabulates age and sex (`data_prep/demographics.py`), regenerates every fusion table, and packs `results/` with the logs into `revision_reruns_results.tar.gz`. The unique-brain cohort has 470 profiles. To reproduce the 697-profile analysis that counts the 227 re-deposited brains twice, delete `data/raw/gene_data_unique.csv` before running; the scripts then fall back to `gene_data.csv`.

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
