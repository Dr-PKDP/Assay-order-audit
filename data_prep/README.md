# data_prep

Probe annotation, sample filtering and harmonization for the cross-platform checks on GSE118553 (GPL10558) and GSE5281 (GPL570). The primary pipeline in `scripts/` does not need this folder.

## Steps

1. `download_raw_data.py` fetches the GEO series matrices and the Zenodo gene panel into `data/raw/`.
2. Probe-to-gene annotation:
   - `get_platform_annotation_biomart.py` queries Ensembl BioMart (GPL570).
   - `get_platform_annotation.R` builds the GPL10558 table from Bioconductor `illuminaHumanv4.db`; Ensembl has no attribute for HT-12 v4. `GPL10558_FROM_ANNOT=1` uses `GPL10558.annot.gz` instead.
   - `check_annotation_files.py` reports coverage and the share of probes that map to several genes.
3. `inspect_sample_metadata.py` lists the tissue and diagnosis fields of a series matrix.
4. `filter_gse118553_samples.py` keeps frontal cortex AD and control samples (63); `filter_gse5281_samples.py` keeps superior frontal gyrus samples (34). Each writes a labels file.
5. `collapse_probes_to_genes.py` converts probe-level to gene-level expression. `--mode drop` discards probes that map to several genes; `--mode first` keeps the first listed gene.
6. `fsqn_harmonization.py` maps each external gene's distribution onto the training cohort's distribution (feature-specific quantile normalization), using `gene_data.csv` as the reference.
7. `combat_harmonization.py` applies ComBat (neuroCombat) with the training cohort as reference batch and no diagnosis covariate.

## Runs

`run_harmonization.sh` runs steps 2 to 7 for both cohorts and scores baseline, FSQN and ComBat with `analysis/score_fsqn_vs_baseline.py`. Variables: `SOURCE` (`primary` or `biomart`), `MODE` (`drop` or `first`), `GPL10558_FROM_ANNOT`.

```bash
bash data_prep/run_harmonization.sh                                        # GEO annotation: results/harmonization/
SOURCE=biomart GPL10558_FROM_ANNOT=1 bash data_prep/run_harmonization.sh   # Ensembl route: results/harmonization_biomart/
```

Each run writes per-sample predictions, the scoring log, `run_info.txt` and, under `matrices/`, the gzipped gene-level matrices with `SHA256SUMS.txt`. The repository keeps the BioMart-route outputs. Regenerated FSQN and ComBat matrices can be checked with `cd results/harmonization_biomart/matrices && sha256sum -c --ignore-missing SHA256SUMS.txt`.

`analysis/score_fsqn_vs_baseline.py` takes `--external-combat <path>` for the three-way comparison in one call.
