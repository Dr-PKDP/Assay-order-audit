# Data

`data/raw/` and `data/processed/` are not tracked (about 1.4 GB, files up to 386 MB). All inputs are public and need no data use agreement.

## Raw inputs (`data/raw/`)

| File | Source | Used for |
|---|---|---|
| `GSE33000_series_matrix.txt.gz`, `GSE44770_series_matrix.txt.gz` | NCBI GEO | Stage-1 mRNA primary cohort |
| `GSE80970_series_matrix.txt.gz` | NCBI GEO | Stage-2 methylation primary cohort |
| `GSE118553_series_matrix.txt.gz` | NCBI GEO | Stage-1 external cohort 1 |
| `GSE5281_series_matrix.txt.gz` | NCBI GEO | Stage-1 external cohort 2 |
| `GSE134379_processedSamples_mtgAD.txt.gz`, `GSE134379_processedSamples_mtgND.txt.gz` | NCBI GEO supplementary files | Stage-2 external cohort |
| `GPL570.annot.gz`, `GPL10558.annot.gz` | GEO platform pages | Probe-to-gene mapping |
| `GPL13534_manifest.csv.gz` | GEO platform page or Illumina | Methylation probe annotation |
| `gene_data.csv`, `methylation_data.csv` | Zenodo, doi:10.5281/zenodo.13933763 (Huang, 2024; CC-BY-4.0) | Curated 16,193-gene panel and sample-level features |

`python data_prep/download_raw_data.py` fetches these; if Zenodo refuses scripted access, download the two CSV files from the record page.

## Processed data

```bash
bash scripts/run_external_validation.sh
```

The script checks that every raw file is present, runs `00`, `03`, `04`, `13`, `12`, `05`, `06` and `14` in order, and writes the processed files to `data/processed/`. It copies the existing `results/` to `data/processed/_results_snapshot` first and prints a comparison with the regenerated outputs.
