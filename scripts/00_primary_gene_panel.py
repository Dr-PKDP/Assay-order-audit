"""Write the primary gene panel (feature columns of data/raw/gene_data.csv) to
data/processed/primary_gene_feature_list.csv, the list that scripts 04 and 13
intersect with each external cohort's gene-level matrix."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
cols = pd.read_csv(ROOT / "data" / "raw" / "gene_data.csv", nrows=0).columns
genes = [c for c in cols if c not in ("sample", "label")]

out = ROOT / "data" / "processed"
out.mkdir(parents=True, exist_ok=True)
pd.Series(genes).to_csv(out / "primary_gene_feature_list.csv", header=False, index=False)
print(f"primary panel: {len(genes)} genes -> {out / 'primary_gene_feature_list.csv'}")
