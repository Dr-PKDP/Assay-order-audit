"""
pairing_link.py

Links GSE134379 (450K methylation, Banner brain bank) to GSE132903 (HT-12
expression, Banner middle temporal gyrus) through the case number embedded in
the sample description (for example "08-81" in the GSE132903 description "ND_1_08-81" and "03--34"
in the GSE134379 title "AD, CBL sample 03--34"). A link is accepted as evidence only if matched pairs agree on
diagnosis and age more often than chance, so the script reports concordance
for the matched pairs and for randomly shuffled pairs.

Needs data/raw/GSE132903_series_matrix.txt.gz and GSE134379_series_matrix.txt.gz
(written by data_prep/pairing_discovery.py).

Outputs
  results/pairing_link.csv
  results/pairing_link.json
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
KEY = re.compile(r"(\d{2})\s*-+\s*(\d+)")


def table(gse):
    cols = {}
    with gzip.open(RAW / f"{gse}_series_matrix.txt.gz", "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                k, *v = line.rstrip("\n").split("\t")
                v = [x.strip('"') for x in v]
                if k == "!Sample_characteristics_ch1":
                    name = v[0].split(":")[0].strip().lower() if ":" in v[0] else f"char{len(cols)}"
                    cols[name] = [x.split(":", 1)[1].strip() if ":" in x else x for x in v]
                elif len(v) > 1:
                    cols.setdefault(k[len("!Sample_"):], v)
    return pd.DataFrame(cols)


def num(x):
    m = re.search(r"\d+(\.\d+)?", str(x))
    return float(m.group()) if m else np.nan


rna, met = table("GSE132903"), table("GSE134379")
print("RNA columns:", list(rna.columns)[:20])
print("methylation columns:", list(met.columns)[:20])
rna["key"] = rna["description"].map(lambda s: "-".join(str(int(g)) for g in KEY.search(s).groups()) if KEY.search(s) else None)
rna["age"] = rna[[c for c in rna.columns if c.startswith("expired_age")][0]].map(num)
rna["dx"] = rna["diagnosis"].str.upper().str[:2].map(lambda s: "AD" if s == "AD" else "ND")
region = next(c for c in met.columns if "region" in c)
met = met[met[region].str.upper().str.contains("MTG")].copy()
met["key"] = met["title"].map(lambda s: "-".join(str(int(g)) for g in KEY.search(s).groups()) if KEY.search(s) else None)
met["age"] = met["age"].map(num)
met["dx"] = met["diagnosis"].str.upper().str[:2].map(lambda s: "AD" if s == "AD" else "ND")
print(f"MTG methylation samples: {len(met)}; with key: {met['key'].notna().sum()}; "
      f"RNA samples: {len(rna)}; with key: {rna['key'].notna().sum()}")

pair = met.dropna(subset=["key"]).merge(rna.dropna(subset=["key"]), on="key", suffixes=("_met", "_rna"))
pair["dx_agree"] = pair["dx_met"] == pair["dx_rna"]
pair["sex_agree"] = pair["gender"].str.upper().str[0] == pair["sex"].str.upper().str[0]
pair["age_agree"] = (pair["age_met"] - pair["age_rna"]).abs() <= 1
pair.to_csv(RES / "pairing_link.csv", index=False)

rng = np.random.default_rng(0)
shuf = [(met["dx"].to_numpy()[rng.integers(0, len(met), len(pair))] == pair["dx_rna"].to_numpy()).mean()
        for _ in range(1000)]
out = {"n_met_mtg": int(len(met)), "n_rna": int(len(rna)), "n_linked": int(len(pair)),
       "n_linked_unique_keys": int(pair["key"].nunique()),
       "dx_agreement": round(float(pair["dx_agree"].mean()), 3) if len(pair) else None,
       "dx_agreement_shuffled_mean": round(float(np.mean(shuf)), 3),
       "sex_agreement": round(float(pair["sex_agree"].mean()), 3) if len(pair) else None,
       "age_within_1yr": round(float(pair["age_agree"].mean()), 3) if len(pair) else None,
       "linked_by_diagnosis": pair["dx_rna"].value_counts().to_dict() if len(pair) else {}}
json.dump(out, open(RES / "pairing_link.json", "w"), indent=2)
print(json.dumps(out, indent=2))
