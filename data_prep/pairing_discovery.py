"""
pairing_discovery.py

Looks for donor identifiers that link GSE134379 (Banner middle temporal gyrus,
Illumina 450K) to GSE132903 (Banner middle temporal gyrus, Illumina HT-12
expression), the only pair of public series known to share donors. The script
downloads the two series matrices (metadata only), lists every characteristic
field, and reports identifiers that occur in both records.

A linked donor set would allow the single-partner (k = 1) estimate to be tested
against genuine pairs. If no field is shared, the sample-level link is not in GEO
and the paired control needs the donor table of the source publication.

Outputs
  data/raw/GSE132903_series_matrix.txt.gz, GSE134379_series_matrix.txt.gz
  results/pairing_discovery.json
  results/pairing_discovery_fields.csv
"""
import gzip
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, RES = ROOT / "data" / "raw", ROOT / "results"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/{}nnn/{}/matrix/{}_series_matrix.txt.gz"


def fetch(gse):
    path = RAW / f"{gse}_series_matrix.txt.gz"
    if not path.exists():
        urllib.request.urlretrieve(URL.format(gse[:-3], gse, gse), path)
    return path


def header(path):
    lines = {}
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                k, *v = line.rstrip("\n").split("\t")
                lines.setdefault(k, []).append([x.strip('"') for x in v])
    return lines


report, fields = {}, []
tokens = {}
for gse in ("GSE132903", "GSE134379"):
    h = header(fetch(gse))
    n = len(h["!Sample_geo_accession"][0])
    report[gse] = {"n_samples": n}
    ids = set()
    for k, rows in h.items():
        for r in rows:
            vals = [v.split(":", 1)[1].strip() if k == "!Sample_characteristics_ch1" and ":" in v else v for v in r]
            name = r[0].split(":")[0].strip() if k == "!Sample_characteristics_ch1" and ":" in r[0] else k
            fields.append({"series": gse, "field": name, "n_unique": len(set(vals)), "example": vals[0][:80]})
            if len(set(vals)) > 1 and len(set(vals)) >= 0.5 * n:
                ids.update(v for v in vals if v)
    tokens[gse] = ids
    report[gse]["id_like_values"] = len(ids)

shared = sorted(tokens["GSE132903"] & tokens["GSE134379"])
report["shared_values"] = shared[:50]
report["n_shared_values"] = len(shared)
pd.DataFrame(fields).to_csv(RES / "pairing_discovery_fields.csv", index=False)
json.dump(report, open(RES / "pairing_discovery.json", "w"), indent=2)
print(json.dumps(report, indent=2))
print(pd.DataFrame(fields).drop_duplicates(["series", "field"]).to_string(index=False))
