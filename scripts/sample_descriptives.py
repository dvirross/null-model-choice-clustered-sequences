"""Per-woman demographic fields of the analysed Marquette sample (descriptive only).

Reports, for the 118 analysed women, how many have the archived demographic fields
filled in, with age, number of pregnancies (Numberpreg), number of living children
(Livingkids) and the undocumented Religion code. Each field is taken from the
woman's first row (the archive repeats it on every row of a woman). No inference.

    python scripts/sample_descriptives.py      -> results/sample_descriptives.json
"""
import json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from provenance import meta, ROOT, DATA

d = pd.read_csv(DATA, encoding="utf-8-sig")
COLS = ["Age", "Numberpreg", "Livingkids", "Religion"]
for col in COLS:  # blank cells (spaces) on all but the first row of a woman -> NaN
    d[col] = pd.to_numeric(d[col], errors="coerce")
# the fields are recorded at most once per woman (no conflicting values); check it
for col in COLS:
    assert (d.groupby("ClientID")[col].nunique(dropna=True) <= 1).all(), col
w = d.groupby("ClientID")[COLS].first()  # first non-missing value per woman

out = dict(n_women=int(len(w)), n_cycles=int(len(d)))
for col in COLS:
    s = w[col].dropna()
    out[col] = dict(n_recorded=int(s.size), mean=float(s.mean()), sd=float(s.std()),
                    median=float(s.median()), q1=float(s.quantile(.25)), q3=float(s.quantile(.75)),
                    min=float(s.min()), max=float(s.max()),
                    counts={str(int(k)): int(v) for k, v in s.value_counts().sort_index().items()})
same = w["Age"].notna() == w["Numberpreg"].notna()
out["same_women_for_age_and_parity"] = bool(same.all())
out["provenance"] = meta()
path = os.path.join(ROOT, "results", "sample_descriptives.json")
with open(path, "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))
