"""How much of the heterogeneity factor is explained by differences in typical cycle length?

Post hoc (pre-submission review, 2026-12-24). The global null H_G pools all
intervals; H_W keeps each woman's multiset. An intermediate reference keeps each woman's
own typical length but pools the deviations around it:

    m_i   = each woman's mean interval, rounded half up to an integer day,
    d_ik  = H_ik - m_i                      (deviations from her own rounded mean),
    H*_ik = m_i + d_pi(ik)                  (pi a uniform permutation of all deviations).

Under this "mean-centred global" reference women differ in location only; their spread is
pooled. Its expected counts lie between H_G (no between-woman differences) and H_W (all
of each woman's distribution kept), so the share of the Haflaga gap mu_W - mu_G that it
closes measures how much of the heterogeneity factor is due to typical length alone.
A median-centred variant is reported for comparison.

Monte Carlo, B = 10,000 per cohort and centring, seeds 2412 (Marquette) and 2413 (Utah).
Usage (from the repository root): python scripts/mean_centred_null.py
  -> results/mean_centred_null.json   (about 2 minutes, one core)
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from patterns import load_data, Counter, weekly_anchor_set, PATTERN_LABELS  # noqa: E402
from provenance import meta  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
COHORTS = {"Marquette": ("data/FilteredData.csv", "results/null_replicates.npz"),
           "Utah": ("external_replication/data/sequences.csv", "external_replication/results/null_replicates.npz")}
SEEDS = {"Marquette": 2412, "Utah": 2413}
B = 10_000


def centres(H, bounds, how):
    m = np.empty(len(H), np.int64)
    for s, f in bounds:
        v = np.mean(H[s:f]) if how == "mean" else np.median(H[s:f])
        m[s:f] = int(np.floor(v + 0.5))
    return m


def main():
    out = {"labels": list(PATTERN_LABELS), "B": B, "seeds": SEEDS,
           "note": "post hoc (pre-submission review, 2026-12-24)"}
    for name, (csv, npz) in COHORTS.items():
        H, wid, bounds = load_data(os.path.join(ROOT, csv))
        H = H.astype(np.int64)
        c = Counter(wid, weekly_anchor_set(H))
        z = np.load(os.path.join(ROOT, npz))
        mu_G = z["perm"].mean(0)
        mu_W = z["within"].mean(0)
        rng = np.random.default_rng(SEEDS[name])
        res = {"mu_G": mu_G.round(3).tolist(), "mu_W": mu_W.round(3).tolist()}
        for how in ("mean", "median"):
            m = centres(H, bounds, how)
            dev = H - m
            R = np.array([c.count(m + rng.permutation(dev)) for _ in range(B)], float)
            mu_C = R.mean(0)
            share = (mu_C - mu_G) / (mu_W - mu_G)
            res[how + "_centred"] = {"mean": mu_C.round(3).tolist(),
                                     "mc_se": (R.std(0, ddof=1) / np.sqrt(B)).round(3).tolist(),
                                     "share_of_gap_closed": share.round(3).tolist()}
        out[name] = res
        print(f"== {name}")
        for j, lab in enumerate(PATTERN_LABELS):
            print(f"  {lab:15s} mu_G {mu_G[j]:6.2f}  mean-centred {res['mean_centred']['mean'][j]:6.2f} "
                  f"(share {res['mean_centred']['share_of_gap_closed'][j]:+.2f})  "
                  f"median-centred {res['median_centred']['mean'][j]:6.2f}  mu_W {mu_W[j]:6.2f}")
    out["provenance"] = meta()
    with open(os.path.join(ROOT, "results", "mean_centred_null.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
