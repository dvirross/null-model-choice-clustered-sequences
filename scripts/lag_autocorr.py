"""Pooled within-woman autocorrelation at lags 1-4 under H_W, both cohorts (SI Section S7).

Post hoc complement to the generic ordering statistics of scripts/directional_ordering.py
(review item F14): Ecochard et al. (2024) report cycle-length autocorrelation at lag 3 in
their North American data and at lags 2-4 in their European data, while the generic
statistics of SI S7 test lag 1 only. For lag k,
    r_k = sum_{pairs k apart within a woman} x_t x_{t-k} / sum x_t^2,
with x centred at each woman's own mean (centring and denominator are fixed under H_W).
The within-woman permutations use the same generator, seed and call sequence as
directional_ordering.py (B = 50,000, seed 17), so r_1 reproduces its cached value exactly
(asserted). Two-sided Monte Carlo p as in patterns.two_sided_p; Holm over lags 2-4, a
family separate from the three statistics of the SI S7 ordering table.

Usage (from the repository root): python scripts/lag_autocorr.py  -> results/lag_autocorr.json
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from patterns import load_data, two_sided_p, holm_adjust
from directional_ordering import within_perm_index, B_ORDER, SEED_ORDER
from provenance import meta

ROOT = os.path.join(os.path.dirname(__file__), "..")
COHORTS = {"Marquette": ("data/FilteredData.csv", "results/directional_ordering.json"),
           "Utah": ("external_replication/data/sequences.csv", "results/directional_ordering_utah.json")}
LAGS = (1, 2, 3, 4)


class LagStats:
    def __init__(self, H, wid):
        n_w = wid.max() + 1
        self.mean_at = (np.bincount(wid, weights=H, minlength=n_w) / np.bincount(wid, minlength=n_w))[wid]
        self.same = {k: wid[k:] == wid[:-k] for k in LAGS}       # position t has an in-woman partner k back

    def __call__(self, X):
        x = X - self.mean_at
        den = np.sum(x * x)
        return np.array([np.sum((x[k:] * x[:-k])[self.same[k]]) / den for k in LAGS])


def run(data, B=B_ORDER, seed=SEED_ORDER):
    H, wid, bounds = load_data(os.path.join(ROOT, data))
    Hf = H.astype(float)
    f = LagStats(Hf, wid)
    obs = f(Hf)
    rng = np.random.default_rng(seed)
    null = np.empty((B, len(LAGS)))
    for r in range(B):
        null[r] = f(Hf[within_perm_index(wid, rng)])
    p = np.array([two_sided_p(null[:, j], obs[j]) for j in range(len(LAGS))])
    holm = np.r_[np.nan, holm_adjust(p[1:])]
    out = {}
    for j, k in enumerate(LAGS):
        out[f"r{k}"] = dict(lag=k, observed=round(float(obs[j]), 4), null_mean=round(float(null[:, j].mean()), 4),
                            null_sd=round(float(null[:, j].std(ddof=1)), 4),
                            z=round(float((obs[j] - null[:, j].mean()) / null[:, j].std(ddof=1)), 2),
                            p_two=round(float(p[j]), 5),
                            holm_lags_2_4=None if k == 1 else round(float(holm[j]), 5))
    return out, len(bounds), len(H)


if __name__ == "__main__":
    res = {}
    for name, (data, cached) in COHORTS.items():
        out, nw, nc = run(data)
        ref = json.load(open(os.path.join(ROOT, cached)))["ordering_HW"]["lag1_autocorrelation"]
        assert out["r1"]["observed"] == ref["observed"] and out["r1"]["null_mean"] == ref["null_mean"] \
            and out["r1"]["p_two"] == ref["p_two"], f"{name}: r1 does not reproduce directional_ordering"
        res[name] = dict(n_women=nw, n_cycles=nc, **out)
        print(name, {k: (v["observed"], v["null_mean"], v["z"], v["p_two"], v["holm_lags_2_4"]) for k, v in out.items()})
    o = meta(description="post hoc pooled within-woman autocorrelation at lags 1-4 under H_W (review F14; SI S7); "
                         "r1 reproduces results/directional_ordering*.json",
             B=B_ORDER, seed=SEED_ORDER, cohorts=res)
    with open(os.path.join(ROOT, "results", "lag_autocorr.json"), "w") as fh:
        json.dump(o, fh, indent=1)
