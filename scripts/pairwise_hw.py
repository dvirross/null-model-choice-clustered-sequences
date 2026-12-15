"""Pairwise rate correlations (SI Section S1) referred to the within-woman null H_W.

The SI pairwise analysis permutes one per-woman rate vector across women (marginal
independence). That reference ignores between-woman heterogeneity: women whose own
multisets favour repetition produce more of several patterns, which induces positive
rate correlations even when order is exchangeable within each woman (review item F11).
Here each pair's observed Spearman correlation of per-woman rates (events / n_i) is
compared with its distribution over the cached H_W replicates (results/null_replicates.npz,
`within_by_woman`, seed 17, B = 50,000), which keep every woman's multiset. Two-sided
p as in patterns.two_sided_p; Holm over the ten pairs. No new random numbers.

Usage (from the repository root): python scripts/pairwise_hw.py  -> results/pairwise_hw.json
"""
import sys, os, json
from itertools import combinations
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from patterns import load_data, weekly_anchor_set, Counter, two_sided_p, holm_adjust, PATTERN_LABELS
from provenance import meta

ROOT = os.path.join(os.path.dirname(__file__), "..")
H, wid, bounds = load_data(os.path.join(ROOT, "data", "FilteredData.csv"))
n_w = len(bounds)
n_i = np.array([f - s for s, f in bounds], float)
C = Counter(wid, weekly_anchor_set(H))
pw = C.count_by_woman(H, n_w).astype(float)
R = np.load(os.path.join(ROOT, "results", "null_replicates.npz"))
wbw = R["within_by_woman"]                      # (B, n_women, 5)
assert np.array_equal(wbw.sum(1), R["within"]), "per-woman replicates must sum to the cached H_W counts"
B = wbw.shape[0]


def centred_ranks(rates, axis):
    rk = stats.rankdata(rates, axis=axis)        # average ranks for ties, as scipy.stats.spearmanr
    return rk - rk.mean(axis=axis, keepdims=True)


obs_rk = centred_ranks(pw / n_i[:, None], axis=0)                     # (n_women, 5)
null_rk = np.empty(wbw.shape, np.float32)
for s in range(0, B, 5000):                                            # chunked to bound memory
    null_rk[s:s + 5000] = centred_ranks(wbw[s:s + 5000] / n_i[None, :, None], axis=1)

pairs, p_raw = [], []
for (a, la), (b, lb) in combinations(enumerate(PATTERN_LABELS), 2):
    r_obs = float((obs_rk[:, a] * obs_rk[:, b]).sum() / np.sqrt((obs_rk[:, a] ** 2).sum() * (obs_rk[:, b] ** 2).sum()))
    assert abs(r_obs - stats.spearmanr(pw[:, a] / n_i, pw[:, b] / n_i)[0]) < 1e-9
    xa, xb = null_rk[:, :, a].astype(float), null_rk[:, :, b].astype(float)
    den = np.sqrt((xa ** 2).sum(1) * (xb ** 2).sum(1))
    r_null = np.where(den > 0, (xa * xb).sum(1) / np.where(den > 0, den, 1), np.nan)
    ok = ~np.isnan(r_null)
    p = two_sided_p(r_null[ok], r_obs)
    p_raw.append(p)
    pairs.append(dict(pair=f"{la} x {lb}", r_obs=round(r_obs, 3), null_mean=round(float(r_null[ok].mean()), 3),
                      null_sd=round(float(r_null[ok].std(ddof=1)), 3), n_valid=int(ok.sum()), p_hw=round(float(p), 4)))
for q, h in zip(pairs, holm_adjust(p_raw)):
    q["p_hw_holm"] = round(float(h), 3)
pairs.sort(key=lambda q: q["p_hw"])
out = meta(description="SI S1 pairwise rate Spearman correlations referred to the cached H_W replicates (review F11); "
                       "reported in SI Section S1.5 and Table S1 (columns p_W) and in Section 4.4 of the article",
           B=int(B), seed_of_replicates=int(R["seed"]), pairs=pairs)
with open(os.path.join(ROOT, "results", "pairwise_hw.json"), "w") as fh:
    json.dump(out, fh, indent=1)
for q in pairs:
    print(f"{q['pair']:<32} r={q['r_obs']:+.3f}  H_W mean {q['null_mean']:+.3f} (SD {q['null_sd']:.3f})  "
          f"p_W={q['p_hw']:.4f}  Holm={q['p_hw_holm']:.3f}  valid={q['n_valid']}")
