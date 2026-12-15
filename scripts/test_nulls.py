"""Assertion checks for the null generators, the inference helpers and the cached replicates.

Complements the counting-code equivalence test in scripts/patterns.py. Each check is
built so that a plausible implementation error makes it fail:
  - perm_within: each woman's sorted multiset and n_i are kept, no value crosses a woman
    boundary, the last cycle of a woman moves in some draws, and the output is not the
    observed sequence;
  - perm_global: the pooled multiset is kept and values do cross women;
  - multinomial_iid: draws use the pooled support, frequencies match the pooled relative
    frequencies (with replacement: the multiset is not fixed);
  - two_sided_p: min{1, 2 min((b+ + 1)/(B+1), (b- + 1)/(B+1))} on toy arrays (the +1 is present);
  - holm_adjust: matches a hand-computed Holm vector and differs from Bonferroni;
  - mahalanobis_test: matches a hand computation with the full covariance and differs from a
    diagonal-covariance version on correlated toy data;
  - driver vs cache: the first N_CHECK replicates of the scripts/rerun_nulls.py loop (seed and B
    read from results/null_replicates.npz) equal the cached rows of all four arrays.

Usage (from any directory): python scripts/test_nulls.py
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from patterns import (load_data, weekly_anchor_set, Counter, perm_global, perm_within, multinomial_iid,
                      two_sided_p, holm_adjust, mahalanobis_test)

N_CHECK = 300
H, wid, bounds = load_data(os.path.join(ROOT, "data", "FilteredData.csv"))
n_w = len(bounds)
passed = []


def check(name, cond):
    assert cond, f"FAILED: {name}"
    passed.append(name)


# ── perm_within ────────────────────────────────────────────────────────────────
rng = np.random.default_rng(12345)
last_idx = np.array([f - 1 for s, f in bounds])
movable = np.array([len(np.unique(H[s:f])) > 1 for s, f in bounds])
last_moved = np.zeros(n_w, bool)
identical = 0
for _ in range(200):
    X = perm_within(H, bounds, rng)
    for i, (s, f) in enumerate(bounds):
        if not np.array_equal(np.sort(X[s:f]), np.sort(H[s:f])):
            raise AssertionError(f"FAILED: perm_within changed woman {i}'s multiset")
    last_moved |= X[last_idx] != H[last_idx]
    identical += np.array_equal(X, H)
check("perm_within keeps every woman's multiset and n_i (200 draws)", True)
check("perm_within moves the last cycle of every woman with >1 distinct value", np.all(last_moved[movable]))
check("perm_within does not return the observed sequence", identical == 0)

# ── perm_global ────────────────────────────────────────────────────────────────
X = perm_global(H, rng)
check("perm_global keeps the pooled multiset", np.array_equal(np.sort(X), np.sort(H)))
check("perm_global moves values across women",
      any(not np.array_equal(np.sort(X[s:f]), np.sort(H[s:f])) for s, f in bounds))

# ── multinomial_iid ────────────────────────────────────────────────────────────
vals, cnt = np.unique(H, return_counts=True)
probs = cnt / cnt.sum()
D = np.concatenate([multinomial_iid(H, rng, vals, probs) for _ in range(400)])
check("multinomial_iid draws only pooled support values", np.isin(D, vals).all())
freq = np.array([(D == v).mean() for v in vals])
se = np.sqrt(probs * (1 - probs) / len(D))
check("multinomial_iid frequencies match pooled relative frequencies (|z| < 5)", np.all(np.abs(freq - probs) < 5 * se + 1e-12))
check("multinomial_iid samples with replacement (multiset not fixed)",
      not np.array_equal(np.sort(multinomial_iid(H, rng, vals, probs)), np.sort(H)))
check("multinomial_iid default arguments use pooled frequencies",
      np.isin(multinomial_iid(H, np.random.default_rng(1)), vals).all())

# ── two_sided_p ────────────────────────────────────────────────────────────────
null = np.array([0, 1, 1, 2, 2, 2, 3, 3, 4, 9])
B = len(null)
for obs in (-1, 0, 2, 3, 9, 10):
    up = (np.sum(null >= obs) + 1) / (B + 1)
    lo = (np.sum(null <= obs) + 1) / (B + 1)
    check(f"two_sided_p formula at obs={obs}", np.isclose(two_sided_p(null, obs), min(1.0, 2 * min(up, lo))))
check("two_sided_p has the +1 (never 0)", two_sided_p(null, 100) == 2 / (B + 1))
check("two_sided_p is capped at 1", two_sided_p(null, 2) == 1.0)

# ── holm_adjust ────────────────────────────────────────────────────────────────
p = np.array([0.01, 0.04, 0.03, 0.005, 0.2])
# sorted: .005 (x5 = .025), .01 (x4 = .04), .03 (x3 = .09), .04 (x2 = .08 -> monotone .09), .2 (x1 = .2)
holm_hand = np.array([0.04, 0.09, 0.09, 0.025, 0.2])
check("holm_adjust matches the hand-computed Holm vector", np.allclose(holm_adjust(p), holm_hand))
check("holm_adjust differs from Bonferroni", not np.allclose(holm_adjust(p), np.minimum(1, 5 * p)))
check("holm_adjust caps at 1", holm_adjust(np.array([0.5, 0.6]))[1] == 1.0)

# ── mahalanobis_test ───────────────────────────────────────────────────────────
r = np.random.default_rng(7)
Z = r.standard_normal((5000, 2))
Rtoy = np.column_stack([Z[:, 0], 0.9 * Z[:, 0] + np.sqrt(1 - 0.81) * Z[:, 1]])
obs = np.array([1.0, -1.0])
DM, pj, dmn, Sig = mahalanobis_test(Rtoy, obs)
mu = Rtoy.mean(0); S = np.cov(Rtoy.T)
DM_hand = float(np.sqrt((obs - mu) @ np.linalg.solve(S, obs - mu)))
DM_diag = float(np.sqrt(((obs - mu) ** 2 / np.diag(S)).sum()))
check("mahalanobis_test matches a full-covariance hand computation", np.isclose(DM, DM_hand))
check("mahalanobis_test differs from a diagonal-covariance version", abs(DM - DM_diag) > 0.5)
check("mahalanobis_test p = (#{D >= D_obs} + 1)/(B + 1)", np.isclose(pj, (np.sum(dmn >= DM) + 1) / (len(dmn) + 1)))
DM_s, _, _, _ = mahalanobis_test(Rtoy[2500:], obs, ref=Rtoy[:2500])
check("mahalanobis_test ref= uses the reference batch for mu/Sigma", not np.isclose(DM_s, DM))

# ── driver vs cached replicates ────────────────────────────────────────────────
npz = os.path.join(ROOT, "results", "null_replicates.npz")
R = np.load(npz)
C = Counter(wid, weekly_anchor_set(H))
check("cached observed counts equal the counter on the data", np.array_equal(R["observed"], C.count(H)))
check("cached n_cycles / n_women match the data", int(R["n_cycles"]) == len(H) and int(R["n_women"]) == n_w)
rng = np.random.default_rng(int(R["seed"]))
perm = R["perm"]; multi = R["multi"]; within = R["within"]; wbw = R["within_by_woman"]
for k in range(N_CHECK):          # same calls in the same order as scripts/rerun_nulls.py
    g = C.count(perm_global(H, rng))
    m = C.count(multinomial_iid(H, rng, vals, probs))
    bw = C.count_by_woman(perm_within(H, bounds, rng), n_w)
    if not (np.array_equal(g, perm[k]) and np.array_equal(m, multi[k]) and np.array_equal(bw, wbw[k])
            and np.array_equal(bw.sum(0), within[k])):
        raise AssertionError(f"FAILED: rerun_nulls loop differs from the cache at replicate {k}")
check(f"first {N_CHECK} replicates of the rerun_nulls.py loop equal the cache (seed {int(R['seed'])})", True)
check("within equals the per-woman array summed over women (all B)", np.array_equal(wbw.sum(1, dtype=np.int32), within))

for n in passed:
    print("ok  ", n)
print(f"{len(passed)} checks passed")
