"""Closed-form conditional expectations of the five pattern counts (SI Section S11).

For every pattern the count is the number of maximal blocks of a per-position flag that looks
at a window of w consecutive intervals (Haflaga, Dilug: w = 3; Week, Week-Dilug: w = 2;
Dilug-in-Dilug: w = 4), and two adjacent flags hold exactly when a window of w + 1 intervals
satisfies the pattern. Hence, for one woman with n intervals and any null under which her
sequence is exchangeable, the conditional expectation given what the null fixes is

    E_0(R | C) = (n - w + 1) P_w - (n - w) P_{w+1},

with P_k the probability that k fixed positions satisfy the pattern: falling factorials of
the woman's own value counts under H_W, of the pooled counts under H_G (her block is a set of
fixed positions in one permutation of all values), and products of pooled proportions under
H_iid (and of her own proportions for the within-woman bootstrap). These are conditional
expectations, not expectations over a population model. The script compares them with the
means of the cached Monte Carlo replicates of both cohorts. No random numbers are drawn.

Usage (from the repository root): python scripts/exact_means.py  -> results/exact_means.json
"""
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from patterns import load_data, weekly_anchor_set, WEEK_DILUG_ANCHORS, PATTERN_LABELS
from provenance import meta

ROOT = os.path.join(os.path.dirname(__file__), "..")
COHORTS = {"Marquette": ("data/FilteredData.csv", "results/null_replicates.npz"),
           "Utah": ("external_replication/data/sequences.csv", "external_replication/results/null_replicates.npz")}


def windows(H, label):
    """Value tuples of the w-window and of the (w+1)-window that satisfy the pattern's flag."""
    vals = np.unique(H); lo, hi = int(vals.min()), int(vals.max())
    ins = lambda T: T[np.isin(T, vals).all(1)]
    if label == "Haflaga":
        return vals, np.c_[vals, vals, vals], np.c_[vals, vals, vals, vals]
    if label in ("Week", "Week-Dilug"):
        A = np.array(sorted(weekly_anchor_set(H)) if label == "Week" else
                     [v for v in sorted(WEEK_DILUG_ANCHORS) if lo <= v <= hi])
        A = A[np.isin(A, vals)]
        return vals, np.c_[A, A], np.c_[A, A, A]
    R = np.arange(-(hi - lo), hi - lo + 1)
    if label == "Dilug":                      # constant non-zero first difference d
        x, d = np.array([(a, d) for a in vals for d in R if d != 0]).T
        w = np.c_[x, x + d, x + 2 * d]
        return vals, ins(w), ins(np.c_[w, x + 3 * d])
    x, d, e = np.array([(a, d, e) for a in vals for d in R for e in R if e != 0]).T   # constant non-zero second difference e
    w = np.c_[x, x + d, x + 2 * d + e, x + 3 * d + 3 * e]
    return vals, ins(w), ins(np.c_[w, x + 4 * d + 6 * e])


def p_perm(T, vals, c, n):
    """P(k fixed positions show one of the tuples T) for a uniform permutation of n values with counts c."""
    idx = np.searchsorted(vals, T); pr = np.ones(len(T))
    for j in range(T.shape[1]):
        earlier = (T[:, :j] == T[:, [j]]).sum(1)          # copies of the same value already used
        pr *= np.clip(c[idx[:, j]] - earlier, 0, None) / (n - j)
    return pr.sum()


def p_iid(T, vals, p):
    return np.prod(p[np.searchsorted(vals, T)], axis=1).sum()


def exact(H, bounds):
    N = len(H)
    out = {}
    for label in PATTERN_LABELS:
        vals, Tw, To = windows(H, label); w = Tw.shape[1]
        C = np.array([(H == v).sum() for v in vals])
        e = dict(G=0.0, iid=0.0, W=0.0, bootstrap=0.0)
        PwG, PoG = p_perm(Tw, vals, C, N), p_perm(To, vals, C, N)
        PwI, PoI = p_iid(Tw, vals, C / N), p_iid(To, vals, C / N)
        for s, f in bounds:
            n = f - s; h = H[s:f]; c = np.array([(h == v).sum() for v in vals])
            e["G"] += (n - w + 1) * PwG - (n - w) * PoG
            e["iid"] += (n - w + 1) * PwI - (n - w) * PoI
            e["W"] += (n - w + 1) * p_perm(Tw, vals, c, n) - (n - w) * p_perm(To, vals, c, n)
            e["bootstrap"] += (n - w + 1) * p_iid(Tw, vals, c / n) - (n - w) * p_iid(To, vals, c / n)
        out[label] = dict(window=int(w), **{k: float(v) for k, v in e.items()})
    return out


if __name__ == "__main__":
    res = {}
    for name, (data, npz) in COHORTS.items():
        H, wid, bounds = load_data(os.path.join(ROOT, data)); H = np.asarray(H, int)
        ex = exact(H, bounds)
        R = np.load(os.path.join(ROOT, npz)); B = R["perm"].shape[0]
        mc = {"G": R["perm"], "iid": R["multi"], "W": R["within"]}
        rows = []
        for j, label in enumerate(PATTERN_LABELS):
            for k in ("G", "iid", "W"):
                m = float(mc[k][:, j].mean()); se = float(mc[k][:, j].std(ddof=1) / np.sqrt(B))
                rows.append(dict(pattern=label, null=k, exact=round(ex[label][k], 4), mc_mean=round(m, 4),
                                 mc_se=round(se, 4), z=round((m - ex[label][k]) / se, 3)))
        z = np.array([r["z"] for r in rows])
        res[name] = dict(n_women=len(bounds), n_cycles=int(len(H)), B=int(B), exact=ex, comparison=rows,
                         max_abs_z=round(float(np.abs(z).max()), 3), sum_z2=round(float((z ** 2).sum()), 2))
        print(f"{name}: max |z| {res[name]['max_abs_z']}, sum z^2 {res[name]['sum_z2']} over {len(z)} cells")
    allz = np.array([r["z"] for c in res.values() for r in c["comparison"]])
    out = meta(description="closed-form conditional expectations of the five counts under H_G, H_iid, H_W and the "
                           "within-woman bootstrap, compared with the cached Monte Carlo means (SI Section S11)",
               cohorts=res, all_cells=dict(n=int(len(allz)), max_abs_z=round(float(np.abs(allz).max()), 3),
                                           sum_z2=round(float((allz ** 2).sum()), 2)))
    with open(os.path.join(ROOT, "results", "exact_means.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("all:", out["all_cells"])
