"""Dilug and Dilug-in-Dilug under the stricter halachic counting (added 2026-12-13; moved from a reviewer's prototype).

Stricter reading of Dilug (Shach / Taz / Gra, dissertation fn 36): five sightings = four intervals with three
equal non-zero first differences (the standard Dilug used in the paper needs only two equal non-zero first
differences, i.e. three intervals). The Dilug-in-Dilug analogue requires three equal non-zero second
differences (five intervals) instead of two (four intervals). Four statistics per null:
  Dilug standard (3 intervals), Dilug strict (4 intervals), DiD standard (4), DiD strict (5).
Runs are counted exactly as in the prototype: one event per maximal run, counted at its start (the first
position at which the flag holds, with no flag at the previous position), within each woman's segment.

Nulls: H_G (global permutation) and H_W (within-woman permutation), B = 50,000, seed 17. The three streams
(H_G, H_iid, H_W) are drawn from ONE default_rng(17) in the same interleaved order as scripts/rerun_nulls.py
(the H_iid draw is made and discarded), so the H_G and H_W replicates are the very same datasets as in
results/null_replicates.npz; the standard Dilug / DiD columns are asserted equal to the cached ones.
Counting is vectorised; it is asserted equal to the loop counter (the prototype's) on the observed data and on
permuted datasets, and the standard counts are asserted equal to scripts/patterns.py (observed Dilug 61, DiD 27).

Usage: python scripts/strict_dilug.py [B] [seed]      writes results/strict_dilug.json
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from patterns import (load_data, weekly_anchor_set, Counter, perm_global, perm_within, multinomial_iid,
                      two_sided_p)
from provenance import meta

ROOT = os.path.join(os.path.dirname(__file__), "..")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 17
LABELS = ["Dilug standard (3 intervals)", "Dilug strict (4 intervals)",
          "DiD standard (4 intervals)", "DiD strict (5 intervals)"]
KEYS = ["dilug_standard", "dilug_strict", "did_standard", "did_strict"]


def _runs(flag):
    prev = np.r_[False, flag[:-1]]
    return int(np.count_nonzero(flag & ~prev))


def count_loop(H, bounds):
    """Reference (prototype) counter, per woman: standard/strict Dilug and DiD run counts."""
    tot = np.zeros(4, int)
    for s, f in bounds:
        h = H[s:f]; d = np.diff(h); dd = np.diff(d)
        a = (d[1:] == d[:-1]) & (d[1:] != 0)
        b = a[1:] & a[:-1] & (d[2:] == d[:-2])
        c = (dd[1:] == dd[:-1]) & (dd[1:] != 0)
        e = c[1:] & c[:-1]
        tot += [_runs(a), _runs(b), _runs(c), _runs(e)]
    return tot


class FastCounter:
    """Vectorised equivalent of count_loop on the concatenated array (same-woman masks as in patterns.Counter)."""

    def __init__(self, wid):
        n = len(wid)
        def same(k):                      # positions i-k..i all belong to one woman
            m = np.zeros(n, bool); m[k:] = wid[k:] == wid[:-k] if k else True; return m
        self.s2, self.s3, self.s4 = same(2), same(3), same(4)
        # same(k) above only compares endpoints, valid because wid is non-decreasing

    @staticmethod
    def _starts(flag):
        prev = np.zeros_like(flag); prev[1:] = flag[:-1]
        return int(np.count_nonzero(flag & ~prev))

    def count(self, H):
        n = len(H)
        d = np.zeros(n, np.int64); d[1:] = H[1:] - H[:-1]
        dd = np.zeros(n, np.int64); dd[1:] = d[1:] - d[:-1]
        e1 = np.zeros(n, bool); e1[1:] = (d[1:] == d[:-1]) & (d[1:] != 0)       # d_i = d_{i-1} != 0
        dil = self.s2 & e1
        dil4 = dil.copy(); dil4[1:] &= dil[:-1]; dil4 &= self.s3                 # d_i = d_{i-1} = d_{i-2} != 0
        f1 = np.zeros(n, bool); f1[1:] = (dd[1:] == dd[:-1]) & (dd[1:] != 0)    # dd_i = dd_{i-1} != 0
        did = self.s3 & f1
        did5 = did.copy(); did5[1:] &= did[:-1]; did5 &= self.s4                 # dd_i = dd_{i-1} = dd_{i-2} != 0
        return np.array([self._starts(dil), self._starts(dil4), self._starts(did), self._starts(did5)])


def main():
    H, wid, bounds = load_data(os.path.join(ROOT, "data", "FilteredData.csv"))
    n_w = len(bounds)
    assert np.all(np.diff(wid) >= 0)
    FC = FastCounter(wid)
    C = Counter(wid, weekly_anchor_set(H))
    obs = count_loop(H, bounds)
    assert np.array_equal(FC.count(H), obs), "vectorised != loop on observed data"
    pat = C.count(H)                                                  # PATTERN_LABELS order: ..., Dilug [1], ..., DiD [4]
    assert obs[0] == pat[1] and obs[2] == pat[4], "standard counts differ from patterns.Counter"
    with open(os.path.join(ROOT, "results", "summary.json")) as fh:
        summ_obs = json.load(fh)["observed"]
    assert obs[0] == summ_obs[1] == 61 and obs[2] == summ_obs[4] == 27, (obs, summ_obs)

    vals, cnt = np.unique(H, return_counts=True)
    probs = cnt / cnt.sum()
    rng = np.random.default_rng(SEED)
    G = np.zeros((B, 4), np.int16); W = np.zeros((B, 4), np.int16)
    t0 = time.time()
    for r in range(B):
        hg = perm_global(H, rng)
        multinomial_iid(H, rng, vals, probs)                          # drawn and discarded: keeps the stream aligned with rerun_nulls.py
        hw = perm_within(H, bounds, rng)
        G[r] = FC.count(hg); W[r] = FC.count(hw)
        if r < 5 or r % 10_000 == 0:                                  # loop-counter checks on permuted datasets
            assert np.array_equal(G[r], count_loop(hg, bounds)) and np.array_equal(W[r], count_loop(hw, bounds)), r
        if (r + 1) % 10_000 == 0:
            print(f"{r+1}/{B}  {time.time()-t0:.0f}s", flush=True)

    npz = os.path.join(ROOT, "results", "null_replicates.npz")
    cached_check = None
    if SEED == 17 and os.path.exists(npz):
        R = np.load(npz)
        if int(R["B"]) == B:
            for col_new, col_old in [(0, 1), (2, 4)]:
                assert np.array_equal(G[:, col_new], R["perm"][:, col_old]), "H_G stream differs from cached"
                assert np.array_equal(W[:, col_new], R["within"][:, col_old]), "H_W stream differs from cached"
            cached_check = "standard Dilug and DiD columns identical to results/null_replicates.npz (perm, within)"

    res = {}
    for i, (k, lab) in enumerate(zip(KEYS, LABELS)):
        res[k] = dict(label=lab, observed=int(obs[i]))
        for nm, A in [("H_G", G), ("H_W", W)]:
            x = A[:, i].astype(float)
            res[k][nm] = dict(null_mean=float(x.mean()), null_sd=float(x.std(ddof=1)),
                              p_two_sided=float(two_sided_p(x, float(obs[i]))))
    out = dict(seed=SEED, B=B, n_cycles=int(len(H)), n_women=n_w,
               definition=("Strict Dilug: three equal non-zero first differences (four intervals); strict DiD: three equal "
                           "non-zero second differences (five intervals); maximal runs counted at their start within each woman."),
               statistics=res,
               provenance=meta(seed=SEED, B=B, cached_stream_check=cached_check,
                               loop_vs_vectorised="asserted equal on observed data and on permuted datasets (first 5 and every 10,000th replicate)"))
    with open(os.path.join(ROOT, "results", "strict_dilug.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for k in KEYS:
        r = res[k]
        print(f"{r['label']}: obs {r['observed']}; " + "; ".join(
            f"{nm} mean {r[nm]['null_mean']:.2f} sd {r[nm]['null_sd']:.2f} p {r[nm]['p_two_sided']:.3f}" for nm in ("H_G", "H_W")))
    print(cached_check, f"; runtime {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
