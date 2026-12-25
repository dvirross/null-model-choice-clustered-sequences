"""Effect sizes after the H_W non-rejection (pre-submission review; post hoc, 2026-12-21).

(a) Observed/expected ratios under H_W, per pattern and for the total of the five
    counts, in both cohorts, from the cached B = 50,000 within-woman replicates.
    E is the Monte Carlo mean of the replicates (the conditional expectation given
    each woman's multiset; SI S11 gives it in closed form). Beside each ratio:
      - the 95% null reference range: 2.5% and 97.5% quantiles of replicate/E,
        i.e. where O/E falls in 95% of random reorderings (not a confidence interval);
      - the approximate interval O/E +- 1.96 SD_W / E used in the pre-submission review (recorded
        for comparison only).
(b) One-sided 95% upper confidence bound for the persistence parameter q of the
    paper's power study (each cycle copies the previous interval with probability q,
    otherwise is drawn with replacement from the woman's own multiset; the
    generator of scripts/sim_validation.py Part B, vectorised). Test statistic:
      D = (number of equal adjacent intervals within women)
          - E_W[that number | each woman's multiset],
    with the closed form E_W = sum_i (n_i - 1) sum_v c_iv (c_iv - 1) / (n_i (n_i - 1)).
    D is the direct signature of the persistence model; it is not one of the five
    rule counts. For each q on a grid, R datasets give P_q(D <= D_obs); the bound is
    the q at which this probability crosses 0.05 (linear interpolation).
    D is not monotone in q over [0, 1]: as q -> 1 each woman's sequence becomes nearly
    constant, so the observed equal pairs and their H_W expectation converge and D can
    fall again. The grid therefore runs to q = 0.20 (extended 2026-12-24 after a second
    pre-submission review; the rows for q <= 0.08 are unchanged because the random stream is consumed in
    grid order), and q > 0.20 is excluded by a conservative binomial test: every forced
    copy produces an equal adjacent pair, so the number of equal adjacent pairs is at
    least Binomial(N_pairs, q), and P(Binomial(N_pairs, q) <= observed) is decreasing in q.

Writes results/oe_bounds.json. Runtime: about 12 minutes (one core).
Usage: python scripts/oe_bounds.py
"""
import os, sys, json
import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(__file__))
from patterns import load_data, PATTERN_LABELS  # noqa: E402
from provenance import meta  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
COHORTS = {"Marquette": ("data/FilteredData.csv", "results/null_replicates.npz"),
           "Utah": ("external_replication/data/sequences.csv", "external_replication/results/null_replicates.npz")}
SEEDS = {"Marquette": 2112, "Utah": 2113}
Q_GRID = np.round(np.arange(0.0, 0.2001, 0.005), 3)
Q_BINOM = 0.20    # above this q, the binomial test of the docstring is used
R = 4000          # simulated datasets per q


def ratios(obs, within):
    E = within.mean(0)
    sd = within.std(0, ddof=1)
    rr = within / E
    lo, hi = np.quantile(rr, [0.025, 0.975], axis=0)
    oe = obs / E
    return dict(O=obs.tolist(), E=E.round(3).tolist(), OE=oe.round(4).tolist(),
                null_range95=[lo.round(4).tolist(), hi.round(4).tolist()],
                approx_interval95=[(oe - 1.96 * sd / E).round(4).tolist(), (oe + 1.96 * sd / E).round(4).tolist()],
                p_lower=((np.sum(within <= obs, 0) + 1) / (len(within) + 1)).round(5).tolist(),
                p_upper=((np.sum(within >= obs, 0) + 1) / (len(within) + 1)).round(5).tolist())


class Persistence:
    def __init__(self, H, bounds):
        self.H, self.bounds = H, bounds
        self.N = len(H)
        self.first = np.zeros(self.N, bool)
        self.first[[s for s, _ in bounds]] = True
        self.same = ~self.first                       # position k has a predecessor in the same woman
        self.wid = np.cumsum(self.first) - 1
        self.n = np.array([f - s for s, f in bounds])
        # draw with replacement from own multiset: offset + uniform index into the woman's block
        self.start = np.array([s for s, _ in bounds])[self.wid]
        self.len = self.n[self.wid]

    def stat(self, X):
        neq = np.count_nonzero((X[1:] == X[:-1]) & self.same[1:])
        e = 0.0
        for s, f in self.bounds:
            _, cv = np.unique(X[s:f], return_counts=True)
            n = f - s
            e += (n - 1) * np.sum(cv * (cv - 1)) / (n * (n - 1))
        return neq - e

    def draw(self, q, rng):
        x = self.H[self.start + (rng.random(self.N) * self.len).astype(np.int64)]
        copy = (rng.random(self.N) < q) & self.same
        src = np.where(copy, 0, np.arange(self.N))     # forward-fill the last non-copied position
        src = np.maximum.accumulate(src)
        return x[src]


def q_bound(H, bounds, seed):
    P = Persistence(H, bounds)
    D_obs = P.stat(H)
    rng = np.random.default_rng(seed)
    rows = []
    for q in Q_GRID:
        D = np.array([P.stat(P.draw(q, rng)) for _ in range(R)])
        pr = float(np.mean(D <= D_obs))
        rows.append(dict(q=float(q), mean_D=float(D.mean()), sd_D=float(D.std(ddof=1)),
                         P_D_le_obs=pr, mcse=float(np.sqrt(pr * (1 - pr) / R)),
                         P_D_le_0=float(np.mean(D <= 0))))
    def crossing(key):
        ps = np.array([r[key] for r in rows])
        if ps[0] <= 0.05:
            return 0.0
        for i in range(1, len(ps)):
            if ps[i - 1] > 0.05 >= ps[i]:
                return float(Q_GRID[i - 1] + (ps[i - 1] - 0.05) / (ps[i - 1] - ps[i]) * (Q_GRID[i] - Q_GRID[i - 1]))
        return None
    # q_upper95_if_D_obs_0: the bound the same data size would give had the observed number of
    # equal adjacent intervals equalled its H_W expectation (separates precision from the observed deficit)
    n_eq = int(np.count_nonzero((H[1:] == H[:-1]) & P.same[1:]))
    n_pairs = int(np.count_nonzero(P.same))
    qb = crossing("P_D_le_obs")
    above = [r["P_D_le_obs"] for r in rows if qb is not None and r["q"] > qb]
    return dict(D_obs=float(D_obs), n_equal_adjacent=n_eq, n_adjacent_pairs=n_pairs,
                grid=rows, q_upper95=qb, q_upper95_if_D_obs_0=crossing("P_D_le_0"),
                max_P_D_le_obs_above_bound_on_grid=max(above) if above else None,
                binomial_check=dict(q_from=Q_BINOM, n_pairs=n_pairs, n_equal=n_eq,
                                    p_at_q_from=float(binom.cdf(n_eq, n_pairs, Q_BINOM)),
                                    note="P(Binomial(n_pairs, q) <= n_equal), decreasing in q, so it bounds every q >= q_from"),
                R=R, seed=seed)


def main():
    out = {"labels": list(PATTERN_LABELS), "note": "post hoc (pre-submission review, 2026-12-21)"}
    for name, (csv, npz) in COHORTS.items():
        H, wid, bounds = load_data(os.path.join(ROOT, csv))
        z = np.load(os.path.join(ROOT, npz))
        obs = z["observed"].astype(float)
        W = z["within"].astype(float)
        per = ratios(obs, W)
        tot = ratios(np.array([obs.sum()]), W.sum(1, keepdims=True))
        qb = q_bound(H.astype(np.int64), bounds, SEEDS[name])
        out[name] = dict(per_pattern=per, total=tot, persistence=qb)
        print(f"== {name}")
        for j, lab in enumerate(PATTERN_LABELS):
            print(f"  {lab:15s} O {per['O'][j]:4.0f}  E {per['E'][j]:7.2f}  O/E {per['OE'][j]:.2f}  "
                  f"null 95% [{per['null_range95'][0][j]:.2f}, {per['null_range95'][1][j]:.2f}]")
        print(f"  {'Total':15s} O {tot['O'][0]:4.0f}  E {tot['E'][0]:7.2f}  O/E {tot['OE'][0]:.2f}  "
              f"null 95% [{tot['null_range95'][0][0]:.2f}, {tot['null_range95'][1][0]:.2f}]  "
              f"approx [{tot['approx_interval95'][0][0]:.2f}, {tot['approx_interval95'][1][0]:.2f}]")
        print(f"  equal adjacent pairs {qb['n_equal_adjacent']}, D_obs {qb['D_obs']:+.2f}")
        for r in qb["grid"]:
            print(f"    q {r['q']:.3f}  E[D] {r['mean_D']:+6.2f} (sd {r['sd_D']:.2f})  P(D<=obs) {r['P_D_le_obs']:.4f}")
        print(f"  q upper 95%: {qb['q_upper95']}   (if D_obs were 0: {qb['q_upper95_if_D_obs_0']})")
        print(f"  max P above bound on grid {qb['max_P_D_le_obs_above_bound_on_grid']}; binomial P at q={qb['binomial_check']['q_from']}: {qb['binomial_check']['p_at_q_from']:.3g}")
    out["provenance"] = meta()
    with open(os.path.join(ROOT, "results", "oe_bounds.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
