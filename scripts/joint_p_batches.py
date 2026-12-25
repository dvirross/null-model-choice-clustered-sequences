"""Monte Carlo variability of the plug-in joint H_W p-value (pre-submission review, 2026-12-24).

The joint test estimates the null mean and covariance of the five counts from the same
B = 50,000 replicates that give its reference distribution. The binomial formula
sqrt(p(1-p)/B) ignores the error of those estimates. Here 40 independent batches of
B = 50,000 within-woman permutations of the Marquette data (streams spawned from
SeedSequence(20261224)) each give a plug-in joint p-value; their SD is the Monte Carlo SD
of the reported p. Post hoc, 2026-12-24.

Usage (from the repository root): python scripts/joint_p_batches.py
  -> results/joint_p_batches.json   (about 8 minutes, one core)
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from patterns import load_data, Counter, weekly_anchor_set, mahalanobis_test  # noqa: E402
from provenance import meta  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ROOT_SEED, N_BATCH, B = 20261224, 40, 50_000


def main():
    H, wid, bounds = load_data(os.path.join(ROOT, "data/FilteredData.csv"))
    c = Counter(wid, weekly_anchor_set(H))
    obs = c.count(H)
    ps = []
    for child in np.random.SeedSequence(ROOT_SEED).spawn(N_BATCH):
        rng = np.random.default_rng(child)
        R = np.empty((B, 5))
        for b in range(B):
            # within-woman permutation: sort by woman, ties broken by uniform keys
            R[b] = c.count(H[np.lexsort((rng.random(len(H)), wid))])
        ps.append(mahalanobis_test(R, obs)[1])
        print(len(ps), round(ps[-1], 4), flush=True)
    ps = np.array(ps)
    out = dict(root_seed=ROOT_SEED, n_batches=N_BATCH, B=B, p=ps.round(5).tolist(),
               mean=float(ps.mean()), sd=float(ps.std(ddof=1)), min=float(ps.min()), max=float(ps.max()),
               binomial_se_at_mean=float(np.sqrt(ps.mean() * (1 - ps.mean()) / B)),
               note="post hoc (pre-submission review, 2026-12-24)", provenance=meta())
    print(f"mean {out['mean']:.4f}  sd {out['sd']:.4f}  range {out['min']:.4f}-{out['max']:.4f}")
    with open(os.path.join(ROOT, "results", "joint_p_batches.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
