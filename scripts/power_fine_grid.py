"""Power of the within-woman (H_W) tests at alternatives between the grid points of
sim_validation.py Part B: persistence q = 0.02, 0.04, 0.06 and AR(1) rho = 0.10, 0.15.

Uses the generators and the analysis of scripts/sim_validation.py unchanged
(gen_persist, gen_ar1, analyse_hw; R_ALT = 400 datasets per scenario, B_IN = 2,000
within-woman permutations per dataset), with its own seeds (below) so that the
existing Part B results are untouched.  Writes results/power_fine_grid.json.

Usage (from the repository root): python scripts/power_fine_grid.py
"""
import sys, os, json, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
import sim_validation as sv
from provenance import meta

ROOT = os.path.join(os.path.dirname(__file__), "..")
JOBS = [("persist", 0.02, 2010), ("persist", 0.04, 2011), ("persist", 0.06, 2012),
        ("ar1", 0.10, 1010), ("ar1", 0.15, 1011)]


def summarise(r):
    return dict(family=r["family"], level=r["level"],
                obs_mean=[float(x) for x in r["obs_mean"]],
                null_mean=[float(x) for x in r["null_mean"]],
                excess_haflaga=float(r["obs_mean"][0] - r["null_mean"][0]),
                excess_total=float(r["obs_mean"].sum() - r["null_mean"].sum()),
                marg_power=[float(x) for x in r["marg_power"]],
                holm_power=float(r["holm_power"]), joint_power=float(r["joint_power"]))


if __name__ == "__main__":
    t0 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        res = pool.map(sv.part_b_worker, JOBS)
    out = meta(R_ALT=sv.R_ALT, B_IN=sv.B_IN, alpha=sv.ALPHA,
               seeds={f"{f}_{l}": s for f, l, s in JOBS},
               runtime_s=round(time.time() - t0, 1),
               results=[summarise(r) for r in res])
    with open(os.path.join(ROOT, "results", "power_fine_grid.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for r in out["results"]:
        print(f"{r['family']:8s} {r['level']:.2f}: excess Haflaga {r['excess_haflaga']:+.1f}, "
              f"total {r['excess_total']:+.1f}; power Haflaga {r['marg_power'][0]:.3f}, "
              f"Holm {r['holm_power']:.3f}, joint {r['joint_power']:.3f}")
    print(f"runtime {out['runtime_s']} s")
