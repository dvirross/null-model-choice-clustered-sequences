"""Reconstruct the cross-cohort and descriptive values reported in the article and SI.

Run after both cohorts, the sensitivity checks and the heterogeneity benchmark.
The output contains aggregates only. Round values for display, never as inputs.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from patterns import Counter, PATTERN_LABELS, load_data, weekly_anchor_set

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external_replication"
OUT = ROOT / "results"


def cohort(path):
    with np.load(path / "results/null_replicates.npz") as reps:
        g, w, obs = reps["perm"], reps["within"], reps["observed"]
    mg, mw = g.mean(0), w.mean(0)
    sg, sw = g.std(0, ddof=1), w.std(0, ddof=1)
    gap, residual, zg = (mw - mg) / sg, (obs - mw) / sg, (obs - mg) / sg
    np.testing.assert_allclose(gap + residual, zg, atol=1e-12)
    s11 = {lab: dict(gap=float(a), residual=float(b), z_G=float(c))
           for lab, a, b, c in zip(PATTERN_LABELS, gap, residual, zg)}
    haf = w[:, 0]
    stats = dict(
        S11=s11,
        all_at_or_below_global_means=float((g <= mg).all(axis=1).mean()),
        haflaga_median_zG_under_W=float((np.median(haf) - mg[0]) / sg[0]),
        haflaga_percentile_bounds=[100 * float(np.mean(haf < obs[0])),
                                   100 * float(np.mean(haf <= obs[0]))],
    )
    return stats, (obs - mw) / sw


def utah_descriptives():
    raw = pd.read_csv(EXT / "data/raw/CrMcyclelength_share.csv")
    raw["start"] = pd.to_datetime(raw["cycle_start_date"], format="%m/%d/%y")
    raw["end"] = pd.to_datetime(raw["cycle_end_date"], format="%m/%d/%y")
    raw = raw.sort_values(["new_id", "start"])
    grouped = raw.groupby("new_id")
    delta = (raw.start - grouped.end.shift()).dt.days.dropna()
    gaps = delta[delta != 1]
    jumps = grouped.cycle_number.diff().loc[gaps.index]
    H, wid, bounds = load_data(str(EXT / "data/sequences.csv"))
    c = Counter(wid, weekly_anchor_set(H))
    by_woman = c.count_by_woman(H, len(bounds))
    anchors, counts = np.unique(H[c.run_starts(H)[3]], return_counts=True)
    lengths = np.array([end - start for start, end in bounds])
    cutoff = np.quantile(lengths, .80)
    top = lengths >= cutoff
    return dict(raw_cycles=len(raw), raw_women=grouped.ngroups,
                successive_pairs=len(delta), adjacent_pairs=int((delta == 1).sum()),
                date_gaps=len(gaps), gaps_with_cycle_jump=int((jumps > 1).sum()),
                date_gap_fraction=len(gaps) / len(delta),
                women_with_five_records=int((grouped.size() >= 5).sum()),
                women_with_five_lengths=int((grouped.cycle_length.count() >= 5).sum()),
                fraction_L_ge35=float(np.mean(H - 1 >= 35)),
                women_with_events=(by_woman > 0).sum(0).tolist(),
                week_dilug_by_anchor={str(k): int(n) for k, n in zip(anchors, counts)},
                top_followup=dict(minimum=int(lengths[top].min()), women=int(top.sum()),
                                  cycle_fraction=float(lengths[top].sum() / lengths.sum()),
                                  haflaga_fraction=float(by_woman[top, 0].sum() / by_woman[:, 0].sum())))


def main():
    mq, m = cohort(ROOT)
    ut, u = cohort(EXT)
    contrasts = {}
    for label, a, b in zip(PATTERN_LABELS, m, u):
        if label in ("Haflaga", "Dilug-in-Dilug"):
            diff = float(a - b)
            contrasts[label] = dict(difference_zW=diff,
                                    p_two=float(2 * norm.sf(abs(diff) / np.sqrt(2))))
    bench = json.loads((OUT / "heterogeneity_benchmark.json").read_text())
    n = bench["R"]
    for name, summary in [("Marquette", mq), ("Utah", ut)]:
        # The benchmark stores rates to 3 decimals, sufficient to recover counts for R=500.
        assert n <= 1000
        k = round(n * bench[name]["reject_W_05"])
        ci = binomtest(k, n).proportion_ci(confidence_level=.95, method="exact")
        summary["benchmark_W"] = dict(rejections=k, runs=n, ci95=list(ci))
    raw = pd.read_csv(ROOT / "data/RawData.csv")
    unique = raw.drop_duplicates(["ClientID", "CycleNumber"])
    mq["unique_woman_cycle_pairs"] = len(unique)
    mq["unique_women"] = int(unique.ClientID.nunique())
    ut["descriptives"] = utah_descriptives()
    result = dict(Marquette=mq, Utah=ut, contrasts=contrasts, patterns=PATTERN_LABELS)
    (OUT / "report_values.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
