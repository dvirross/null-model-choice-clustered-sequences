"""Follow-up analyses requested in the December 2026 review round -> results/robustness_checks.json.

All blocks are exploratory/sensitivity analyses; none changes a primary number. Every Monte Carlo p is the
project's two-sided Monte Carlo p (patterns.two_sided_p) unless stated; Holm via patterns.holm_adjust.
Counting logic is imported from scripts/patterns.py; nothing is re-implemented here.

Blocks (both cohorts where the data allow; Marquette = data/FilteredData.csv + results/null_replicates.npz,
Utah = external_replication/data/sequences.csv + external_replication/results/null_replicates.npz, read-only):

  a  sd_gap        SD comparison under a selection null. Statistic: mean within-woman SD of intervals (ddof=1) of
                   women with >= 1 Haflaga event minus that of women with no event of any of the five patterns.
                   Its null distribution is obtained by recomputing the two groups in every cached H_W replicate
                   (the SDs are fixed under H_W; only group membership changes). 95% interval = 2.5/97.5 percentiles.
  b  spearman      Spearman correlation across women between observed event totals (sum over the 5 patterns) and
                   H_W expected totals (replicate means). Null: the same correlation with each cached H_W
                   replicate's per-woman totals in place of the observed totals.
  c  equal_weight  Per-woman (equal-weight) estimands, from the cached per-woman H_W replicates.
                   (i) rate vector r_j = (1/n_women) sum_i O_ij / n_i (events per cycle of pattern j, averaged over
                       women, each woman weight 1); marginal two-sided p per pattern and a joint Mahalanobis test
                       (patterns.mahalanobis_test) of the 5-vector against the same statistic in the replicates;
                   (ii) total events per cycle, equal weight: (1/n_women) sum_i (sum_j O_ij) / n_i;
                   (iii) mean per-woman z: z_i = (T_i - mu_i) / s_i with T_i the woman's total over the 5 patterns,
                       mu_i, s_i its H_W replicate mean and SD (women with s_i = 0 excluded), averaged over women;
                       null = the same mean with each replicate's T_i.
  d  reproductive_category  Marquette only: cycles with ReproductiveCategory != 0 dropped and each woman's sequence
                   split at the dropped cycles into separate segments; each segment is a unit for counting (no
                   pattern window crosses a dropped cycle) and for the within-unit permutation. Two variants:
                   'min5' keeps segments with >= 5 cycles (the inclusion rule of scripts/filter_raw.py; primary),
                   'all' keeps all segments. 5-pattern H_W test, B = 50,000, rng = default_rng(17) used only for
                   the within-segment permutations.
  e  icc           Intraclass correlation of cycle length L (one-way random-effects ANOVA estimator for unbalanced
                   data, ICC(1) = (MSB - MSW) / (MSB + (n0 - 1) MSW), n0 = (N - sum n_i^2 / N) / (k - 1)); 95%
                   percentile interval from 2,000 cluster-bootstrap resamples of women (seed 17).
  f  seeds         Marquette seed sensitivity: the three null streams regenerated exactly as scripts/rerun_nulls.py
                   (per replicate: perm_global, multinomial_iid, perm_within, in that order, one generator) for
                   seeds 17 (checked against the cached npz), 101, 202, 303, 20261204, B = 50,000, in memory only
                   (results/null_replicates.npz is never written). Per seed: H_W joint D_M and p, Dilug-in-Dilug H_W
                   p and Holm, leave-one-woman-out joint p min/max and count of LOO DiD marginal p < .05 (as in
                   scripts/postprocess.py).
  g  neg_ar1       H_W power against negative within-woman AR(1) dependence (rho = -0.25, -0.5) with the DGP and
                   analysis of scripts/sim_validation.py Part B (part_b_worker; Marquette design), R datasets x
                   B_IN within-woman permutations per dataset (default 400 x 2,000, as in Part B); seeds
                   5000 + round(100|rho|). Reports marginal, Holm-any and joint power with binomial MC SE.
  h  long_followup_share  Marquette and Utah: share of each pattern's events held by women with >= 20 cycles,
                   observed and under H_W (from the cached per-woman replicates: the same share in every replicate,
                   replicates with zero events of that pattern excluded). Reports null mean, 2.5/97.5 percentiles,
                   two-sided Monte Carlo p (patterns.two_sided_p) and the one-sided upper p (b+ + 1)/(B' + 1).
  i  cycles_per_woman  Distribution of cycles per woman (n, mean, SD, min, quartiles, max) in both cohorts.
  j  marquette_preprocessing  Marquette preprocessing variants, rebuilt from data/RawData.csv with
                   scripts/filter_raw.py: baseline (must reproduce data/FilteredData.csv and the cached
                   replicates exactly), minimum 4 cycles, the first (dropped) copy of the duplicate series kept instead of the
                   second, each woman's last recorded cycle dropped, and the analysed women whose archived
                   MeanCycleLength differs from the mean of their released rows by more than 0.06 days dropped.
                   For each variant the three nulls are regenerated exactly as scripts/rerun_nulls.py (per
                   replicate perm_global, multinomial_iid, perm_within, one generator), B = 50,000, seed 17,
                   in memory only.

Usage (from the repository root):
  python scripts/robustness_checks.py                 # all blocks (~10 min on 4 cores)
  python scripts/robustness_checks.py a b c e         # selected blocks; other blocks already in the JSON are kept
  python scripts/robustness_checks.py g --R 200 --BIN 1000   # reduced power run
  python scripts/robustness_checks.py h i j           # blocks added after the author-accepted 2026-12-05 review
  python scripts/robustness_checks.py k               # Monte Carlo SE of primary p; S6 strata under five seeds
  python scripts/robustness_checks.py l               # Marquette: long cycles vs each woman's own median (missed onsets?)
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import multiprocessing as mp
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patterns import (load_data, weekly_anchor_set, Counter, perm_global, perm_within, multinomial_iid,
                      two_sided_p, holm_adjust, mahalanobis_test, PATTERN_LABELS)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results", "robustness_checks.json")
COHORTS = {
    "marquette": (os.path.join(ROOT, "data", "FilteredData.csv"), os.path.join(ROOT, "results", "null_replicates.npz")),
    "utah": (os.path.join(ROOT, "external_replication", "data", "sequences.csv"),
             os.path.join(ROOT, "external_replication", "results", "null_replicates.npz")),
}
SEED = 17
B_MAIN = 50_000
CHUNK = 5_000


def r4(x, k=4):
    return [round(float(v), k) for v in np.ravel(x)] if np.ndim(x) else round(float(x), k)


def load_cohort(name):
    data, npz = COHORTS[name]
    H, wid, bounds = load_data(data)
    n_w = len(bounds)
    obs_w = Counter(wid, weekly_anchor_set(H)).count_by_woman(H, n_w).astype(int)
    R = np.load(npz)
    W = R["within_by_woman"].astype(np.int16)
    assert W.shape[1] == n_w and np.array_equal(obs_w.sum(0), R["observed"])
    n_i = np.array([f - s for s, f in bounds])
    sd_i = np.array([H[s:f].std(ddof=1) for s, f in bounds])
    return dict(H=H, bounds=bounds, n_w=n_w, obs_w=obs_w, W=W, B=W.shape[0], seed=int(R["seed"]), n_i=n_i, sd_i=sd_i)


def summarise_null(null, obs):
    return dict(observed=r4(obs), null_mean=r4(null.mean()), null_sd=r4(null.std(ddof=1)),
                null_95=r4(np.percentile(null, [2.5, 97.5])), p_two=r4(two_sided_p(null, obs)))


# ── a ──────────────────────────────────────────────────────────────────────────
def block_a(c):
    sd = c["sd_i"]

    def gap(cnt):
        haf = cnt[..., 0] > 0
        none = cnt.sum(-1) == 0
        a = (sd * haf).sum(-1) / np.maximum(haf.sum(-1), 1)
        b = (sd * none).sum(-1) / np.maximum(none.sum(-1), 1)
        return a, b, haf.sum(-1), none.sum(-1)

    a, b, nh, nn = gap(c["obs_w"])
    d = np.empty(c["B"]); NH = np.empty(c["B"]); NN = np.empty(c["B"])
    for k in range(0, c["B"], CHUNK):
        aa, bb, h_, n_ = gap(c["W"][k:k + CHUNK]); d[k:k + CHUNK] = aa - bb; NH[k:k + CHUNK] = h_; NN[k:k + CHUNK] = n_
    res = dict(n_haflaga_women=int(nh), mean_sd_haflaga=r4(a), n_no_event_women=int(nn), mean_sd_no_event=r4(b),
               gap=summarise_null(d, a - b), null_mean_n_haflaga_women=r4(NH.mean(), 1),
               null_mean_n_no_event_women=r4(NN.mean(), 1))
    return res


# ── b ──────────────────────────────────────────────────────────────────────────
def block_b(c):
    tot_r = c["W"].sum(2, dtype=np.int32)
    mu = tot_r.mean(0)
    rmu = stats.rankdata(mu); rmu = (rmu - rmu.mean()) / np.sqrt(((rmu - rmu.mean()) ** 2).sum())
    ro = float(stats.spearmanr(c["obs_w"].sum(1), mu)[0])
    rr = np.empty(c["B"])
    for k in range(0, c["B"], CHUNK):
        x = stats.rankdata(tot_r[k:k + CHUNK], axis=1)
        x = x - x.mean(1, keepdims=True)
        rr[k:k + CHUNK] = (x @ rmu) / np.sqrt((x ** 2).sum(1))
    return summarise_null(rr, ro)


# ── c ──────────────────────────────────────────────────────────────────────────
def block_c(c):
    W, obs, n_i, B = c["W"], c["obs_w"], c["n_i"], c["B"]
    rate_o = (obs / n_i[:, None]).mean(0)
    rate_r = np.empty((B, 5))
    for k in range(0, B, CHUNK):
        rate_r[k:k + CHUNK] = (W[k:k + CHUNK] / n_i[None, :, None]).mean(1)
    mu_r, sd_r = rate_r.mean(0), rate_r.std(0, ddof=1)
    pm = np.array([two_sided_p(rate_r[:, j], rate_o[j]) for j in range(5)])
    DM, pj, _, _ = mahalanobis_test(rate_r, rate_o)
    tot = W.sum(2, dtype=np.int32)
    tr_o = (obs.sum(1) / n_i).mean(); tr_r = (tot / n_i).mean(1)
    mu, sdt = tot.mean(0), tot.std(0, ddof=1); ok = sdt > 0
    zo = ((obs.sum(1) - mu) / np.where(ok, sdt, 1))[ok].mean()
    zr = np.empty(B)
    for k in range(0, B, CHUNK):
        zr[k:k + CHUNK] = ((tot[k:k + CHUNK] - mu) / np.where(ok, sdt, 1))[:, ok].mean(1)
    return dict(
        rate_vector=dict(observed=r4(rate_o, 5), null_mean=r4(mu_r, 5), z=r4((rate_o - mu_r) / sd_r, 2),
                         p_two=r4(pm), holm=r4(holm_adjust(pm), 3), DM=r4(DM, 3), p_DM=r4(pj)),
        total_rate=dict(summarise_null(tr_r, tr_o), z=r4((tr_o - tr_r.mean()) / tr_r.std(ddof=1), 2)),
        mean_per_woman_z=dict(summarise_null(zr, zo), n_women_used=int(ok.sum())))


# ── d ──────────────────────────────────────────────────────────────────────────
def segments_rc(min_len):
    d = pd.read_csv(COHORTS["marquette"][0], low_memory=False)
    load_data(COHORTS["marquette"][0])                      # asserts contiguity of the full file
    H_all = d["LengthofCycle"].to_numpy(np.int64) + 1
    keep = d["ReproductiveCategory"].to_numpy() == 0
    ids = d["ClientID"].to_numpy()
    segs = []
    for cid in pd.unique(ids):
        idx = np.flatnonzero(ids == cid)
        run = []
        for i in idx:
            if keep[i]:
                run.append(i)
            else:
                if run: segs.append(run)
                run = []
        if run: segs.append(run)
    segs = [s for s in segs if len(s) >= min_len]
    H = np.concatenate([H_all[s] for s in segs])
    lens = np.array([len(s) for s in segs])
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    bounds = list(zip(starts.tolist(), (starts + lens).tolist()))
    wid = np.repeat(np.arange(len(segs)), lens)
    n_women = len(pd.unique(np.concatenate([ids[s[:1]] for s in segs])))
    return H, wid, bounds, n_women, int((~keep).sum()), int(len(pd.unique(ids[~keep])))


def block_d(_c=None, B=B_MAIN):
    res = {}
    for name, min_len in [("min5", 5), ("all", 1)]:
        H, wid, bounds, n_women, n_drop, n_drop_w = segments_rc(min_len)
        C = Counter(wid, weekly_anchor_set(H))
        obs = C.count(H).astype(float)
        rng = np.random.default_rng(SEED)
        null = np.array([C.count(perm_within(H, bounds, rng)) for _ in range(B)], float)
        mu, sd = null.mean(0), null.std(0, ddof=1)
        p = np.array([two_sided_p(null[:, j], obs[j]) for j in range(5)])
        DM, pj, _, _ = mahalanobis_test(null, obs)
        res[name] = dict(min_segment_cycles=min_len, n_cycles_flagged=n_drop, n_women_flagged=n_drop_w,
                         n_cycles=int(len(H)), n_segments=len(bounds), n_women=int(n_women),
                         observed=obs.astype(int).tolist(), null_mean=r4(mu, 2), null_sd=r4(sd, 2), z=r4((obs - mu) / sd, 2),
                         p_two=r4(p), holm=r4(holm_adjust(p), 3), DM=r4(DM, 3), p_DM=r4(pj))
    res.update(seed=SEED, B=B, null="H_W within segment")
    return res


# ── e ──────────────────────────────────────────────────────────────────────────
def icc_anova(s, ss, n):
    """ICC(1) from per-cluster sums s, sums of squares ss, sizes n (arrays, last axis = clusters)."""
    N = n.sum(-1); k = n.shape[-1]
    grand = s.sum(-1) / N
    ssb = (s ** 2 / n).sum(-1) - N * grand ** 2
    ssw = ss.sum(-1) - (s ** 2 / n).sum(-1)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n ** 2).sum(-1) / N) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)


def block_e(c, n_boot=2000):
    L = (c["H"] - 1).astype(float)
    s = np.array([L[a:b].sum() for a, b in c["bounds"]]); ss = np.array([(L[a:b] ** 2).sum() for a, b in c["bounds"]])
    n = c["n_i"].astype(float)
    est = icc_anova(s, ss, n)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, c["n_w"], size=(n_boot, c["n_w"]))
    boot = icc_anova(s[idx], ss[idx], n[idx])
    return dict(icc=r4(est, 3), ci95=r4(np.percentile(boot, [2.5, 97.5]), 3), n_boot=n_boot, seed=SEED,
                variable="cycle length L (days)", estimator="one-way random-effects ANOVA ICC(1), unbalanced n0; "
                "percentile interval from cluster (woman) bootstrap")


# ── f ──────────────────────────────────────────────────────────────────────────
def gen_nulls(seed, B=B_MAIN):
    """Exact replica of the generator loop in scripts/rerun_nulls.py (same calls, same order)."""
    H, wid, bounds = load_data(COHORTS["marquette"][0])
    n_w = len(bounds)
    C = Counter(wid, weekly_anchor_set(H))
    vals, cnt = np.unique(H, return_counts=True); probs = cnt / cnt.sum()
    rng = np.random.default_rng(seed)
    within_by_woman = np.zeros((B, n_w, 5), np.int8)
    for r in range(B):
        C.count(perm_global(H, rng))
        C.count(multinomial_iid(H, rng, vals, probs))
        within_by_woman[r] = C.count_by_woman(perm_within(H, bounds, rng), n_w)
    return seed, within_by_woman


def seed_stats(wbw, obs_w):
    obs = obs_w.sum(0).astype(float)
    W = wbw.sum(1, dtype=np.int32).astype(float)
    wbw = wbw.astype(np.int32)
    p = np.array([two_sided_p(W[:, j], obs[j]) for j in range(5)])
    DM, pj, _, _ = mahalanobis_test(W, obs)
    loo_p, loo_did = [], []
    for i in range(obs_w.shape[0]):
        o_i = obs - obs_w[i]; null_i = W - wbw[:, i, :]
        loo_p.append(mahalanobis_test(null_i, o_i)[1])
        loo_did.append(two_sided_p(null_i[:, 4], o_i[4]))
    loo_p, loo_did = np.array(loo_p), np.array(loo_did)
    return dict(DM=r4(DM, 3), p_DM=r4(pj), p_two=r4(p), did_p=r4(p[4]), did_holm=r4(holm_adjust(p)[4], 3),
                loo_joint_p_min=r4(loo_p.min()), loo_joint_p_max=r4(loo_p.max()),
                loo_n_joint_below_05=int((loo_p < .05).sum()), loo_n_did_below_05=int((loo_did < .05).sum()))


def block_f(c, seeds=(17, 101, 202, 303, 20261204), B=B_MAIN):
    with mp.get_context("fork").Pool(min(4, len(seeds))) as pool:
        runs = dict(pool.map(gen_nulls, seeds))
    res = {"B": B, "generator": "scripts/rerun_nulls.py loop (perm_global, multinomial_iid, perm_within per replicate)"}
    if 17 in runs:
        cached = np.load(COHORTS["marquette"][1])["within_by_woman"]
        res["seed17_identical_to_cached_npz"] = bool(np.array_equal(runs[17], cached))
    res["per_seed"] = {str(s): seed_stats(runs[s], c["obs_w"]) for s in seeds}
    return res


# ── g ──────────────────────────────────────────────────────────────────────────
def block_g(_c=None, R=400, B_IN=2000, levels=(-0.25, -0.5)):
    import sim_validation as sv
    sv.R_ALT, sv.B_IN = R, B_IN
    jobs = [("ar1", r, 5000 + int(round(abs(r) * 100))) for r in levels]
    with mp.get_context("fork").Pool(min(4, len(jobs))) as pool:
        res_b = pool.map(sv.part_b_worker, jobs)
    out = {"R": R, "B_IN": B_IN, "alpha": 0.05, "design": "Marquette (scripts/sim_validation.py gen_ar1 + analyse_hw)",
           "levels": []}
    for (fam, lev, seed), r in zip(jobs, res_b):
        jp, hp = float(r["joint_power"]), float(r["holm_power"])
        out["levels"].append(dict(rho=lev, seed=seed, joint_power=r4(jp), joint_mcse=r4(np.sqrt(jp * (1 - jp) / R)),
                                  holm_any_power=r4(hp), holm_mcse=r4(np.sqrt(hp * (1 - hp) / R)),
                                  marginal_power=r4(r["marg_power"]), obs_mean=r4(r["obs_mean"], 2),
                                  null_mean=r4(r["null_mean"], 2)))
    return out


# ── h ──────────────────────────────────────────────────────────────────────────
def block_h(c, min_cycles=20):
    long = c["n_i"] >= min_cycles
    obs_tot = c["obs_w"].sum(0)
    obs_long = c["obs_w"][long].sum(0)
    tot = np.empty((c["B"], 5)); lng = np.empty((c["B"], 5))
    for k in range(0, c["B"], CHUNK):
        Wk = c["W"][k:k + CHUNK].astype(np.int32)
        tot[k:k + CHUNK] = Wk.sum(1); lng[k:k + CHUNK] = Wk[:, long, :].sum(1)
    per = {}
    for j, lab in enumerate(PATTERN_LABELS):
        ok = tot[:, j] > 0
        share = lng[ok, j] / tot[ok, j]
        so = obs_long[j] / obs_tot[j] if obs_tot[j] > 0 else float("nan")
        up = (np.count_nonzero(share >= so - 1e-12) + 1) / (len(share) + 1)
        per[lab] = dict(observed_events_long=int(obs_long[j]), observed_events_total=int(obs_tot[j]),
                        observed_share=r4(so), null_mean_share=r4(share.mean()),
                        null_95=r4(np.percentile(share, [2.5, 97.5])), p_two=r4(two_sided_p(share, so)),
                        p_upper=r4(up), n_replicates_used=int(ok.sum()))
    return dict(min_cycles=min_cycles, n_women_long=int(long.sum()),
                share_cycles_long=r4(c["n_i"][long].sum() / c["n_i"].sum()), per_pattern=per,
                null="H_W (cached per-woman replicates)", B=c["B"], seed=c["seed"])


# ── i ──────────────────────────────────────────────────────────────────────────
def block_i(c):
    n = c["n_i"]
    q = np.percentile(n, [25, 50, 75])
    return dict(n_women=int(len(n)), n_cycles=int(n.sum()), mean=r4(n.mean(), 2), sd=r4(n.std(ddof=1), 2),
                min=int(n.min()), q25=r4(q[0], 1), median=r4(q[1], 1), q75=r4(q[2], 1), max=int(n.max()),
                quantile_method="numpy.percentile, linear interpolation")


# ── j ──────────────────────────────────────────────────────────────────────────
def marquette_variants():
    from filter_raw import filter_raw, duplicated_eight_cycle_id
    raw = pd.read_csv(os.path.join(ROOT, "data", "RawData.csv"))
    keep_id = duplicated_eight_cycle_id(raw)
    base = filter_raw(raw, verbose=False)
    ref = pd.read_csv(COHORTS["marquette"][0])
    assert base.equals(ref), "filter_raw does not reproduce data/FilteredData.csv"
    v = {"baseline": (base, "data/FilteredData.csv (filter_raw.py)")}
    dup_w = sorted(set(raw.loc[raw.duplicated(["ClientID", "CycleNumber"], keep=False), "ClientID"]) - {keep_id})
    d = raw[~raw["ClientID"].isin(dup_w)].reset_index(drop=True)
    v1 = d.groupby("ClientID").filter(lambda x: len(x) >= 4).reset_index(drop=True)
    idx = v1.index[v1["ClientID"] == keep_id]
    n_dup = v1.loc[idx].duplicated(["ClientID", "CycleNumber"], keep="last").sum()
    v["min4_cycles"] = (v1.drop(idx[:n_dup]).reset_index(drop=True), "women with >= 4 cycles kept (filter_raw step 2 with 4)")
    idx = base.index[base["ClientID"] == keep_id]
    raw_w = raw[raw["ClientID"] == keep_id]
    n_dup = raw_w.duplicated(["ClientID", "CycleNumber"], keep="last").sum()
    alt = raw_w.iloc[:n_dup]                      # the first copy (dropped in the baseline)
    v2 = pd.concat([base.iloc[:idx[0]], alt, base.iloc[idx[0] + n_dup:]]).reset_index(drop=True)
    assert len(v2) == len(base)
    v["eight_cycles_first_copy"] = (v2, "first copy of the duplicate series cycles 1-8 kept instead of the second")
    v["last_cycle_dropped"] = (base[base.duplicated("ClientID", keep="last")].reset_index(drop=True),
                               "each woman's last recorded cycle dropped")
    m = base.groupby("ClientID", sort=False).agg(arch=("MeanCycleLength", "first"), rel=("LengthofCycle", "mean"))
    m["arch"] = pd.to_numeric(m["arch"], errors="coerce")
    bad = m[m["arch"].notna() & ((m["arch"] - m["rel"]).abs() > 0.06)].index.tolist()
    v["meancyclelength_mismatch_dropped"] = (base[~base["ClientID"].isin(bad)].reset_index(drop=True),
                                             f"analysed women with archived MeanCycleLength off by > 0.06 days dropped: {bad}")
    return v, dict(n_women_with_meancyclelength=int(m["arch"].notna().sum()), mismatch_women=bad)


def analyse_variant(args):
    name, df, B, seed = args
    H = df["LengthofCycle"].to_numpy(np.int64) + 1
    ids = df["ClientID"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    bounds = list(zip(starts.tolist(), np.r_[starts[1:], len(H)].tolist()))
    wid = np.repeat(np.arange(len(bounds)), np.diff(np.r_[starts, len(H)]))
    C = Counter(wid, weekly_anchor_set(H))
    obs = C.count(H)
    vals, cnt = np.unique(H, return_counts=True); probs = cnt / cnt.sum()
    rng = np.random.default_rng(seed)
    G = np.zeros((B, 5), np.int16); I = np.zeros((B, 5), np.int16); W = np.zeros((B, 5), np.int16)
    for r in range(B):
        G[r] = C.count(perm_global(H, rng))
        I[r] = C.count(multinomial_iid(H, rng, vals, probs))
        W[r] = C.count(perm_within(H, bounds, rng))
    res = dict(n_women=len(bounds), n_cycles=int(len(H)), observed=obs.tolist())
    for lab, arr in (("G", G), ("iid", I), ("W", W)):
        a = arr.astype(float)
        mu, sd = a.mean(0), a.std(0, ddof=1)
        p = np.array([two_sided_p(a[:, j], obs[j]) for j in range(5)])
        DM, pj, dmn, _ = mahalanobis_test(a, obs.astype(float))
        res[lab] = dict(null_mean=r4(mu, 2), z=r4((obs - mu) / sd, 2), p_two=r4(p), holm=r4(holm_adjust(p), 3),
                        min_holm=r4(holm_adjust(p).min(), 3), DM=r4(DM, 3), p_DM=r4(pj),
                        n_exceed_DM=int(np.count_nonzero(dmn >= DM)))
    return name, res, (G, I, W)


def block_j(_c=None, B=B_MAIN):
    variants, meta = marquette_variants()
    jobs = [(k, df, B, SEED) for k, (df, _) in variants.items()]
    with mp.get_context("fork").Pool(4) as pool:
        runs = pool.map(analyse_variant, jobs)
    out = {"B": B, "seed": SEED, "generator": "scripts/rerun_nulls.py loop (perm_global, multinomial_iid, perm_within per replicate)",
           "meancyclelength_check": meta, "variants": {}}
    for name, res, (G, I, W) in runs:
        res["description"] = variants[name][1]
        out["variants"][name] = res
        if name == "baseline":
            R = np.load(COHORTS["marquette"][1])
            same = all(np.array_equal(x, R[k]) for x, k in ((G, "perm"), (I, "multi"), (W, "within")))
            assert same, "baseline variant does not reproduce results/null_replicates.npz"
            out["baseline_identical_to_cached_npz"] = same
    alt = [v for k, v in out["variants"].items() if k != "baseline"]
    out["range_over_non_baseline_variants_W"] = dict(DM=[min(v["W"]["DM"] for v in alt), max(v["W"]["DM"] for v in alt)],
                                                      p_DM=[min(v["W"]["p_DM"] for v in alt), max(v["W"]["p_DM"] for v in alt)],
                                                      min_holm=min(v["W"]["min_holm"] for v in alt))
    return out


# ── k ──────────────────────────────────────────────────────────────────────────
def block_k(c, seeds=(17, 101, 202, 303, 20261204), B=B_MAIN):
    """(1) Monte Carlo SE of the reported primary p-values (from results/summary.json);
    (2) H_W joint p within the SD terciles and halves of Section S6 under five seeds (regenerated nulls)."""
    S = json.load(open(os.path.join(ROOT, "results", "summary.json")))
    Bs = S["B"]
    def se_two(p): return float(np.sqrt(p * (2 - p) / Bs))
    def se_one(p): return float(np.sqrt(p * (1 - p) / Bs))
    mcse = {"B": Bs, "formula": "two-sided marginal sqrt(p(2-p)/B); joint sqrt(p(1-p)/B)"}
    for m in ("G", "iid", "W"):
        mcse[m] = dict(p_two=S[m]["p_two"], se_two=[r4(se_two(x), 5) for x in S[m]["p_two"]],
                       p_DM=S[m]["p_DM"], se_DM=r4(se_one(S[m]["p_DM"]), 5))
    with mp.get_context("fork").Pool(min(4, len(seeds))) as pool:
        runs = dict(pool.map(gen_nulls, seeds))
    sd, obs_w = c["sd_i"], c["obs_w"]
    order = np.argsort(sd); terc = np.array_split(order, 3); med = np.median(sd)
    masks = {}
    for lab, idx in zip(["most regular tercile", "middle tercile", "least regular tercile"], terc):
        m = np.zeros(c["n_w"], bool); m[idx] = True; masks[lab] = m
    masks["below-median SD (more regular)"] = sd <= med
    masks["above-median SD (less regular)"] = sd > med
    strata = {}
    for lab, m in masks.items():
        o = obs_w[m].sum(0).astype(float); per = {}
        for s in seeds:
            r = runs[s][:, m, :].sum(1, dtype=np.int32).astype(float)
            pm = np.array([two_sided_p(r[:, j], o[j]) for j in range(5)])
            DM, pj, _, _ = mahalanobis_test(r, o)
            per[str(s)] = dict(DM=r4(DM, 3), p_DM=float(pj), min_holm=r4(holm_adjust(pm).min(), 3))
        pv = [v["p_DM"] for v in per.values()]
        strata[lab] = dict(n_women=int(m.sum()), per_seed=per, p_DM_range=[min(pv), max(pv)])
    res = {"mc_se_primary": mcse, "strata_by_seed": strata, "B": B, "seeds": list(seeds)}
    if 17 in runs:
        res["seed17_identical_to_cached_npz"] = bool(np.array_equal(runs[17], c["W"]))
    return res


# ── l ──────────────────────────────────────────────────────────────────────────
def block_l(_c=None):
    """Marquette: are there recorded cycles that look like two cycles merged by a missed onset?
    Ratio of each cycle length to the median of the same woman's other cycles; with the
    estimated ovulation day and luteal length where charted. A merged cycle would sit near ratio 2."""
    d = pd.read_csv(COHORTS["marquette"][0], encoding="utf-8-sig")
    for col in ("LengthofCycle", "EstimatedDayofOvulation", "LengthofLutealPhase"):
        d[col] = pd.to_numeric(d[col].astype(str).str.strip().replace("", np.nan), errors="coerce")
    g = d.groupby("ClientID", sort=False)["LengthofCycle"]
    d["med_other"] = g.transform(lambda s: [float(np.median(np.delete(s.values, i))) for i in range(len(s))])
    d["ratio"] = d["LengthofCycle"] / d["med_other"]
    med = g.median()
    top = d.sort_values("ratio", ascending=False).head(7)
    lut = d["LengthofLutealPhase"]; ov = d["EstimatedDayofOvulation"]
    both = lut.notna() & ov.notna()
    long_lut = d[lut >= 19]
    return dict(
        luteal_n=int(lut.notna().sum()), luteal_mean=r4(lut.mean(), 1), luteal_sd=r4(lut.std(ddof=1), 1),
        luteal_ge19_cycles=int(len(long_lut)), luteal_ge19_women=int(long_lut["ClientID"].nunique()),
        luteal_ge19_by_woman={str(k): int(v) for k, v in long_lut["ClientID"].value_counts().head(5).items()},
        L_eq_ov_plus_luteal=int((d.loc[both, "LengthofCycle"] == ov[both] + lut[both]).sum()), n_ov_and_luteal=int(both.sum()),
        ratio_ge14_and_luteal_ge19=int(((d["ratio"] >= 1.4) & (lut >= 19)).sum()),
        n_cycles=int(len(d)), max_ratio=r4(d["ratio"].max(), 2),
        n_ratio_ge={str(k): int((d["ratio"] >= k).sum()) for k in (1.4, 1.5, 1.6, 1.7, 1.8)},
        n_women_median_le_27=int((med <= 27).sum()),
        note="a doubled cycle fits the archive's 18-54-day range only for women with median length <= 27",
        top=[dict(woman=str(r.ClientID), cycle=int(r.CycleNumber), L=int(r.LengthofCycle), median_other=float(r.med_other),
                  ratio=r4(r.ratio, 2), ovulation_day=None if pd.isna(r.EstimatedDayofOvulation) else int(r.EstimatedDayofOvulation),
                  luteal=None if pd.isna(r.LengthofLutealPhase) else int(r.LengthofLutealPhase)) for r in top.itertuples()])


# ── driver ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("blocks", nargs="*", default=list("abcdefghijkl"))
    ap.add_argument("--R", type=int, default=400)
    ap.add_argument("--BIN", type=int, default=2000)
    a = ap.parse_args()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out["labels"] = PATTERN_LABELS
    t0 = time.time()
    need = set(a.blocks) & set("abcefhik")
    cohorts = {k: load_cohort(k) for k in (COHORTS if need & set("abcehi") else ["marquette"])} if need else {}
    for blk in a.blocks:
        if blk in "abce":
            fn, key = {"a": (block_a, "a_sd_gap"), "b": (block_b, "b_spearman_obs_vs_expected"),
                       "c": (block_c, "c_equal_weight"), "e": (block_e, "e_icc")}[blk]
            out[key] = {k: fn(c) for k, c in cohorts.items()}
            if blk != "e":
                for k, c in cohorts.items():
                    out[key][k].update(B=c["B"], seed=c["seed"], source="cached H_W per-woman replicates")
        elif blk == "d":
            out["d_reproductive_category"] = block_d()
        elif blk == "f":
            out["f_seed_sensitivity"] = block_f(cohorts["marquette"])
        elif blk in "hi":
            fn, key = {"h": (block_h, "h_long_followup_share"), "i": (block_i, "i_cycles_per_woman")}[blk]
            out[key] = {k: fn(c) for k, c in cohorts.items()}
        elif blk == "l":
            out["l_long_cycle_check"] = block_l()
        elif blk == "k":
            out["k_mcse_and_strata_by_seed"] = block_k(cohorts["marquette"])
        elif blk == "j":
            out["j_marquette_preprocessing"] = block_j()
        elif blk == "g":
            out["g_negative_ar1_power"] = block_g(R=a.R, B_IN=a.BIN)
        print(f"block {blk} done ({time.time() - t0:.0f}s)", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k[0] in a.blocks}, indent=1))
    print("wrote", OUT)
