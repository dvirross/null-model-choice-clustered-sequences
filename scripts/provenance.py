"""Provenance metadata for the Marquette result files.

``meta(**extra)`` returns a small dict (git commit and dirty flag, SHA-256 of
data/FilteredData.csv, command line, Python/NumPy/SciPy/pandas versions, bit
generator, UTC timestamp) that scripts embed in their outputs; extra keys
(seed, B, ...) are added verbatim.

Run as a script, it writes results/provenance.json: the same metadata plus,
for every file in results/, its SHA-256, size and the script that writes it,
mirroring external_replication/results/provenance.json:

    python scripts/provenance.py
"""
import hashlib, json, os, platform, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(ROOT, "data", "FilteredData.csv")

# result file -> (generating command, seed(s) used); seeds are the scripts' defaults
GENERATORS = {
    "null_replicates.npz": ("python scripts/rerun_nulls.py 50000 17", "17"),
    "sim_validation.npz": ("python scripts/sim_validation.py", "Part A 100/101/102; Part B 1000-1003, 2000-2003; Part C 300"),
    "summary.json": ("python scripts/postprocess.py", "17 (pairwise permutations)"),
    "hcc_null.npz": ("python scripts/hcc_rule.py 50000 17", "17"),
    "hcc_joint.npz": ("python scripts/hcc_joint.py 50000 17", "17"),
    "heterogeneity_benchmark.json": ("python scripts/heterogeneity_benchmark.py", "17"),
    "per_woman_hw.json": ("python scripts/per_woman_hw.py", "cached replicates (seed 17)"),
    "report_values.json": ("python scripts/report_values.py", "derived from both cohorts"),
    "per_woman_hw_utah.json": ("python scripts/per_woman_hw.py external_replication/data/sequences.csv external_replication/results/null_replicates.npz results/per_woman_hw_utah.json", "cached Utah replicates (seed 17)"),
    "directional_ordering.json": ("python scripts/directional_ordering.py", "cached replicates (seed 17)"),
    "directional_ordering_utah.json": ("python scripts/directional_ordering.py", "cached Utah replicates (seed 17)"),
    "independent_check.json": ("python -I scripts/independent_check.py", "see file"),
    "robustness_checks.json": ("python scripts/robustness_checks.py [blocks]", "17 (block f also 101, 202, 303, 20261204; block g 5025, 5050)"),
    "strict_dilug.json": ("python scripts/strict_dilug.py", "17"),
    "sample_descriptives.json": ("python scripts/sample_descriptives.py", "none (deterministic)"),
    "power_fine_grid.json": ("python scripts/power_fine_grid.py", "persistence 2010-2012; AR(1) 1010-1011"),
    "pairwise_hw.json": ("python scripts/pairwise_hw.py", "cached replicates (seed 17)"),
    "exact_means.json": ("python scripts/exact_means.py", "none (closed form; compared with cached replicates)"),
    "lag_autocorr.json": ("python scripts/lag_autocorr.py", "17 (same within-woman permutation stream as directional_ordering.py)"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def meta(**extra):
    import numpy, scipy, pandas
    status = _git("status", "--porcelain", "--untracked-files=no")
    out = dict(code_commit=_git("rev-parse", "HEAD"),
               working_tree_dirty=None if status is None else bool(status),
               data_file="data/FilteredData.csv", data_sha256=sha256(DATA),
               command=" ".join([os.path.basename(sys.executable)] + [os.path.relpath(a, ROOT) if os.path.exists(a) else a
                                                                     for a in sys.argv]),
               python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
               pandas=pandas.__version__, bit_generator="PCG64 (numpy.random.default_rng)",
               timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out.update(extra)
    return out


if __name__ == "__main__":
    res = os.path.join(ROOT, "results")
    files = {}
    for f in sorted(os.listdir(res)):
        p = os.path.join(res, f)
        if not os.path.isfile(p) or f == "provenance.json":
            continue
        cmd, seed = GENERATORS.get(f, (None, None))
        files[f] = dict(sha256=sha256(p), bytes=os.path.getsize(p), generated_by=cmd, seeds=seed,
                        last_modified_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(p))))
    out = meta(note="Hashes describe the result files as they are on disk when this script ran; the code commit is "
                    "HEAD at that time, not necessarily the commit that produced each file (see each file's own "
                    "metadata where present and the git log).", files=files)
    with open(os.path.join(res, "provenance.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))
    print(f"wrote results/provenance.json ({len(files)} files)")
