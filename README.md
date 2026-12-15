# Null-Model Choice for Rule-Defined Pattern Counts in Clustered Longitudinal Sequences

**Application to Jewish Halachic Menstrual Anticipation Rules**

Dvir Ross

Reproduction code for a study of how the choice of null model affects tests of five menstrual cycle patterns motivated by Jewish halachic rules (*vesset*). The analysis compares pooled and within-woman permutations in the Marquette and Utah cohorts.

This source-only distribution builds the Marquette analysis and Utah replication from the original deposits. It includes no participant files, cached simulations, executed notebooks, manuscript files, or review documents. The MIT licence applies to the code. Obtain each dataset under its own terms and cite both deposits.

## Prepare the inputs

Use a Linux environment with Bash, sha256sum and Python 3.13. The numerical dependencies are pinned in requirements.txt. Use a clean virtual environment with a matching Python kernel for Jupyter.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data external_replication/data/raw
```

1. Download Fehring (2012), [Menstrual Cycle Data](https://epublications.marquette.edu/data_nfp/7/) from Marquette University. Save the original CSV as `data/RawData.csv`.
2. Download Stanford and Najmabadi (2023), [Menstrual Cycles Length of Women in the USA and Canada, 1990–2013](https://doi.org/10.7278/S50d-4gxs-s4hj). Extract `CrMcyclelength_share.csv` to `external_replication/data/raw/`.

Run `bash run_all.sh prepare` to check both input hashes, prepare the cohorts, check the hashes of both processed files and compare the two implementations of the pattern counts. A hash mismatch can indicate a different release, encoding or line endings. Use the original bytes. The duplicate-record rule identifies the unique series with two successive copies of cycle numbers 1 through 8 in the pinned source. It keeps the second copy in the primary analysis. The sensitivity analysis also evaluates the first copy.

### File checksums

The following SHA-256 digests identify the two source files and the two processed files used in the analysis.

| File | SHA-256 |
|---|---|
| Marquette source | `9fa76583129db58af44adb21a0612217b207120fb61d478fb343a61291732a89` |
| Marquette filtered | `508ee88efb18bcd29c7ed6f841827377bb8d72a8c7dd38fdeb40cf08691f7811` |
| Utah source CSV | `ad67a3eed731a038d6502a1eb42a9dcddf8f6c69a607a61b85f3798198043dac` |
| Utah sequences | `08dddb0c04c6a107b95eefc6ef081fabedfe2e22bd8c9832ce6e1af45a9ee37f` |

## Rebuild the analyses

Run `bash run_all.sh full` from this directory. It includes the preparation step, generates the permutation replicates before testing them, then runs the sensitivity analyses and creates the notebooks. Allow several hours for a full run. Keep generated files and participant-level results local.

| Check | Marquette | Utah |
|---|---|---|
| Women | 118 | 270 |
| Cycles | 1,554 | 2,139 |
| Counts (Haflaga, Dilug, Week, Week-Dilug, Dilug-in-Dilug) | 26, 61, 32, 18, 27 | 41, 76, 35, 42, 41 |
| Global joint distance | 5.07 | 10.04 |
| Within-woman joint distance | 2.97 | 1.22 |

See `results/summary.json` and `external_replication/results/summary.json` for the joint tests. The generated notebooks are `notebooks/analysis.ipynb` and `external_replication/notebooks/replication.ipynb`. The figures are generated under `paper/figures/` and `external_replication/results/figures/`.

## Figure map

| Article | Generated file  | Article | Generated file |
|---|---|---|---|
| Figure 1 | `fig1_cycle_distribution` | Figure 7 | `fig10_power` |
| Figure 2 | `fig2_consort_flow` | Figure S1 | `fig8_chisq_heatmap` |
| Figure 3 | `fig3_null_distributions` | Figure S2 | `figE2_null_distributions` |
| Figure 4 | `fig6_stratified_comparison` | Figure S3 | `figE5_comparison_z` |
| Figure 5 | `fig7_dm_nulldist` | Figure S4 | `fig5_cdfs` |
| Figure 6 | `fig9_joint_3panels` | Figure S5 | `fig4_zscores` |
| | | Figure S6 | `figA1_heaping_diagnostic` |
