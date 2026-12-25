# Null-Model Choice for Rule-Defined Pattern Counts in Clustered Longitudinal Sequences

**Application to Jewish Halachic Menstrual Anticipation Rules**

Dvir Ross

Reproduction code for a study of how the choice of null model affects tests of five menstrual cycle patterns motivated by Jewish halachic rules (*vesset*). The analysis compares pooled and within-woman permutations in the Marquette and Utah cohorts.

This source-only distribution builds the Marquette analysis and Utah replication from the original deposits. It includes no participant files, cached simulations, executed notebooks, manuscript files, or review documents.

## Citation

Release `v1.1.0` is the version that accompanies the submission to the *Journal of the Royal Statistical Society, Series A*. Zenodo archives each release; cite the version you used. The concept DOI [10.5281/zenodo.25255223](https://doi.org/10.5281/zenodo.25255223) always resolves to the latest version. The earlier release `v1.0-bj-submission` is archived at [10.5281/zenodo.25255224](https://doi.org/10.5281/zenodo.25255224).

Version 1.1.0 adds three post hoc analyses and updates the figures to the journal's style:

| Script | Output | Reported in |
|---|---|---|
| `scripts/oe_bounds.py` | `results/oe_bounds.json` | observed-to-expected ratios with null ranges (Table 3) and the upper bound on the persistence parameter (Section 4.5) |
| `scripts/mean_centred_null.py` | `results/mean_centred_null.json` | share of the heterogeneity gap explained by each woman's typical length (Section 5.1) |
| `scripts/joint_p_batches.py` | `results/joint_p_batches.json` | Monte Carlo variability of the joint within-woman p-value (Section 3.4) |

The figure builder now labels panels A, B, C, hatches the multinomial null for greyscale print and draws Figure 5 (`fig9b_joint_2panels`). No counting rule, null generator or test statistic changed.

## Code and data licences

The [MIT License](LICENSE) applies to the code in this repository. The original archives distribute the datasets separately under their own terms.

- [Marquette](https://epublications.marquette.edu/data_nfp/7/) (Fehring, 2012) is licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
- [Utah](https://doi.org/10.7278/S50d-4gxs-s4hj) (Stanford and Najmabadi, 2023) is licensed under CC BY-NC.

Follow the terms of each dataset and cite both original deposits when reproducing the analysis.

## Prepare the inputs

Use a Linux environment with Bash, sha256sum and Python 3.13. The numerical dependencies are pinned in requirements.txt. Use a clean virtual environment with a matching Python kernel for Jupyter.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run_all.sh prepare
```

The `prepare` and `full` commands fetch any missing source CSVs automatically. To test downloads alone, run `bash run_all.sh fetch` with Bash and Python. This step uses only the Python standard library.

For Marquette the script first requests the **Additional Files** CSV. If that request fails or returns a different checksum (including an HTML challenge page), it tries a [versioned copy from the author's dissertation repository](https://raw.githubusercontent.com/dvirross/PhD/1a6981220977ff50337351cc4c01899543707a00/datasets/RawData.csv). Both sources must match the same SHA-256 digest. For Utah the script requests the CSV from The Hive.

The script checks each download before saving it. It reuses existing files without network access if their checksums match. If a local file differs, the script stops and leaves it untouched. Move that file aside to retry the download. Keep all data files local and observe the original data licences.

### Manual or offline setup

If outbound connections are restricted, obtain the files through a browser or copy previously verified originals into the indicated locations. Create the directories with `mkdir -p data external_replication/data/raw`.

1. Marquette, Fehring (2012), [Menstrual Cycle Data](https://epublications.marquette.edu/data_nfp/7/). Under **Additional Files** choose `FedCycleData071012 (2).csv` instead of the main SPSS file. Save the CSV as `data/RawData.csv`. The versioned copy above is an alternative.
2. Utah, Stanford and Najmabadi (2023), [Menstrual Cycles Length of Women in the USA and Canada, 1990–2013](https://doi.org/10.7278/S50d-4gxs-s4hj). Save [the cycle table](https://hive.utah.edu/records/3zhb1-48n69/files/CrMcyclelength_share.csv?download=1) as `external_replication/data/raw/CrMcyclelength_share.csv`.

Keep the original bytes, including line endings and encoding. Opening and resaving a CSV in a spreadsheet program can change its checksum.

Run `bash run_all.sh prepare` to check both input hashes, prepare the cohorts, check the hashes of both processed files and compare the two implementations of the pattern counts. The duplicate-record rule identifies the unique series with two successive copies of cycle numbers 1 through 8 in the pinned source. It keeps the second copy in the primary analysis. The sensitivity analysis also evaluates the first copy.

The Marquette checksum identifies the exact research copy used for the article. It is author-supplied. During the independent audit the Marquette server returned HTTP 403, so the archived copy could be checked against the expected digest but could not be compared with a fresh download from the university.

### File checksums

The following SHA-256 digests identify the two source files and the two processed files used in the analysis.

| File | SHA-256 |
|---|---|
| Marquette source | `9fa76583129db58af44adb21a0612217b207120fb61d478fb343a61291732a89` |
| Marquette filtered | `508ee88efb18bcd29c7ed6f841827377bb8d72a8c7dd38fdeb40cf08691f7811` |
| Utah source CSV | `ad67a3eed731a038d6502a1eb42a9dcddf8f6c69a607a61b85f3798198043dac` |
| Utah sequences | `08dddb0c04c6a107b95eefc6ef081fabedfe2e22bd8c9832ce6e1af45a9ee37f` |

## Rebuild the analyses

Run `bash run_all.sh full` from this directory. It includes the preparation step, generates the permutation replicates before testing them, then runs the sensitivity analyses and creates the notebooks. The independent Linux run on four cores took 2 h 10 min with three Utah workers. The longest steps were the Utah analysis (36 min), heterogeneity benchmark (22 min) and primary simulation validation (17 min). Runtime varies by machine. Keep generated files and participant-level results local.

| Check | Marquette | Utah |
|---|---|---|
| Women | 118 | 270 |
| Cycles | 1,554 | 2,139 |
| Counts (Haflaga, Dilug, Week, Week-Dilug, Dilug-in-Dilug) | 26, 61, 32, 18, 27 | 41, 76, 35, 42, 41 |
| Global joint distance | 5.07 | 10.04 |
| Within-woman joint distance | 2.97 | 1.22 |

See `results/summary.json` and `external_replication/results/summary.json` for the joint tests. The generated notebooks are `notebooks/analysis.ipynb` and `external_replication/notebooks/replication.ipynb`. The figures are generated under `paper/figures/` and `external_replication/results/figures/`.

## Additional reported values

The workflow writes both per-woman summaries to `results/per_woman_hw.json` and `results/per_woman_hw_utah.json`. It derives Table S11 from unrounded replicate moments. The values, cohort contrasts, Utah descriptive checks, percentile bounds and exact binomial intervals are in `results/report_values.json`. The Utah notebook reads this file. For an existing run with both sets of replicates and the heterogeneity benchmark, run `python scripts/report_values.py` before rebuilding that notebook.

## Figure map

| Article | Generated file  | Article | Generated file |
|---|---|---|---|
| Figure 1 | `fig1_cycle_distribution` | Figure S1 | `fig8_chisq_heatmap` |
| Figure 2 | `fig3_null_distributions` | Figure S2 | `figE2_null_distributions` |
| Figure 3 | `fig6_stratified_comparison` | Figure S3 | `figE5_comparison_z` |
| Figure 4 | `fig7_dm_nulldist` | Figure S4 | `fig5_cdfs` |
| Figure 5 | `fig9b_joint_2panels` | Figure S5 | `fig4_zscores` |
| Figure 6 | `fig10_power` | Figure S6 | `figA1_heaping_diagnostic` |
| | | Figure S7 | `fig2_consort_flow` |
| | | Figure S8 | `fig9_joint_3panels` |
