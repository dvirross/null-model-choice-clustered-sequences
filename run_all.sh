#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg
mkdir -p results notebooks external_replication/{results,notebooks}
case ${1:-full} in
  prepare|full) ;;
  *) echo 'Usage: bash run_all.sh [prepare|full]' >&2; exit 2 ;;
esac
sha256sum -c <<'HASH'
9fa76583129db58af44adb21a0612217b207120fb61d478fb343a61291732a89  data/RawData.csv
ad67a3eed731a038d6502a1eb42a9dcddf8f6c69a607a61b85f3798198043dac  external_replication/data/raw/CrMcyclelength_share.csv
HASH
python scripts/filter_raw.py data/RawData.csv data/FilteredData.csv
python external_replication/scripts/prepare_utah.py
sha256sum -c <<'HASH'
508ee88efb18bcd29c7ed6f841827377bb8d72a8c7dd38fdeb40cf08691f7811  data/FilteredData.csv
08dddb0c04c6a107b95eefc6ef081fabedfe2e22bd8c9832ce6e1af45a9ee37f  external_replication/data/sequences.csv
HASH
python scripts/patterns.py data/FilteredData.csv
if [[ ${1:-full} == prepare ]]; then exit 0; fi
python scripts/rerun_nulls.py 50000 17
python scripts/test_nulls.py
python scripts/postprocess.py
python scripts/sim_validation.py
python scripts/power_fine_grid.py
python scripts/hcc_rule.py 50000 17
python scripts/hcc_joint.py 50000 17
python external_replication/scripts/run_external.py --nproc 3
python external_replication/scripts/all_runs_sensitivity.py
python external_replication/scripts/preprocessing_sensitivity.py
python scripts/heterogeneity_benchmark.py
python scripts/robustness_checks.py
python scripts/per_woman_hw.py
python scripts/directional_ordering.py
python scripts/pairwise_hw.py
python scripts/exact_means.py
python scripts/lag_autocorr.py
python -I scripts/independent_check.py
python scripts/strict_dilug.py
python scripts/sample_descriptives.py
python scripts/build_notebook.py
python external_replication/scripts/build_replication_notebook.py
(cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 analysis.ipynb)
(cd external_replication/notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 replication.ipynb)
python paper/figures/gen_consort_flow.py
python scripts/provenance.py
