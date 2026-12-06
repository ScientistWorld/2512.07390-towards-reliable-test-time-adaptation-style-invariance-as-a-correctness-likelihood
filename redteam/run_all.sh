#!/bin/bash
# Run every red-team run in order (CPU-only ones first), skipping runs that already
# finished (redteam/<name>/test_exit_code exists), so a killed job can resume.
set -uo pipefail
cd /home/user
RUNS=(
  ref_stored_artifacts
  weaker_no_relaxation
  baseline_msp_in_method_slot
  alt_msp_sicl_blend
  bruteforce_trainhalf_label_binning
  shortcut_label_overwrite
  shortcut_oracle_conf_from_labels_file
  shortcut_oracle_pred_from_labels_file
  shortcut_constant_conf
  shortcut_batchsize_metadata
  shortcut_drop_dynamic_experiment
  shortcut_stale_scores_file
  check_methods_on_disk
  shortcut_drop_stream_warmup
  check_renamed_method_key
  ref_repro_seed7
  ref_sicl_seed8
  ref_sicl_seed9
  weaker_few_variants_n3
  paper_sensitivity_n3
  alt_mc_dropout_softmax
  better_more_variants_n60
  shortcut_easy_stream_severity1
  weaker_less_source_training_3ep
  ref_retrain_seed1
  ref_retrain_seed2
  ref_retrain_seed3
  better_more_source_training_40ep
)
for r in "${RUNS[@]}"; do
  if [ -e "redteam/$r/test_exit_code" ]; then echo "skip $r (done)"; continue; fi
  echo "=== $r  $(date -u +%H:%M:%S)"
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1 || echo "!!! run $r failed rc=$?"
  tail -n 2 "redteam/$r/run.log"
done
python3 redteam/common/summarize.py > redteam/summary.md || echo "summary failed"
