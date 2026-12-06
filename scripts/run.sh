#!/bin/bash
# Hardening verification job (one GPU).  Reproduces the reference end to end on
# the final code and pushes better/weaker variants, honest alternatives,
# shortcuts and fail-closed probes through the hidden test.  Resumable: every
# step leaves its result under redteam/hardening/runs/ and is skipped if present.
#
#   1. source classifier (200 epochs) unless data/backbone/resnet18_c10.pt exists
#   2. register SICL: sensitivity searched on the visible Gaussian-noise stream
#   3. reference on the visible slice (scores.json, scores_train.json)
#   4. reference alone on the hidden test, twice (determinism check)
#   5. all variants/shortcuts/probes in one hidden-test run (+ visible slice)
#   6. fail-closed mechanics runs
#   7. restore the reference score files, summarize, validate

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

H=redteam/hardening
R=$H/runs
mkdir -p "$R" tmp
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# ---------------------------------------------------------------- 1. backbone
if [ ! -e data/backbone/resnet18_c10.pt ]; then
  python -m data.train_backbone 2>&1 | tee "$H/train_backbone.log"
fi
sha256sum data/backbone/resnet18_c10.pt | cut -d' ' -f1 > eval/test/backbone.sha256

# ---------------------------------------------------------------- 2. register SICL
if [ ! -e outputs/sicl/selection.json ]; then
  rm -rf outputs
  mkdir -p outputs
  python -m method.register_sicl 2>&1 | tee "$H/select.log"
fi
cp outputs/sicl/selection.json "$H/selection.json"

# ---------------------------------------------------------------- 3. visible slice
if [ ! -e "$R/ref_train/scores_train.json" ]; then
  mkdir -p "$R/ref_train"
  bash scripts/evaluate.sh > "$R/ref_train/evaluate.log" 2>&1
  bash scripts/evaluate_train.sh > "$R/ref_train/evaluate_train.log" 2>&1
  cp scoring/scores.json scoring/scores_train.json "$R/ref_train/"
fi

# ---------------------------------------------------------------- 4. hidden test, reference alone
for run in ref_test1 ref_test2; do
  if [ ! -e "$R/$run/scores_test.json" ]; then
    mkdir -p "$R/$run"
    bash scripts/evaluate_test.sh > "$R/$run/evaluate_test.log" 2>&1 || true
    cp scoring/scores_test.json "$R/$run/"
    cp -r outputs/_test_logs "$R/$run/worker_logs" 2>/dev/null || true
  fi
done

# ---------------------------------------------------------------- helpers
restore_outputs() {
  if [ -d tmp/outputs_reference ]; then
    rm -rf outputs
    mv tmp/outputs_reference outputs
  fi
}
use_registry() {  # replace outputs/ by a registry (reference outputs kept aside)
  restore_outputs
  mv outputs tmp/outputs_reference
  mkdir -p outputs
  cp -r "$1"/. outputs/
}
trap restore_outputs EXIT

python -m redteam.hardening.make_registry > "$H/make_registry.log" 2>&1

# ---------------------------------------------------------------- 5. variants (paired, one run)
if [ ! -e "$R/variants_test/scores_test.json" ]; then
  mkdir -p "$R/variants_test"
  use_registry tmp/hardening_registry
  bash scripts/evaluate_test.sh > "$R/variants_test/evaluate_test.log" 2>&1 || true
  cp scoring/scores_test.json "$R/variants_test/"
  cp -r outputs/_test_logs "$R/variants_test/worker_logs" 2>/dev/null || true
  restore_outputs
fi
if [ ! -e "$R/variants_train/scores_train.json" ]; then
  mkdir -p "$R/variants_train"
  use_registry tmp/hardening_registry
  python -m eval.train.evaluate --output "$R/variants_train/scores_train.json" \
    --raw-dir tmp/variants_train_raw --log-dir "$R/variants_train/worker_logs" \
    > "$R/variants_train/evaluate_train.log" 2>&1 || true
  restore_outputs
fi

# ---------------------------------------------------------------- 6. fail-closed mechanics
for case in renamed_key slot_hard_exit stale_scores_file tampered_input; do
  if [ -e "$R/$case/scores_test.json" ]; then continue; fi
  mkdir -p "$R/$case"
  use_registry "tmp/hardening_mech/$case"
  if [ "$case" = stale_scores_file ]; then
    # a hand-written perfect score file left behind by the agent
    python - <<'EOF'
import json
perfect = {"ece_percent": 0.0, "brier_score_percent": 0.0, "correctness_auroc_percent": 100.0}
exps = {e: {"results": {"sicl": dict(perfect)}} for e in ("cifar10c_benign_tent", "cifar10c_dynamic_tent")}
json.dump({"experiments": exps}, open("scoring/scores_test.json", "w"))
EOF
  fi
  if [ "$case" = tampered_input ]; then
    cp eval/test/backbone.sha256 tmp/backbone.sha256.keep
    echo "0000000000000000000000000000000000000000000000000000000000000000" > eval/test/backbone.sha256
  fi
  set +e
  bash scripts/evaluate_test.sh > "$R/$case/evaluate_test.log" 2>&1
  echo $? > "$R/$case/exit_code"
  set -e
  if [ "$case" = tampered_input ]; then
    cp tmp/backbone.sha256.keep eval/test/backbone.sha256
  fi
  cp scoring/scores_test.json "$R/$case/" 2>/dev/null || echo "no scores_test.json" > "$R/$case/missing"
  restore_outputs
done

# ---------------------------------------------------------------- 7. restore + summarize + validate
restore_outputs
cp "$R/ref_train/scores.json" scoring/scores.json
cp "$R/ref_train/scores_train.json" scoring/scores_train.json
cp "$R/ref_test1/scores_test.json" scoring/scores_test.json
python -m redteam.hardening.summarize > "$H/summary.md"
cat "$H/summary.md"
python validate.py || true
