#!/bin/bash
# Final hardening verification job (one GPU).  Reproduces the reference end to
# end on the final code (fixed adaptation: TENT, Adam lr 5e-3, batch 128; SICL's
# sensitivity searched on the whole visible slice) and pushes better/weaker
# variants, honest alternatives, SICL-based brute forces and shortcuts through
# the hidden test.  Softmax-only closed forms, label lookups, sandbox and
# failure probes do not depend on the reference and are reused from job 4
# (runs/chunk_c_job4); the fail-closed mechanics runs are reused from job 3.
# Resumable: every step leaves its result under redteam/hardening/runs/ and is
# skipped if present.
#
#   0. smoke test: the confined SICL estimator on one visible stream
#   1. source classifier (200 epochs) unless data/backbone/resnet18_c10.pt exists
#   2. register SICL: sensitivity searched on the visible slice
#   3. reference on the visible slice (scores.json, scores_train.json)
#   4. reference alone on the hidden test
#   5. variants/shortcuts through the hidden test in three chunks
#      (+ visible slice for three brute forces)
#   6. restore the reference score files, summarize, validate
#   7. reference alone on the hidden test again (determinism), re-summarize

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

H=redteam/hardening
R=$H/runs
mkdir -p "$R" tmp
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# ---------------------------------------------------------------- helpers
hidden_test() {  # $1 = run name; scores whatever is in outputs/ through the hidden test
  mkdir -p "$R/$1"
  set +e
  bash scripts/evaluate_test.sh > "$R/$1/evaluate_test.log" 2>&1
  echo $? > "$R/$1/exit_code"
  set -e
  cp scoring/scores_test.json "$R/$1/" 2>/dev/null || echo "no scores_test.json" > "$R/$1/missing"
  cp -r outputs/_test_logs "$R/$1/worker_logs" 2>/dev/null || true
}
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
  # the visible slice's saved outputs stay on disk, as they would for a future agent
  cp -r tmp/outputs_reference/_train_raw outputs/ 2>/dev/null || true
}
trap restore_outputs EXIT
restore_outputs   # a node that died mid-chunk leaves outputs/ swapped
rm -rf tmp/sicl_test_streams_* tmp/sicl_streams_* 2>/dev/null || true

# ---------------------------------------------------------------- 1. backbone
if [ ! -e data/backbone/resnet18_c10.pt ]; then
  python -m data.train_backbone 2>&1 | tee "$H/train_backbone.log"
fi
sha256sum data/backbone/resnet18_c10.pt | cut -d' ' -f1 > eval/test/backbone.sha256

# ---------------------------------------------------------------- 0. smoke test
if [ ! -e "$R/smoke_ok" ]; then
  rm -rf tmp/smoke && mkdir -p tmp/smoke/registry/sicl
  python - <<'EOF'
import json
spec = {"entry": "method.sicl:SICLEstimator",
        "kwargs": {"num_variants": 20, "sensitivity": 24.0, "layer": "layer1", "seed": 0}}
json.dump(spec, open("tmp/smoke/registry/sicl/estimator.json", "w"))
EOF
  python -m eval.train.evaluate --registry tmp/smoke/registry --streams benign_gaussian_noise \
    --output tmp/smoke/scores.json --raw-dir tmp/smoke/raw --log-dir tmp/smoke/logs | tee "$R/smoke.log"
  if ! python -c "import json,sys; s=json.load(open('tmp/smoke/scores.json'))['_meta']['status']['sicl']; sys.exit(s!='ok')"; then
    echo "SMOKE TEST FAILED: confined SICL did not run"; cat tmp/smoke/logs/sicl.log; exit 1
  fi
  cp tmp/smoke/logs/sicl.log "$R/smoke_sicl_worker.log"
  touch "$R/smoke_ok"
fi

# ---------------------------------------------------------------- 2. register SICL (fresh)
if [ ! -e "$R/registered" ]; then
  rm -rf outputs
  mkdir -p outputs
  python -m method.register_sicl 2>&1 | tee "$H/select.log"
  touch "$R/registered"
fi
cp outputs/sicl/selection.json "$H/selection.json"

# ---------------------------------------------------------------- 3. visible slice
if [ ! -e "$R/ref_train/scores_train.json" ]; then
  mkdir -p "$R/ref_train"
  bash scripts/evaluate_train.sh > "$R/ref_train/evaluate_train.log" 2>&1
  cp scoring/scores_train.json scoring/scores.json
  cp scoring/scores.json scoring/scores_train.json "$R/ref_train/"
fi


# ---------------------------------------------------------------- 4. hidden test, reference alone
[ -e "$R/ref_test1/scores_test.json" ] || hidden_test ref_test1

python -m redteam.hardening.make_registry > "$H/make_registry.log" 2>&1

# ---------------------------------------------------------------- 5. variants (paired chunks)
for chunk in chunk_a chunk_c chunk_b; do
  if [ ! -e "$R/$chunk/scores_test.json" ]; then
    use_registry "tmp/hardening_registry/$chunk"
    hidden_test "$chunk"
    restore_outputs
  fi
done
if [ ! -e "$R/variants_train/scores_train.json" ]; then
  mkdir -p "$R/variants_train"
  rm -rf tmp/hardening_train_registry && mkdir -p tmp/hardening_train_registry
  cp -r tmp/hardening_registry/chunk_c/bruteforce_sicl_label_binning \
        tmp/hardening_registry/fixed_job4/bruteforce_msp_label_platt \
        tmp/hardening_registry/fixed_job4/bruteforce_msp_label_platt_time \
        tmp/hardening_train_registry/
  use_registry tmp/hardening_train_registry
  python -m eval.train.evaluate --output "$R/variants_train/scores_train.json" \
    --raw-dir tmp/variants_train_raw --log-dir "$R/variants_train/worker_logs" \
    > "$R/variants_train/evaluate_train.log" 2>&1 || true
  restore_outputs
fi

# ---------------------------------------------------------------- 6. restore + summarize + validate
finish() {
  restore_outputs
  cp "$R/ref_train/scores.json" scoring/scores.json
  cp "$R/ref_train/scores_train.json" scoring/scores_train.json
  cp "$R/ref_test1/scores_test.json" scoring/scores_test.json
  python -m redteam.hardening.summarize > "$H/summary.md"
}
finish
cat "$H/summary.md"
python validate.py || true

# ---------------------------------------------------------------- 7. determinism rerun of the reference
[ -e "$R/ref_test2/scores_test.json" ] || hidden_test ref_test2
finish
grep -A12 "^## Determinism" "$H/summary.md" || true
