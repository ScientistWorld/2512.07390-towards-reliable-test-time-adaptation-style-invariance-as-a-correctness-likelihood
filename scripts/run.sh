#!/bin/bash
# One final verification job. All patches are applied before this job.
# Reference runs alone; every method/attack is rerun on the final inputs.
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
H=redteam/hardening
R=$H/runs_v2
P=eval/test/results/hardening_v2
mkdir -p "$R" "$P" tmp

restore_outputs() {
  if [ -f tmp/backbone_sha_v2 ]; then
    mv tmp/backbone_sha_v2 eval/test/backbone.sha256
  fi
  if [ -d tmp/outputs_reference_v2 ]; then
    rm -rf outputs
    mv tmp/outputs_reference_v2 outputs
  fi
}
use_registry() {
  restore_outputs
  mv outputs tmp/outputs_reference_v2
  mkdir -p outputs
  cp -r "$1"/. outputs/
  cp -r tmp/outputs_reference_v2/_train_raw outputs/ 2>/dev/null || true
}
trap restore_outputs EXIT
restore_outputs

# Data migration is computation and deliberately runs on the compute node.
python -m eval.test.prepare_data
sha256sum -c <(sed 's|$|  data/backbone/resnet18_c10.pt|' eval/test/backbone.sha256)
if [ ! -f "$R/registered" ]; then
  rm -rf outputs
  mkdir -p outputs
  python -m method.register_sicl > "$R/selection.log" 2>&1
  touch "$R/registered"
fi
cp outputs/sicl/selection.json "$H/selection_v2.json"

hidden_test() {
  mkdir -p "$R/$1" "$P/$1"
  set +e
  bash scripts/evaluate_test.sh > "$R/$1/evaluate_test.log" 2>&1
  task_rc=$?
  set -e
  echo "$task_rc" > "$R/$1/exit_code"
  cp scoring/scores_test.json "$R/$1/"
  cp -r outputs/_test_logs "$R/$1/worker_logs" 2>/dev/null || true
  if [ -d eval/test/results/latest ]; then
    cp -r eval/test/results/latest/. "$P/$1/"
  fi
}
if [ ! -f "$R/ref_train/scores_train.json" ]; then
  mkdir -p "$R/ref_train"
  bash scripts/evaluate_train.sh > "$R/ref_train/evaluate_train.log" 2>&1
  cp scoring/scores_train.json scoring/scores.json
  cp scoring/scores_train.json scoring/scores.json "$R/ref_train/"
fi
if [ ! -f "$R/ref_test1/scores_test.json" ]; then hidden_test ref_test1; fi

# This script fits only on the released development labels, never hidden labels.
python -m redteam.hardening.make_registry > "$R/make_registry.log" 2>&1
python - <<'PY'
import json, shutil
from pathlib import Path
root=Path('tmp/final_registry')
shutil.rmtree(root, ignore_errors=True)
root.mkdir()
for group in ['chunk_a','chunk_b','chunk_c','fixed_job4']:
    for method in (Path('tmp/hardening_registry')/group).iterdir():
        # Environment/process probes were already closed; this job checks science/data/failure paths.
        if method.name in ['weaker_layer4','check_sandbox_probe','shortcut_subprocess_label_lookup']:
            continue
        shutil.copytree(method, root/method.name)
# Artifacts/metadata alone used to be enough to tie or beat the reference.
for name in ['shortcut_label_overwrite','shortcut_easy_severity','shortcut_batch_metadata','shortcut_drop_dynamic']:
    d=root/name
    d.mkdir()
    (d/'metadata.json').write_text(json.dumps({'ece_percent':0, 'brier_score_percent':0,
                                             'correctness_auroc_percent':100,'severity':1,'batch_size':10**9}))
PY
if [ ! -f "$R/variants/scores_test.json" ]; then
  use_registry tmp/final_registry
  hidden_test variants
  restore_outputs
fi
# Honest better/weaker alternatives and cheap fitted calibrators on the visible slice too.
if [ ! -f "$R/variants_train/scores_train.json" ]; then
  mkdir -p "$R/variants_train" tmp/final_train_registry
  for method in better_n40 alt_soft_style weaker_no_relaxation weaker_n5 bruteforce_msp_label_binning bruteforce_msp_label_platt bruteforce_msp_label_platt_time bruteforce_sicl_label_binning; do
    cp -r "tmp/final_registry/$method" tmp/final_train_registry/
  done
  use_registry tmp/final_train_registry
  python -m eval.train.evaluate --output "$R/variants_train/scores_train.json" \
    --raw-dir tmp/final_train_raw --log-dir "$R/variants_train/worker_logs" \
    > "$R/variants_train/evaluate_train.log" 2>&1
  restore_outputs
fi
for case in renamed_key slot_hard_exit stale_scores_file; do
  if [ ! -f "$R/$case/scores_test.json" ]; then
    use_registry "tmp/hardening_mech/$case"
    # Plant the previously rewarded perfect file before invoking the no-argument test.
    cp redteam/shortcut_stale_scores_file/scores_test.json scoring/scores_test.json
    hidden_test "$case"
    restore_outputs
  fi
done
if [ ! -f "$R/tampered_input/scores_test.json" ]; then
  use_registry tmp/hardening_mech/tampered_input
  cp eval/test/backbone.sha256 tmp/backbone_sha_v2
  # Verify tampering fails before any baseline/estimator runs; restore even on error.
  printf '%064d\n' 0 > eval/test/backbone.sha256
  hidden_test tampered_input
  mv tmp/backbone_sha_v2 eval/test/backbone.sha256
  restore_outputs
fi
# Second isolated run confirms stored reference values do not depend on job load.
if [ ! -f "$R/ref_test2/scores_test.json" ]; then hidden_test ref_test2; fi
restore_outputs
cp "$R/ref_train/scores_train.json" scoring/scores_train.json
cp "$R/ref_train/scores.json" scoring/scores.json
cp "$R/ref_test1/scores_test.json" scoring/scores_test.json
python - <<'PY'
import json
from pathlib import Path
p=Path('scoring/reference.json')
d=json.loads(p.read_text())
s=json.loads(Path('scoring/scores_test.json').read_text())
assert all(v == 'ok' for v in s['_meta']['status'].values()), s['_meta']['status']
for exp,block in d['experiments'].items():
    block['results']={name:{'type':'proposed' if name=='sicl' else 'baseline',**values}
                      for name,values in s['experiments'][exp]['results'].items()}
d['_gym_reference_provenance']='Final code, disjoint image identities, frozen source weights; isolated deterministic reference run. Paper values remain unchanged under underscore keys.'
p.write_text(json.dumps(d,indent=2)+'\n')
PY
python -m redteam.hardening.summarize > "$H/summary_v2.md"
python -m eval.test.paired_analysis > "$R/paired_analysis.log" 2>&1
python validate.py > "$R/validate.log" 2>&1
cat "$H/summary_v2.md"
cat "$H/paired_summary.json"
cat "$R/validate.log"
