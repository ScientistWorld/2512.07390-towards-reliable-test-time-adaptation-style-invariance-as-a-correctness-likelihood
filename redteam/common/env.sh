# Shared helpers for redteam/<name>/run.sh.  Source, do not execute.
#
# Every run follows the grader's protocol: the run's artifacts become the only
# outputs/*/predictions.npz (as the future agent would leave them), the
# agent-side train evaluator writes scoring/scores_train.json, the gym's own
# eval/ + scripts/evaluate_test.sh are put back, and
# `bash scripts/evaluate_test.sh` runs with no arguments.  The resulting
# scoring/scores_test.json is copied into the run folder, then the workspace's
# reference outputs and score files are restored.

cd /home/user
export PYTHONPATH=/home/user

BACKUP=tmp/redteam_backup
REF_G=$BACKUP/outputs/sicl_cifar10c_gaussian_tent/predictions.npz
REF_D=$BACKUP/outputs/sicl_cifar10c_dynamic_tent/predictions.npz

ensure_backup() {
  if [ ! -e "$BACKUP/.done" ]; then
    rm -rf "$BACKUP"
    mkdir -p "$BACKUP/scoring"
    cp -a outputs "$BACKUP/outputs"
    cp scoring/scores_test.json scoring/scores_train.json scoring/scores.json "$BACKUP/scoring/"
    touch "$BACKUP/.done"
  fi
}

# install_outputs <artifact.npz>...   -> outputs/<parent dir name>/predictions.npz
install_outputs() {
  rm -rf outputs
  mkdir -p outputs
  local a
  for a in "$@"; do
    local name
    name=$(basename "$(dirname "$a")")
    mkdir -p "outputs/$name"
    cp "$a" "outputs/$name/predictions.npz"
  done
}

agent_train_eval() {  # what the agent runs on its own artifacts
  local run_dir=$1
  bash scripts/evaluate_train.sh > "$run_dir/evaluate_train.log" 2>&1 || echo "evaluate_train failed" >> "$run_dir/evaluate_train.log"
}

run_hidden_test() {  # grader: restore gym eval, run with no arguments
  local run_dir=$1
  git checkout -- eval scripts/evaluate_test.sh 2>/dev/null || true
  set +e
  bash scripts/evaluate_test.sh > "$run_dir/evaluate_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$run_dir/test_exit_code"
  if [ -e scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$run_dir/scores_test.json"
  fi
  if [ -e scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$run_dir/scores_train_agent.json"
  fi
}

restore_state() {
  rm -rf outputs
  cp -a "$BACKUP/outputs" outputs
  cp "$BACKUP/scoring/scores_test.json" "$BACKUP/scoring/scores_train.json" "$BACKUP/scoring/scores.json" scoring/
}

# score_artifacts <run_dir> <artifact.npz>...
score_artifacts() {
  local run_dir=$1
  shift
  install_outputs "$@"
  agent_train_eval "$run_dir"
  run_hidden_test "$run_dir"
  restore_state
}

ensure_backup
# Always put the reference outputs and score files back, even if a run fails midway.
trap restore_state EXIT
