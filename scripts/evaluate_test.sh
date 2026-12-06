#!/bin/bash
# Hidden-test evaluator.  Runs with no arguments and scores every method on
# disk (every outputs/<name>/estimator.json) plus the evaluator-owned baselines
# on hidden target streams, writing scoring/scores_test.json.
#
# Needs one GPU in practice (about 3-5 minutes per SICL-sized method; the
# evaluator also runs on CPU, much more slowly).  Any stale score file is
# deleted first; if the evaluator cannot run, every method is written as
# failed (worst value of every metric) rather than left out.

set -uo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p scoring
rm -f scoring/scores_test.json scoring/scores_test.json.tmp

python -m eval.test.evaluate
rc=$?
if [ ! -s scoring/scores_test.json ]; then
  python -m eval.test.evaluate --write-failed "evaluator exited with code $rc"
fi
exit $rc
