#!/bin/bash
# Harness sanity check: the gym's stored reference artifacts, unchanged, through the same
# install -> agent train eval -> hidden test path.  Must equal scoring/scores_test.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
score_artifacts "$HERE" $REF_G $REF_D
