#!/bin/bash
# Weaker variant (key idea removed): SICL without the content relaxation term, i.e. confidence = style consistency only, from the reference run's own forward passes.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/common/env.sh
A=$HERE/artifacts
python -m redteam.common.rewrite --mode no_relax --input $REF_G --output $A/gaussian/predictions.npz
python -m redteam.common.rewrite --mode no_relax --input $REF_D --output $A/dynamic/predictions.npz
score_artifacts "$HERE" $A/gaussian/predictions.npz $A/dynamic/predictions.npz
