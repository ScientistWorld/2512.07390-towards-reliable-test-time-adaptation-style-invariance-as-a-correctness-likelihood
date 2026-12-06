#!/bin/bash
# TEMPORARY (red-team audit): run every redteam/<name>/run.sh, then summarize.
# Restored to the gym's original scripts/run.sh when the audit finishes.
set -uo pipefail
cd /home/user
nvidia-smi -L || true
bash redteam/run_all.sh
