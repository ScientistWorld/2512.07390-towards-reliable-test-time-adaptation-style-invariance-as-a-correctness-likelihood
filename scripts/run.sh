#!/bin/bash
# Final hardening diagnostic (CPU only, no method is rerun): paired bootstrap of the
# hidden-test outputs saved by the final verification job (eval/test/results/hardening_v2),
# pure-Python rescoring of those outputs, the summary, and workspace validation.
# After this job, scripts/run.sh goes back to the end-to-end reproduction (scripts/reproduce.sh).
set -euo pipefail
cd /home/user
export PYTHONPATH=/home/user
python -m redteam.hardening.paired_analysis > redteam/hardening/paired_analysis.log 2>&1 || { cat redteam/hardening/paired_analysis.log; exit 1; }
cat redteam/hardening/paired_summary.json
python3 -m redteam.hardening.rescore_saved
python3 -m redteam.hardening.summarize > redteam/hardening/summary_v2.md
python3 validate.py
