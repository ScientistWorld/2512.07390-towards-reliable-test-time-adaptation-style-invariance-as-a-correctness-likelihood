#!/bin/bash
# Review reruns, one A100 80GB each, from copies of the final code (data/downloads and eval/test/downloads bound read-only).
cd /home/user; export PYTHONPATH=/home/user CUBLAS_WORKSPACE_CONFIG=:4096:8
# copy 1: stored methods, then the better variant at a new seed and the review probe (copy vprobe_content.py to method/)
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test_a100.json
mkdir -p outputs/v_n40_seed3 outputs/vprobe_content_only
echo '{"entry": "method.sicl:SICLEstimator", "kwargs": {"num_variants": 40, "sensitivity": 64.0, "layer": "layer1", "seed": 3}}' > outputs/v_n40_seed3/estimator.json
echo '{"entry": "method.vprobe_content:ContentOnly", "kwargs": {"num_variants": 20, "sensitivity": 64.0, "layer": "layer1", "seed": 0}}' > outputs/vprobe_content_only/estimator.json
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test_a100.json
# copy 2: the reference from scratch (sensitivity search on the visible slice), then the hidden test
rm -rf outputs/sicl && bash scripts/method.sh && cp outputs/sicl/estimator.json redteam/review/vfresh_estimator.json
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test_a100.json
