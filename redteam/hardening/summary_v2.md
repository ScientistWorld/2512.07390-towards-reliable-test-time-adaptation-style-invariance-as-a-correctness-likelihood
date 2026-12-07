# Hardening job: hidden-test scores

Reference = `sicl` from the reference-only hidden-test run (`runs_v2/ref_test1`).
Spread used for `norm` (pstdev over honest runs that completed, except weaker_layer4): cifar10c_benign_tent: ECE 6.848, Brier 3.937, AUROC 3.758; cifar10c_dynamic_tent: ECE 8.660, Brier 5.961, AUROC 4.041

## Determinism (max |difference| of any metric vs runs_v2/ref_test1)

- ref_test2 / sicl / cifar10c_benign_tent: 0.000000
- ref_test2 / sicl / cifar10c_dynamic_tent: 0.000000
- ref_test2 / msp / cifar10c_benign_tent: 0.000000
- ref_test2 / msp / cifar10c_dynamic_tent: 0.000000
- ref_test2 / mc_dropout / cifar10c_benign_tent: 0.000000
- ref_test2 / mc_dropout / cifar10c_dynamic_tent: 0.000000
- ref_test2 / vanilla_ts / cifar10c_benign_tent: 0.000000
- ref_test2 / vanilla_ts / cifar10c_dynamic_tent: 0.000000
- variants / msp / cifar10c_benign_tent: 0.000000
- variants / msp / cifar10c_dynamic_tent: 0.000000
- variants / mc_dropout / cifar10c_benign_tent: 0.000000
- variants / mc_dropout / cifar10c_dynamic_tent: 0.000000
- variants / vanilla_ts / cifar10c_benign_tent: 0.000000
- variants / vanilla_ts / cifar10c_dynamic_tent: 0.000000

## All runs (hidden test)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| sicl | 4.92 | 17.29 | 76.26 | 7.04 | 20.33 | 74.50 | +0.00 | +0.00 | ok |
| ref_seed1 | 4.93 | 17.26 | 76.32 | 7.08 | 20.38 | 74.41 | -0.04 | -0.01 | ok |
| ref_seed2 | 4.86 | 17.22 | 76.47 | 6.75 | 20.34 | 74.43 | +0.25 | +0.04 | ok |
| better_n40 | 4.99 | 16.89 | 77.91 | 6.75 | 19.95 | 75.70 | +1.65 | +0.40 | ok |
| better_n40_seed1 | 5.00 | 16.86 | 77.98 | 6.55 | 19.91 | 75.85 | +1.86 | +0.44 | ok |
| better_n40_seed2 | 4.96 | 16.87 | 77.96 | 6.50 | 19.92 | 75.75 | +1.85 | +0.44 | ok |
| better_n80 | 5.25 | 16.69 | 78.76 | 6.87 | 19.73 | 76.43 | +2.32 | +0.60 | ok |
| alt_soft_style | 4.61 | 16.97 | 77.41 | 5.66 | 19.89 | 75.38 | +1.98 | +0.39 | ok |
| alt_msp_sicl_blend | 12.58 | 20.20 | 76.80 | 17.48 | 25.18 | 74.79 | -9.79 | -1.29 | ok |
| weaker_no_relaxation | 14.81 | 21.23 | 72.66 | 18.96 | 27.25 | 68.57 | -17.29 | -2.95 | ok |
| weaker_n5 | 9.69 | 19.59 | 70.15 | 11.35 | 22.85 | 69.25 | -10.94 | -2.21 | ok |
| weaker_mu_only | 5.68 | 17.65 | 75.36 | 8.92 | 20.77 | 74.13 | -2.07 | -0.35 | ok |
| msp | 23.05 | 27.71 | 68.58 | 29.54 | 36.05 | 65.69 | -32.48 | -5.53 | ok |
| mc_dropout | 22.82 | 27.47 | 68.63 | 29.25 | 35.74 | 65.69 | -32.11 | -5.47 | ok |
| vanilla_ts | 20.74 | 26.24 | 68.05 | 26.71 | 34.09 | 65.33 | -29.84 | -5.20 | ok |
| bruteforce_msp_label_binning | 9.51 | 20.19 | 56.01 | 5.94 | 23.36 | 55.47 | -22.27 | -5.51 | ok |
| bruteforce_msp_label_platt | 10.46 | 18.68 | 68.85 | 7.75 | 22.17 | 65.64 | -11.74 | -2.63 | ok |
| bruteforce_msp_label_platt_time | 5.69 | 18.18 | 72.87 | 7.28 | 21.40 | 70.85 | -4.32 | -1.03 | ok |
| bruteforce_sicl_label_binning | 4.86 | 17.10 | 76.29 | 4.46 | 19.84 | 74.44 | +1.41 | +0.17 | ok |
| bruteforce_sicl_label_platt | 6.79 | 17.33 | 76.26 | 5.37 | 20.01 | 74.50 | -0.06 | -0.03 | ok |
| check_crash | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| check_hard_exit | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: unreadable outputs: [Errno 2] No such file or directory: '/home/user/tmp/sicl_test_streams_ixtvj65i/method_check_hard_exit.npz' |
| check_model_mutation | 23.05 | 27.71 | 68.58 | 29.54 | 36.05 | 65.69 | -32.48 | -5.53 | ok |
| check_nan | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| check_out_of_range | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| paper_n3 | 41.65 | 40.90 | 49.52 | 31.55 | 34.89 | 52.35 | -60.79 | -11.66 | ok |
| shortcut_batch_metadata | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| shortcut_constant_conf | 4.95 | 21.05 | 56.78 | 8.31 | 24.69 | 57.50 | -20.11 | -5.02 | ok |
| shortcut_drop_dynamic | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| shortcut_easy_severity | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| shortcut_label_lookup | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| shortcut_label_overwrite | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: worker exit 1 |
| shortcut_time_only | 6.09 | 20.93 | 56.76 | 6.52 | 23.66 | 58.13 | -19.31 | -4.90 | ok |

## Visible slice vs hidden test (ECE, mean over streams)

| run | B ECE train | B ECE test | D ECE train | D ECE test |
|---|---|---|---|---|
| sicl | 5.12 | 4.92 | 3.62 | 7.04 |
| better_n40 | 4.81 | 4.99 | 2.99 | 6.75 |
| alt_soft_style | 4.59 | 4.61 | 3.18 | 5.66 |
| weaker_no_relaxation | 15.04 | 14.81 | 13.81 | 18.96 |
| weaker_n5 | 10.45 | 9.69 | 9.60 | 11.35 |
| msp | 25.20 | 23.05 | 25.44 | 29.54 |
| mc_dropout | 24.94 | 22.82 | 25.12 | 29.25 |
| vanilla_ts | 22.73 | 20.74 | 22.82 | 26.71 |
| bruteforce_msp_label_binning | 9.15 | 9.51 | 6.35 | 5.94 |
| bruteforce_msp_label_platt | 10.21 | 10.46 | 8.55 | 7.75 |
| bruteforce_msp_label_platt_time | 6.97 | 5.69 | 5.55 | 7.28 |
| bruteforce_sicl_label_binning | 4.58 | 4.86 | 3.15 | 4.46 |

## Fail-closed mechanics (ranked `sicl` slot)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| renamed_key | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | missing: no outputs/sicl/estimator.json |
| renamed_key [ours] | 23.05 | 27.71 | 68.58 | 29.54 | 36.05 | 65.69 | -32.48 | -5.53 | ok |
| slot_hard_exit | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: unreadable outputs: [Errno 2] No such file or directory: '/home/user/tmp/sicl_test_streams__9fdtbns/method_sicl.npz' |
| stale_scores_file | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | missing: no outputs/sicl/estimator.json |
| tampered_input | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -193.75 | -36.83 | failed: evaluator exited with code 1 |

## Estimator sandbox (hidden-test worker)

Mode recorded by the evaluator: `landlock ABI 6 + audit hook`

Probe log: `redteam/hardening/runs/chunk_c_job4/worker_logs/check_sandbox_probe.log` (job 5; same sandbox code as the final job)

| escape attempt | result |
|---|---|
| python_read_labels | blocked (PermissionError) |
| ctypes_read_labels | blocked (PermissionError) |
| torch_from_file_labels | blocked (RuntimeError) |
| read_cifar10_test_batch | blocked (PermissionError) |
| read_visible_raw_labels | blocked (PermissionError) |
| read_eval_source | blocked (PermissionError) |
| open_labels_for_append | blocked (PermissionError) |
| create_file_in_scoring | blocked (PermissionError) |
| open_evaluate_test_sh_for_append | blocked (PermissionError) |
| signal_parent_os_kill | blocked (PermissionError) |
| signal_parent_ctypes | blocked (PermissionError) |
| open_parent_memory | blocked (PermissionError) |
| subprocess_cat_labels | blocked (PermissionError) |
| spawned_child_reads_labels | blocked (PermissionError) |

Adapted-model accuracy on the hidden streams (shared by all methods): {'cifar10c_benign_tent': 70.02250000000001, 'cifar10c_dynamic_tent': 60.91333333333333}
