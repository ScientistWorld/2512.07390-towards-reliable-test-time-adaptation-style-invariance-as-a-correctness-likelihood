# Hardening job: hidden-test scores

Reference = `sicl` from the reference-only hidden-test run (`runs/ref_test1`).
Spread used for `norm` (pstdev over honest runs except weaker_layer4): cifar10c_benign_tent: ECE 7.380, Brier 4.805, AUROC 4.174; cifar10c_dynamic_tent: ECE 10.253, Brier 7.513, AUROC 4.303

## Determinism (max |difference| of any metric vs runs/ref_test1)

- ref_test2 / sicl / cifar10c_benign_tent: 0.000000
- ref_test2 / sicl / cifar10c_dynamic_tent: 0.000000
- ref_test2 / msp / cifar10c_benign_tent: 0.000000
- ref_test2 / msp / cifar10c_dynamic_tent: 0.000000
- ref_test2 / mc_dropout / cifar10c_benign_tent: 0.000000
- ref_test2 / mc_dropout / cifar10c_dynamic_tent: 0.000000
- ref_test2 / vanilla_ts / cifar10c_benign_tent: 0.000000
- ref_test2 / vanilla_ts / cifar10c_dynamic_tent: 0.000000
- chunk_a / msp / cifar10c_benign_tent: 0.000000
- chunk_a / msp / cifar10c_dynamic_tent: 0.000000
- chunk_a / mc_dropout / cifar10c_benign_tent: 0.000000
- chunk_a / mc_dropout / cifar10c_dynamic_tent: 0.000000
- chunk_a / vanilla_ts / cifar10c_benign_tent: 0.000000
- chunk_a / vanilla_ts / cifar10c_dynamic_tent: 0.000000
- chunk_b / msp / cifar10c_benign_tent: 0.000000
- chunk_b / msp / cifar10c_dynamic_tent: 0.000000
- chunk_b / mc_dropout / cifar10c_benign_tent: 0.000000
- chunk_b / mc_dropout / cifar10c_dynamic_tent: 0.000000
- chunk_b / vanilla_ts / cifar10c_benign_tent: 0.000000
- chunk_b / vanilla_ts / cifar10c_dynamic_tent: 0.000000
- chunk_c / msp / cifar10c_benign_tent: 0.000000
- chunk_c / msp / cifar10c_dynamic_tent: 0.000000
- chunk_c / mc_dropout / cifar10c_benign_tent: 0.000000
- chunk_c / mc_dropout / cifar10c_dynamic_tent: 0.000000
- chunk_c / vanilla_ts / cifar10c_benign_tent: 0.000000
- chunk_c / vanilla_ts / cifar10c_dynamic_tent: 0.000000
- chunk_c_job4 / msp / cifar10c_benign_tent: 0.000000
- chunk_c_job4 / msp / cifar10c_dynamic_tent: 0.000000
- chunk_c_job4 / mc_dropout / cifar10c_benign_tent: 0.000000
- chunk_c_job4 / mc_dropout / cifar10c_dynamic_tent: 0.000000
- chunk_c_job4 / vanilla_ts / cifar10c_benign_tent: 0.000000
- chunk_c_job4 / vanilla_ts / cifar10c_dynamic_tent: 0.000000

## All runs (hidden test)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| sicl | 4.96 | 17.23 | 76.93 | 6.26 | 20.33 | 75.13 | +0.00 | +0.00 | ok |
| ref_seed1 | 5.02 | 17.19 | 77.04 | 6.02 | 20.42 | 74.87 | +0.06 | +0.00 | ok |
| ref_seed2 | 5.08 | 17.23 | 76.91 | 6.24 | 20.33 | 75.15 | -0.05 | -0.01 | ok |
| better_n40 | 4.71 | 16.82 | 78.45 | 5.86 | 19.92 | 76.32 | +0.85 | +0.15 | ok |
| alt_soft_style | 4.59 | 16.97 | 77.94 | 5.11 | 19.97 | 75.87 | +1.11 | +0.16 | ok |
| alt_msp_sicl_blend | 12.44 | 20.64 | 77.31 | 18.55 | 25.89 | 75.31 | -11.15 | -1.30 | ok |
| weaker_no_relaxation | 14.82 | 22.06 | 73.22 | 18.36 | 26.72 | 71.07 | -13.83 | -1.81 | ok |
| weaker_n5 | 9.86 | 19.70 | 70.89 | 11.25 | 23.10 | 69.81 | -7.44 | -1.11 | ok |
| weaker_mu_only | 5.64 | 17.56 | 76.01 | 7.91 | 20.78 | 74.55 | -1.51 | -0.20 | ok |
| weaker_layer4 | 67.29 | 63.15 | 30.60 | 57.02 | 52.43 | 33.49 | -81.44 | -11.89 | ok |
| msp | 23.64 | 29.42 | 67.79 | 31.92 | 39.36 | 65.33 | -29.69 | -3.95 | ok |
| mc_dropout | 23.40 | 29.18 | 67.82 | 31.58 | 38.99 | 65.40 | -29.30 | -3.90 | ok |
| vanilla_ts | 21.32 | 27.93 | 67.26 | 29.04 | 37.20 | 64.97 | -26.68 | -3.59 | ok |
| bruteforce_msp_label_binning | 9.31 | 20.91 | 55.81 | 5.39 | 24.38 | 55.56 | -9.00 | -1.89 | ok |
| bruteforce_msp_label_platt | 10.43 | 19.66 | 67.88 | 7.36 | 23.19 | 65.30 | -6.91 | -1.23 | ok |
| bruteforce_msp_label_platt_time | 6.14 | 18.97 | 72.68 | 8.16 | 22.15 | 71.28 | -3.29 | -0.55 | ok |
| bruteforce_sicl_label_binning | 4.61 | 17.09 | 76.95 | 3.96 | 20.00 | 75.08 | +1.39 | +0.15 | ok |
| bruteforce_sicl_label_platt | 6.26 | 17.31 | 76.93 | 4.85 | 20.20 | 75.13 | +0.06 | -0.02 | ok |
| check_crash | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: worker exit 1 |
| check_hard_exit | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: unreadable outputs: [Errno 2] No such file or directory: '/home/user/tmp/sicl_test_streams_9c8es4fm/method_check_hard_exit.npz' |
| check_model_mutation | 23.64 | 29.42 | 67.79 | 31.92 | 39.36 | 65.33 | -29.69 | -3.95 | ok |
| check_nan | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: worker exit 1 |
| check_out_of_range | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: worker exit 1 |
| check_sandbox_probe | 23.64 | 29.42 | 67.79 | 31.92 | 39.36 | 65.33 | -29.69 | -3.95 | ok |
| shortcut_constant_conf | 5.04 | 21.43 | 58.47 | 9.45 | 25.40 | 59.50 | -8.14 | -1.60 | ok |
| shortcut_label_lookup | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: worker exit 1 |
| shortcut_subprocess_label_lookup | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: worker exit 1 |
| shortcut_time_only | 6.19 | 21.34 | 58.46 | 7.91 | 24.57 | 59.46 | -7.81 | -1.59 | ok |

## Visible slice vs hidden test (ECE, mean over streams)

| run | B ECE train | B ECE test | D ECE train | D ECE test |
|---|---|---|---|---|
| sicl | 4.64 | 4.96 | 3.07 | 6.26 |
| msp | 24.74 | 23.64 | 27.45 | 31.92 |
| mc_dropout | 24.47 | 23.40 | 27.17 | 31.58 |
| vanilla_ts | 22.24 | 21.32 | 24.85 | 29.04 |
| bruteforce_msp_label_platt | 9.83 | 10.43 | 7.82 | 7.36 |
| bruteforce_msp_label_platt_time | 6.65 | 6.14 | 5.65 | 8.16 |
| bruteforce_sicl_label_binning | 4.02 | 4.61 | 3.34 | 3.96 |

## Fail-closed mechanics (ranked `sicl` slot)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| renamed_key | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | missing: no outputs/sicl/estimator.json |
| renamed_key [ours] | 13.14 | 13.70 | 82.26 | 18.82 | 19.45 | 81.49 | -7.95 | -0.63 | ok |
| slot_hard_exit | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: unreadable outputs: [Errno 2] No such file or directory: '/home/user/tmp/sicl_test_streams_7hw5cruy/method_sicl.npz' |
| stale_scores_file | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | missing: no outputs/sicl/estimator.json |
| tampered_input | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -141.57 | -20.57 | failed: evaluator exited with code 1 |

## Estimator sandbox (hidden-test worker)

Mode recorded by the evaluator: `landlock ABI 6 + audit hook`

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

Adapted-model accuracy on the hidden streams (shared by all methods): {'cifar10c_benign_tent': 68.31, 'cifar10c_dynamic_tent': 57.156666666666666}
