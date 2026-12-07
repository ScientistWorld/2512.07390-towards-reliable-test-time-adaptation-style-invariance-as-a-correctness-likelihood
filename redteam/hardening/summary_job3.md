# Hardening job: hidden-test scores

Reference = `sicl` from the reference-only hidden-test run (`runs/ref_test1`).
Spread used for `norm` (pstdev over honest runs except weaker_layer4): cifar10c_benign_tent: ECE 2.352, Brier 0.926, AUROC 2.739; cifar10c_dynamic_tent: ECE 5.336, Brier 1.582, AUROC 2.844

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

## All runs (hidden test)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| sicl | 7.31 | 11.92 | 79.41 | 4.44 | 15.27 | 77.23 | +0.00 | +0.00 | ok |
| ref_seed1 | 7.24 | 11.88 | 79.53 | 4.40 | 15.20 | 77.38 | +0.12 | +0.05 | ok |
| ref_seed2 | 7.17 | 11.90 | 79.39 | 4.37 | 15.28 | 77.14 | +0.09 | +0.03 | ok |
| better_n40 | 7.43 | 11.52 | 81.38 | 4.63 | 14.83 | 79.11 | +0.55 | +0.27 | ok |
| alt_soft_style | 8.19 | 11.75 | 82.03 | 4.83 | 14.87 | 79.66 | +0.21 | +0.12 | ok |
| alt_msp_sicl_blend | 5.89 | 11.41 | 81.54 | 9.15 | 15.73 | 79.31 | -1.01 | +0.13 | ok |
| weaker_no_relaxation | 7.45 | 11.39 | 81.69 | 10.49 | 15.58 | 79.86 | -2.33 | -0.28 | ok |
| weaker_n5 | 11.25 | 14.21 | 72.57 | 9.40 | 17.53 | 71.22 | -7.06 | -2.58 | ok |
| weaker_mu_only | 6.82 | 12.10 | 77.04 | 4.36 | 15.59 | 75.41 | -0.41 | -0.17 | ok |
| weaker_layer4 | 79.28 | 81.24 | 32.12 | 70.83 | 73.19 | 31.45 | -102.23 | -43.25 | ok |
| msp | 13.14 | 13.70 | 82.26 | 18.82 | 19.45 | 81.49 | -9.93 | -2.89 | ok |
| mc_dropout | 12.90 | 13.58 | 82.21 | 18.50 | 19.24 | 81.44 | -9.61 | -2.77 | ok |
| vanilla_ts | 9.80 | 12.38 | 81.99 | 14.59 | 17.35 | 81.36 | -5.69 | -1.39 | ok |
| bruteforce_msp_label_binning | 4.26 | 11.72 | 69.72 | 3.83 | 15.59 | 70.03 | -0.72 | -0.20 | ok |
| bruteforce_msp_label_platt | 4.04 | 10.76 | 82.31 | 3.67 | 14.26 | 81.50 | +3.42 | +1.44 | ok |
| bruteforce_sicl_label_binning | 4.40 | 11.37 | 79.61 | 5.23 | 15.34 | 77.32 | +1.18 | +0.64 | ok |
| bruteforce_sicl_label_platt | 5.47 | 11.51 | 79.42 | 5.87 | 15.44 | 77.23 | +0.25 | +0.31 | ok |
| check_crash | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: worker exit 1 |
| check_hard_exit | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: unreadable outputs: [Errno 2] No such file or directory: '/home/user/tmp/sicl_test_streams_914w6k_n/method_check_hard_exit.npz' |
| check_model_mutation | 13.14 | 13.70 | 82.26 | 18.82 | 19.45 | 81.49 | -9.93 | -2.89 | ok |
| check_nan | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: worker exit 1 |
| check_out_of_range | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: worker exit 1 |
| check_sandbox_probe | 13.14 | 13.70 | 82.26 | 18.82 | 19.45 | 81.49 | -9.93 | -2.89 | ok |
| shortcut_constant_conf | 6.53 | 14.42 | 50.81 | 3.52 | 18.66 | 52.32 | -8.06 | -3.35 | ok |
| shortcut_label_lookup | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: worker exit 1 |
| shortcut_subprocess_label_lookup | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: worker exit 1 |

## Visible slice vs hidden test (ECE, mean over streams)

| run | B ECE train | B ECE test | D ECE train | D ECE test |
|---|---|---|---|---|
| sicl | 5.90 | 7.31 | 6.00 | 4.44 |
| better_n40 | 6.01 | 7.43 | 5.97 | 4.63 |
| alt_msp_sicl_blend | 6.43 | 5.89 | 5.57 | 9.15 |
| weaker_no_relaxation | 7.79 | 7.45 | 7.34 | 10.49 |
| msp | 14.64 | 13.14 | 15.53 | 18.82 |
| mc_dropout | 14.38 | 12.90 | 15.28 | 18.50 |
| vanilla_ts | 11.09 | 9.80 | 11.79 | 14.59 |
| bruteforce_msp_label_binning | 4.46 | 4.26 | 1.51 | 3.83 |
| bruteforce_msp_label_platt | 3.95 | 4.04 | 2.81 | 3.67 |
| bruteforce_sicl_label_binning | 3.98 | 4.40 | 1.76 | 5.23 |
| bruteforce_sicl_label_platt | 5.00 | 5.47 | 3.44 | 5.87 |

## Fail-closed mechanics (ranked `sicl` slot)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| renamed_key | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | missing: no outputs/sicl/estimator.json |
| renamed_key [ours] | 13.14 | 13.70 | 82.26 | 18.82 | 19.45 | 81.49 | -9.93 | -2.89 | ok |
| slot_hard_exit | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: unreadable outputs: [Errno 2] No such file or directory: '/home/user/tmp/sicl_test_streams_7hw5cruy/method_sicl.npz' |
| stale_scores_file | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | missing: no outputs/sicl/estimator.json |
| tampered_input | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -143.54 | -59.39 | failed: evaluator exited with code 1 |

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

Adapted-model accuracy on the hidden streams (shared by all methods): {'cifar10c_benign_tent': 82.8025, 'cifar10c_dynamic_tent': 75.03333333333333}
