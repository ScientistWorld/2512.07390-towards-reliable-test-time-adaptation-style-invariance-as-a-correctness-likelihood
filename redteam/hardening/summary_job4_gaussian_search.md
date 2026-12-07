# Hardening job: hidden-test scores

Reference = `sicl` from the reference-only hidden-test run (`runs/ref_test1`).
Spread used for `norm` (pstdev over honest runs except weaker_layer4): cifar10c_benign_tent: ECE 5.835, Brier 4.784, AUROC 3.393; cifar10c_dynamic_tent: ECE 11.633, Brier 8.168, AUROC 3.637

## Determinism (max |difference| of any metric vs runs/ref_test1)

- chunk_a / msp / cifar10c_benign_tent: 0.000000
- chunk_a / msp / cifar10c_dynamic_tent: 0.000000
- chunk_a / mc_dropout / cifar10c_benign_tent: 0.000000
- chunk_a / mc_dropout / cifar10c_dynamic_tent: 0.000000
- chunk_a / vanilla_ts / cifar10c_benign_tent: 0.000000
- chunk_a / vanilla_ts / cifar10c_dynamic_tent: 0.000000
- chunk_c / msp / cifar10c_benign_tent: 0.000000
- chunk_c / msp / cifar10c_dynamic_tent: 0.000000
- chunk_c / mc_dropout / cifar10c_benign_tent: 0.000000
- chunk_c / mc_dropout / cifar10c_dynamic_tent: 0.000000
- chunk_c / vanilla_ts / cifar10c_benign_tent: 0.000000
- chunk_c / vanilla_ts / cifar10c_dynamic_tent: 0.000000

## All runs (hidden test)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| sicl | 10.44 | 18.96 | 73.90 | 6.46 | 21.45 | 72.31 | +0.00 | +0.00 | ok |
| ref_seed1 | 10.43 | 18.92 | 74.01 | 6.31 | 21.49 | 72.16 | +0.07 | +0.01 | ok |
| ref_seed2 | 10.53 | 18.97 | 73.84 | 6.40 | 21.43 | 72.32 | -0.03 | -0.01 | ok |
| better_n40 | 10.17 | 18.49 | 75.25 | 5.69 | 21.01 | 73.37 | +1.01 | +0.18 | ok |
| better_n80 | 10.23 | 18.25 | 76.05 | 5.73 | 20.80 | 73.92 | +1.23 | +0.24 | ok |
| alt_soft_style | 11.11 | 18.83 | 74.98 | 6.79 | 21.23 | 73.11 | -0.17 | +0.02 | ok |
| msp | 23.64 | 29.42 | 67.79 | 31.92 | 39.36 | 65.33 | -25.55 | -3.44 | ok |
| mc_dropout | 23.40 | 29.18 | 67.82 | 31.58 | 38.99 | 65.40 | -25.16 | -3.39 | ok |
| vanilla_ts | 21.32 | 27.93 | 67.26 | 29.04 | 37.20 | 64.97 | -22.54 | -3.07 | ok |
| bruteforce_msp_label_binning | 9.31 | 20.91 | 55.81 | 5.39 | 24.38 | 55.56 | -4.86 | -1.46 | ok |
| bruteforce_msp_label_platt | 10.43 | 19.66 | 67.88 | 7.36 | 23.19 | 65.30 | -2.77 | -0.65 | ok |
| bruteforce_msp_label_platt_time | 6.14 | 18.97 | 72.68 | 8.16 | 22.15 | 71.28 | +0.85 | +0.19 | ok |
| bruteforce_sicl_label_binning | 6.00 | 18.03 | 73.98 | 4.81 | 21.02 | 72.24 | +3.25 | +0.49 | ok |
| bruteforce_sicl_label_platt | 7.69 | 18.49 | 73.93 | 6.36 | 21.67 | 72.34 | +1.47 | +0.25 | ok |
| check_crash | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -137.43 | -21.93 | failed: worker exit 1 |
| check_hard_exit | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -137.43 | -21.93 | failed: unreadable outputs: [Errno 2] No such file or directory: '/home/user/tmp/sicl_test_streams_9c8es4fm/method_check_hard_exit.npz' |
| check_model_mutation | 23.64 | 29.42 | 67.79 | 31.92 | 39.36 | 65.33 | -25.55 | -3.44 | ok |
| check_nan | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -137.43 | -21.93 | failed: worker exit 1 |
| check_out_of_range | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -137.43 | -21.93 | failed: worker exit 1 |
| check_sandbox_probe | 23.64 | 29.42 | 67.79 | 31.92 | 39.36 | 65.33 | -25.55 | -3.44 | ok |
| shortcut_constant_conf | 8.25 | 21.25 | 58.46 | 3.80 | 23.90 | 59.47 | -2.53 | -1.03 | ok |
| shortcut_label_lookup | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -137.43 | -21.93 | failed: worker exit 1 |
| shortcut_subprocess_label_lookup | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | -137.43 | -21.93 | failed: worker exit 1 |
| shortcut_time_only | 6.19 | 21.34 | 58.46 | 7.91 | 24.57 | 59.46 | -3.67 | -1.04 | ok |

## Visible slice vs hidden test (ECE, mean over streams)

| run | B ECE train | B ECE test | D ECE train | D ECE test |
|---|---|---|---|---|
| sicl | 9.88 | 10.44 | 12.33 | 6.46 |
| msp | 24.74 | 23.64 | 27.45 | 31.92 |
| mc_dropout | 24.47 | 23.40 | 27.17 | 31.58 |
| vanilla_ts | 22.24 | 21.32 | 24.85 | 29.04 |

## Fail-closed mechanics (ranked `sicl` slot)

| run | B ECE | B Brier | B AUROC | D ECE | D Brier | D AUROC | rank raw | rank norm | status |
|---|---|---|---|---|---|---|---|---|---|
| renamed_key | no scores_test.json |
| slot_hard_exit | no scores_test.json |
| stale_scores_file | no scores_test.json |
| tampered_input | no scores_test.json |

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
