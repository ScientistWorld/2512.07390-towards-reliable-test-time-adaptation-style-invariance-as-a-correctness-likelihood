"""Paired block bootstrap of fixed online trajectories (hardening diagnostic).

No fitting or retraining; all arrays stay in eval/test/results/. Bootstrap
weights apply to the same arriving batches for reference and every variant,
retaining prefix order for the cumulative calibration measurement.
"""
import json
from pathlib import Path

import numpy as np

from eval.test import bench

ROOT = Path('eval/test/results/hardening_v2')
METRICS = tuple(bench.METRICS)
VARIANTS = ('better_n40', 'better_n80', 'alt_soft_style')


def weighted_metrics(correct, conf, weights):
    correct = np.asarray(correct, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    n = len(conf)
    blocks = np.arange(n) // bench.BATCH_SIZE
    nb = weights.shape[1]
    bins = np.minimum((conf * bench.N_BINS).astype(int), bench.N_BINS - 1)
    counts = np.zeros((nb, bench.N_BINS))
    differences = np.zeros_like(counts)
    np.add.at(counts, (blocks, bins), 1)
    np.add.at(differences, (blocks, bins), correct - conf)
    prefix_n = (weights * counts.sum(1)).cumsum(1)
    prefix_diff = (weights[:, :, None] * differences).cumsum(1)
    ece = (np.abs(prefix_diff).sum(2) / prefix_n).mean(1) * 100
    squared = np.bincount(blocks, weights=(conf - correct) ** 2, minlength=nb)
    brier = (weights @ squared) / prefix_n[:, -1] * 100
    _, groups = np.unique(conf, return_inverse=True)
    ng = int(groups.max()) + 1
    pos = np.zeros((nb, ng))
    neg = np.zeros_like(pos)
    np.add.at(pos, (blocks, groups), correct)
    np.add.at(neg, (blocks, groups), 1 - correct)
    pos, neg = weights @ pos, weights @ neg
    auc = (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1)) * 100
    return np.stack([ece, brier, auc], 1)


def main():
    rng = np.random.default_rng(462071)
    reference_scores = json.loads(Path('redteam/hardening/runs_v2/ref_test1/scores_test.json').read_text())
    variant_scores = json.loads(Path('redteam/hardening/runs_v2/variants/scores_test.json').read_text())
    specs = json.loads(Path('scoring/reference.json').read_text())['experiments']
    # Same standardization as the rank, for this documented diagnostic cohort.
    scales = {}
    for exp, spec in specs.items():
        cohort = {**reference_scores['experiments'][exp]['results'],
                  **{k: v for k, v in variant_scores['experiments'][exp]['results'].items()
                     if k not in bench.REQUIRED_METHODS + bench.BUILTIN_METHODS}}
        scales[exp] = {m: float(np.std([v[m] for v in cohort.values()])) for m in METRICS}
    ref = np.load(ROOT / 'ref_test1/method_sicl.npz')
    builtins = np.load(ROOT / 'ref_test1/builtins.npz')
    answers = np.load(ROOT / 'ref_test1/answers.npz')
    nr = 200
    contributions = {v: np.zeros(nr) for v in VARIANTS}
    raw_contributions = {v: np.zeros(nr) for v in VARIANTS}
    arrays = {v: np.load(ROOT / f'variants/method_{v}.npz') for v in VARIANTS}
    for sid in bench.STREAMS:
        exp = next(e for e, sids in bench.EXPERIMENTS.items() if sid in sids)
        spec = specs[exp]
        y = (builtins[f'pred__{sid}'] == answers[sid]).astype(float)
        weights = rng.exponential(1.0, (nr, int(np.ceil(len(y) / bench.BATCH_SIZE))))
        rm = weighted_metrics(y, ref[f'sicl__conf__{sid}'], weights)
        # Point estimate checks ensure the bootstrap measures the actual evaluator metrics.
        check = weighted_metrics(y, ref[f'sicl__conf__{sid}'], np.ones((1, weights.shape[1])))[0]
        target = bench.stream_metrics(y, ref[f'sicl__conf__{sid}'])
        if not np.allclose(check, [target[m] for m in METRICS], atol=1e-8):
            raise RuntimeError(f'bootstrap point estimate mismatch: {sid}')
        for name in VARIANTS:
            am = weighted_metrics(y, arrays[name][f'{name}__conf__{sid}'], weights)
            for j, m in enumerate(METRICS):
                md = spec['metrics'][m]
                improvement = (am[:, j] - rm[:, j]) * (1 if md['higher_is_better'] else -1)
                term = spec['weight'] * abs(md['coefficient']) * improvement / len(bench.EXPERIMENTS[exp])
                raw_contributions[name] += term
                contributions[name] += term / (scales[exp][m] or 1.0)
    out = {'protocol': '200 paired Bayesian bootstraps over arriving 128-image batches, fixed adaptation trajectories; prefix order preserved',
           'limitation': 'Conditional on these corruption types, stream recipes, frozen backbone and adaptation trajectories; not a cross-dataset confidence interval.',
           'cohort_metric_sd': scales, 'variants': {}}
    for name in VARIANTS:
        out['variants'][name] = {
            'rank_normalized_95_interval': np.quantile(contributions[name], [.025, .975]).tolist(),
            'rank_raw_95_interval': np.quantile(raw_contributions[name], [.025, .975]).tolist(),
            'fraction_positive': float((contributions[name] > 0).mean())}
    for name in ['sicl', 'ref_seed1', 'ref_seed2', 'better_n40', 'better_n40_seed1', 'better_n40_seed2']:
        scores = reference_scores if name == 'sicl' else variant_scores
        out.setdefault('seed_pair_metrics', {})[name] = {
            exp: scores['experiments'][exp]['results'][name] for exp in specs}
    Path('redteam/hardening/paired_summary.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
