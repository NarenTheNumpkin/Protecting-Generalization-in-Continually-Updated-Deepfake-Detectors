"""Summarize the archived IEEE Access R1 runs and perform the registered seed tests."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import ttest_rel
from sklearn.metrics import roc_auc_score, roc_curve

from reweight_audit import holm
from run_colab_queue import EWC_MODES, EWC_WEIGHTS, GPL_RATES, J4_TARGET_DEV_GAIN, ewc_penalty_ratio

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(5)
METHODS = ('seq', 'lwf_l2', 'ga_l3', 'ga_lwf')
FAMILIES = ('WDF_aligned', 'DFF_inpainting', 'DFF_insight', 'DFF_text2img')


def read(path):
    return json.loads(path.read_text())


def stream_result(path, role, seed):
    result = read(path / 'results.json')
    args = result['args']
    stream = args['stream'].split(',')
    if args['eval_role'] != role or args['seed'] != seed:
        raise ValueError(f'{path}: expected {role} role and seed {seed}')
    if [stage['after'] for stage in result['stages']] != stream:
        raise ValueError(f'{path}: incomplete stream')
    return result


def panel_metrics(panel, predictions):
    result = {}
    for family in FAMILIES:
        pred = predictions[family]
        y, p = pred['label'], pred['p_fake']
        auc = float(roc_auc_score(y, p))
        if not np.isclose(auc, panel[family]['auroc'], atol=1e-9, rtol=0):
            raise ValueError(f'{family}: prediction AUROC differs from the run summary')
        result[family] = 100 * auc
        fpr, tpr, _ = roc_curve(y, p)
        for point in (1, 5):
            result[f'{family}_TPR@{point}%FPR'] = 100 * float(np.interp(point / 100, fpr, tpr))
    result['WDF'] = result['WDF_aligned']
    result['DFF'] = mean(result[family] for family in FAMILIES[1:])
    result['U'] = mean((result['WDF'], result['DFF']))
    if not np.isclose(result['U'], 100 * panel['U']['auroc'], atol=1e-7, rtol=0):
        raise ValueError('Panel U differs from the run summary')
    return result


def stream_metrics(result):
    stages = [stage['dev'] for stage in result['stages']]
    stream = [stage['after'].split('#')[0] for stage in result['stages']]
    tasks = list(dict.fromkeys(stream))
    final = stages[-1]
    metrics = {f'{task}_AUROC': 100 * final[task]['auroc'] for task in tasks}
    metrics['AA'] = mean(metrics.values())
    metrics['FF_acc'] = 100 * final['FF']['acc@0.5']
    metrics['gain'] = 100 * mean(
        stages[i][task]['auroc'] - stages[i - 1][task]['auroc']
        for i, task in enumerate(stream[1:], start=1)
    )
    if all(task in stage for stage in stages for task in tasks):
        metrics['AF'] = 100 * mean(
            max(stage[task]['auroc'] for stage in stages[stream.index(task):-1]) - final[task]['auroc']
            for task in tasks if stream.index(task) < len(stream) - 1
        )
    if stream[-1].startswith('DF40_'):
        hard = stream[-1]
        for name, stage in (('base', stages[0]), ('pre', stages[-2]), ('post', final)):
            metrics[f'hard_{name}_AUROC'] = 100 * stage[hard]['auroc']
            metrics[f'hard_{name}_TPR@0.5'] = 100 * stage[hard]['fake_tpr@0.5']
        metrics['hard_gain'] = metrics['hard_post_AUROC'] - metrics['hard_pre_AUROC']
    return metrics


def test_run(path, seed, *, paired=False, crop_mode='mask'):
    run = stream_result(path, 'test', seed)
    args = run['args']
    if args.get('paired', False) != paired or args.get('crop_mode', 'mask') != crop_mode:
        raise ValueError(f'{path}: unexpected sampling or crop protocol')
    return stream_metrics(run) | panel_metrics(run['panel'], read(path / 'panel_preds.json'))


def summarize(rows):
    columns = {key: [row[key] for row in rows] for key in rows[0]}
    return {key: {'mean': mean(values), 'sd': stdev(values), 'seeds': values} for key, values in columns.items()}


def one_sided(a, b):
    differences = [left - right for left, right in zip(a, b, strict=True)]
    if stdev(differences) == 0:
        raise ValueError('Paired t-test requires nonzero SD of paired differences')
    return {'delta': float(mean(differences)), 'wins': sum(int(d > 0) for d in differences),
            'p': float(ttest_rel(a, b, alternative='greater').pvalue)}


def adjust(tests):
    for name, corrected in holm({name: result['p'] for name, result in tests.items()}).items():
        tests[name]['p_holm'] = corrected
    return tests


def p1(runs):
    screening = read(runs / 'r1_p1_screen/df40_screening.json')
    hard = screening['selected'][0]
    return {
        'screening': screening,
        **{
            setting: {method: summarize([
                test_run(runs / f'r1_p1_{setting}_{hard}/{method}_seed{seed}', seed)
                for seed in SEEDS
            ]) for method in METHODS}
            for setting in ('standalone', 'stream')
        },
    }


def p2(runs, j3):
    ewc_dev = {}
    for mode in EWC_MODES:
        for weight in EWC_WEIGHTS:
            name = f'ewc_{mode}_l{weight}'
            run = stream_result(runs / 'r1_p2_ewc_dev' / name, 'dev', 0)
            ewc_dev[name] = {
                'gain': stream_metrics(run)['gain'], 'ewc_ratio': ewc_penalty_ratio(run),
                'mode': mode, 'weight': float(weight),
            }
    gpl_dev = {}
    for rate in GPL_RATES:
        run = stream_result(runs / 'r1_p2_gpl_dev' / f'gpl_lr{rate}', 'dev', 0)
        gpl_dev[float(rate)] = stream_metrics(run)['gain']
    active = [
        (abs(row['gain'] - J4_TARGET_DEV_GAIN), row['gain'], row['ewc_ratio'], row['mode'], str(row['weight']))
        for row in ewc_dev.values() if row['ewc_ratio'] >= 0.01
    ]
    if not active:
        raise ValueError('No EWC dev candidate met the minimum active penalty ratio')
    _, gain, ratio, mode, weight = min(active)
    rate = min(gpl_dev, key=lambda rate: (abs(gpl_dev[rate] - J4_TARGET_DEV_GAIN), gpl_dev[rate], str(rate)))
    selected = {'ewc': {'mode': mode, 'weight': float(weight), 'gain': gain, 'ewc_ratio': ratio},
                'gpl': {'rate': rate, 'gain': gpl_dev[rate]}}
    test = {}
    for method, name in (('ewc', f'ewc_{mode}_l{weight}'), ('gpl', f'gpl_lr{rate}')):
        test[method] = summarize([
            test_run(runs / f'r1_p2_{method}_test/{name}_seed{seed}', seed) for seed in SEEDS
        ])
    tests = adjust({name: one_sided(j3('realkd_lwf', 'U'), summary['U']['seeds']) for name, summary in test.items()})
    return {'ewc_dev': ewc_dev, 'gpl_dev': gpl_dev, 'selected': selected, 'test': test, 'tests': tests}


def p3(runs, j3, j4):
    wise_dir = runs / 'r1_p3_wiseft'
    dev = read(wise_dir / 'seq_seed0_dev.json')['alphas']
    alpha = min(dev, key=lambda a: abs(dev[a]['gain'] - J4_TARGET_DEV_GAIN))
    final = []
    pareto = {}
    for seed in SEEDS:
        path = wise_dir / f'seq_seed{seed}_test.json'
        entries = read(path)['alphas']
        for a in entries if seed == 0 else (alpha,):
            entry = entries[a]
            predictions = read(path.with_suffix(f'.alpha{a}.panel_preds.json'))
            row = {key: entry[key] for key in ('gain', 'AA', 'AF', 'FF_acc')}
            row.update(panel_metrics(entry['panel'], predictions))
            if seed == 0:
                pareto[a] = row
            if a == alpha:
                final.append(row)
    wise = summarize(final)
    tests = adjust({metric: one_sided(j3('realkd_lwf', metric), wise[metric]['seeds']) for metric in ('U', 'AA')})
    ga3_tests = adjust({metric: one_sided(j4['realkd'][metric], wise[metric]['seeds']) for metric in ('U', 'AA')})
    repl = {setting: test_run(runs / f'r1_p3_ga3_repl/ga_l3_{setting}_seed0', 0)
            for setting in ('S2', 'S3', 'PE', 'long9')}
    return {'alpha': alpha, 'dev_gain': {a: row['gain'] for a, row in dev.items()},
            'wise_ft': wise, 'ga_lwf_tests': tests, 'ga_l3_secondary_tests': ga3_tests,
            'seed0_curve': pareto, 'ga_l3_replications': repl}


def p4(runs, j3):
    controls = {
        method: summarize([test_run(runs / f'r1_p4_controls/{method}_seed{seed}', seed) for seed in SEEDS])
        for method in ('randkd', 'fakekd')
    }
    ga = j3('realkd', 'U')
    # Use method names because R1 and J1 reverse M1 and M2 in their text.
    tests = adjust({
        'GA > random-subset KD': one_sided(ga, controls['randkd']['U']['seeds']),
        'GA > fake-only KD': one_sided(ga, controls['fakekd']['U']['seeds']),
        'GA > symmetric KD': one_sided(ga, j3('featkd', 'U')),
    })
    return {'controls': controls, 'tests': tests}


def panel_score_shifts(base, updated):
    """Describe empirical score-shift tails without treating them as population bounds."""
    def by_unit(pred):
        rows = {
            '/'.join(Path(path).parts[-3:]): (label, probability)
            for path, label, probability in zip(pred['video'], pred['label'], pred['p_fake'], strict=True)
        }
        if len(rows) != len(pred['video']):
            raise ValueError('Duplicate panel unit')
        return rows

    def log_odds(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p) - np.log1p(-p)

    result = {}
    for family in FAMILIES:
        before, after = by_unit(base[family]), by_unit(updated[family])
        if before.keys() != after.keys():
            raise ValueError(f'{family}: panel units differ between checkpoints')
        y, p0 = np.asarray(list(before.values())).T
        y1, p1 = np.asarray([after[unit] for unit in before]).T
        if not np.array_equal(y, y1):
            raise ValueError(f'{family}: panel labels differ between checkpoints')
        change = log_odds(p1) - log_odds(p0)
        tails = {'genuine_absolute': np.abs(change[y == 0]),
                 'fake_downward': np.maximum(0, -change[y == 1])}
        result[family] = {
            name: {'n': len(values), 'q95': float(np.quantile(values, 0.95)),
                   'q99': float(np.quantile(values, 0.99)), 'max': float(np.max(values))}
            for name, values in tails.items()
        }
    return result


def p5(runs, j3, j4):
    by_setting = {}
    tests = {}
    pairing = {}
    base = read(runs / 'r1_p3_wiseft/seq_seed0_test.alpha0.00.panel_preds.json')
    shifts = {}
    for setting in ('paired', 'largest'):
        pair = setting == 'paired'
        summaries = {
            method: summarize([
                test_run(runs / f'r1_p5_{setting}/{method}_{setting}_seed{seed}', seed,
                         paired=pair, crop_mode='mask' if pair else 'largest')
                for seed in SEEDS
            ]) for method in METHODS
        }
        by_setting[setting] = summaries
        shifts[setting] = {
            method: panel_score_shifts(base, read(runs / f'r1_p5_{setting}/{method}_{setting}_seed0/panel_preds.json'))
            for method in ('seq', 'ga_lwf')
        }
        if pair:
            for method in METHODS:
                pairing[method] = []
                for seed in SEEDS:
                    path = runs / f'r1_p5_paired/{method}_paired_seed{seed}/results.json'
                    pairing[method].append([stage['pairing'] for stage in read(path)['stages'][1:]])
        for comparator in ('seq', 'lwf_l2'):
            tests[f'{setting}: ga_lwf > {comparator}'] = one_sided(
                summaries['ga_lwf']['U']['seeds'], summaries[comparator]['U']['seeds']
            )
    by_setting['unpaired_mask'] = {
        method: {key: {'mean': mean(seeds), 'sd': stdev(seeds), 'seeds': seeds} for key, seeds in metrics.items()}
        for method, metrics in {
            'seq': {key: j3('seq', key) for key in ('U', 'AA', 'gain', 'FF_acc')},
            'lwf_l2': j4['lwf'], 'ga_l3': j4['realkd'], 'ga_lwf': j4['realkd_lwf'],
        }.items()
    }
    return {'conditions': by_setting, 'pairing': pairing, 'tests': adjust(tests), 'seed0_panel_score_shifts': shifts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'results/revision_r1')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/revision_r1_summary.json')
    parser.add_argument('--blocks', nargs='+', choices=('p1', 'p2', 'p3', 'p4', 'p5'),
                        default=['p1', 'p2', 'p3', 'p4', 'p5'])
    args = parser.parse_args()
    archived_j3 = read(ROOT / 'results/j3_summary.json')['S']['per_seed']
    j4 = read(ROOT / 'results/j4_summary.json')['A']['runs']

    def j3(method, metric):
        return [archived_j3[method][str(seed)][metric] for seed in SEEDS]

    blocks = {'p1': lambda: p1(args.runs), 'p2': lambda: p2(args.runs, j3),
              'p3': lambda: p3(args.runs, j3, j4), 'p4': lambda: p4(args.runs, j3),
              'p5': lambda: p5(args.runs, j3, j4)}
    report = {key: blocks[key]() for key in args.blocks}
    report['arcface_audit'] = read(ROOT / 'results/cdf_dff_overlap_audit.json')
    report['reweight_audit'] = read(ROOT / 'results/reweight_audit.json')
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
