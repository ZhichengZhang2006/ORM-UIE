"""Select the recipe and checkpoint from validation data only."""
import argparse
import math
from pathlib import Path

import numpy as np

from runtime_local import write_json
from v3_1.train import read

PILOTS = ('UIEB', 'LSUI', 'EUVP-d')


def compare(candidate, control):
    reference = {r['id']: r for r in control['per_image']}
    rows = candidate['per_image']
    if len(rows) != len(reference) or {r['id'] for r in rows} != reference.keys():
        raise ValueError('Different validation IDs')
    d = np.array([r['psnr'] - reference[r['id']]['psnr'] for r in rows])
    c, b = candidate['summary'], control['summary']
    return {'mean': float(d.mean()), 'median': float(np.median(d)), 'above_0_02': float(np.mean(d > .02)),
            'p10': float(np.quantile(d, .1)), 'tail_mean': float(np.sort(d)[:math.ceil(len(d) / 10)].mean()),
            'ssim_delta': c['ssim'] - b['ssim'], 'deltae_relative': c['deltae00'] / b['deltae00'] - 1.,
            'step': c['step'], 'no_new_checkpoint': c['step'] == 0}


def eligible(row):
    return row['mean'] >= -.05 and row['ssim_delta'] >= -.0005 and row['deltae_relative'] <= .01


def checkpoint(run, step):
    return read(run / 'checkpoints' / f'{step:06d}.json')


def assess(root, name, control_name, datasets):
    results = {}
    for dataset in datasets:
        control, candidate = [root / dataset / name for name in (control_name, name)]
        for folder in (control, candidate):
            summary = read(folder / 'summary.json')
            if summary['config']['smoke'] or summary['last_step'] != summary['config']['steps']:
                raise RuntimeError(f'Incomplete formal run: {folder}')
        baseline = checkpoint(control, read(control / 'summary.json')['best']['step'])
        alternatives = [compare(read(path), baseline) for path in sorted((candidate / 'checkpoints').glob('*.json'))]
        feasible = [row for row in alternatives if eligible(row)]
        chosen = max(feasible or alternatives, key=lambda row: (row['mean'], row['ssim_delta']))
        results[dataset] = {**chosen, 'checkpoint_guard_met': bool(feasible),
                            'control_step': baseline['summary']['step']}
    rows = list(results.values())
    macro = float(np.mean([r['mean'] for r in rows]))
    qualified = macro >= .10 and sum(r['mean'] > 0 for r in rows) >= 2 and all(eligible(r) for r in rows)
    return {'datasets': results, 'macro_psnr': macro, 'qualified': qualified}


def choose(options):
    def score(name):
        result = options[name]
        rows = list(result['datasets'].values())
        return (result['qualified'], sum(eligible(r) for r in rows),
                result['macro_psnr'], float(np.mean([r['tail_mean'] for r in rows])))
    return max(options, key=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('E0-E3', 'E4', 'F'))
    parser.add_argument('--root', type=Path, default=Path('results/v31'))
    args = parser.parse_args()
    root = args.root
    pilot_file = root / 'pilot_selection.json'
    if args.stage == 'E0-E3':
        candidates = {name: assess(root, name, 'E0', PILOTS) for name in ('E1', 'E2', 'E3')}
        winner = choose(candidates)
        write_json(pilot_file, {'recipe': winner, 'candidates': candidates})
        print(winner)
    elif args.stage == 'E4':
        pilot = read(pilot_file)
        winner, hard = pilot['recipe'], assess(root, 'E4', 'E0', PILOTS)
        rows, earlier = hard['datasets'], pilot['candidates'][winner]['datasets']
        keep = all(eligible(row) and row['median'] >= 0 and row['median'] >= earlier[d]['median']
                   and row['tail_mean'] >= earlier[d]['tail_mean'] for d, row in rows.items())
        keep = keep and any(row['median'] > earlier[d]['median'] or row['tail_mean'] > earlier[d]['tail_mean']
                            for d, row in rows.items())
        improved_fraction = float(np.mean([r['above_0_02'] for r in rows.values()]))
        write_json(root / 'scratch_selection.json',
                   {'recipe': winner, 'hard': keep, 'E4': hard,
                    'macro_fraction_above_0_02': improved_fraction, 'target_55pct_met': improved_fraction >= .55})
    else:
        result = assess(root, 'F1', 'F0', ('UIEB', 'LSUI'))
        write_json(root / 'scratch_comparison.json', result)


if __name__ == '__main__':
    main()
