"""Lock all validation choices before a five-dataset, three-seed test evaluation."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from data_local import CachedPairs, PAIRED
from metrics_local import paired_metrics
from original_model import MultibandEnhancer
from runtime_local import sha, write_json
from v3_1.select import assess
from v3_1.train import ids_for, manifest_hash, read

SEEDS = (42, 123, 2026)


def save_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def lock(root, output):
    entries = []
    for seed in SEEDS:
        directory = root / f's{seed}'
        candidate = assess(directory, 'F1', 'F0', PAIRED)
        for dataset, result in candidate['datasets'].items():
            for name, step in (('F0', result['control_step']), ('F1', result['step'])):
                path = directory / dataset / name / 'checkpoints' / f'{step:06d}.pt'
                entries.append(dict(seed=seed, dataset=dataset, method=name, step=step,
                                    checkpoint=str(path), sha256=sha(path),
                                    val_metrics=result if name == 'F1' else None,
                                    test_manifest_sha256=manifest_hash(dataset, 'test')))
    selection = {'entries': entries, 'protocol': 'v3.1 near-duplicate screened scratch protocol',
                 'note': 'Frozen validation choices. Unqualified candidates are diagnostic only.'}
    write_json(output / 'locked_test_plan.json', selection)
    return selection


@torch.inference_mode()
def evaluate(entry):
    if manifest_hash(entry['dataset'], 'test') != entry['test_manifest_sha256']:
        raise ValueError('Test manifest changed after model lock')
    if sha(entry['checkpoint']) != entry['sha256']:
        raise ValueError('Checkpoint changed after model lock')
    weights = torch.load(entry['checkpoint'], map_location='cpu', weights_only=True)
    model = MultibandEnhancer().cuda().eval()
    model.load_state_dict(weights['model'], strict=True)
    data = CachedPairs(entry['dataset'], 'test')
    ids = ids_for(entry['dataset'], 'test')
    if len(ids) != len(data):
        raise ValueError('Test cache and manifest disagree')
    rows = []
    for index, name in enumerate(ids):
        raw, target = data.batch([index], torch.device('cuda'))
        pred = model(raw).float().clamp(0, 1)
        pred = pred[0].permute(1, 2, 0).cpu().numpy()
        target = target[0].permute(1, 2, 0).cpu().numpy()
        values = paired_metrics(pred, target)
        rows.append(dict(dataset=entry['dataset'], seed=entry['seed'], method=entry['method'],
                         id=name, step=entry['step'], **values))
    return rows


def means(rows):
    report = []
    for dataset in PAIRED:
        grouped = {key: np.asarray([np.mean([r[key] for r in rows if r['dataset'] == dataset
                                                    and r['method'] == method and r['seed'] == seed])
                                    for seed in SEEDS for method in ('F0', 'F1')]).reshape(-1, 2)
                   for key in ('psnr', 'ssim', 'deltae00')}
        row = {'dataset': dataset, 'seeds': len(SEEDS)}
        for key, value in grouped.items():
            delta = value[:, 1] - value[:, 0]
            row.update({key + '_F0': value[:, 0].mean(), key + '_F1': value[:, 1].mean(),
                        key + '_delta': delta.mean(), key + '_seed_sd': delta.std(ddof=1)})
        report.append(row)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    marker = args.out / 'locked_test_plan.json'
    selection = read(marker) if marker.is_file() else lock(args.root, args.out)
    rows = []
    for entry in selection['entries']:
        name = '_'.join(str(entry[k]) for k in ('dataset', 'seed', 'method'))
        partial = args.out / f'{name}.json'
        result = read(partial) if partial.is_file() else {'entry': entry, 'rows': evaluate(entry)}
        if result['entry'] != entry:
            raise ValueError(f'Cached scores differ from locked entry: {name}')
        if not partial.is_file():
            write_json(partial, result)
        rows.extend(result['rows'])
        print(f'Test {name}: {len(result["rows"])} images', flush=True)
    save_csv(args.out / 'test_per_image.csv', rows)
    save_csv(args.out / 'quality_three_seed.csv', means(rows))


if __name__ == '__main__':
    main()
