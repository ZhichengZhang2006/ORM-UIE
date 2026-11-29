"""Evaluate a frozen V3 deployment checkpoint on the existing audited test split."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fidelity_model import CompactFidelityEnhancer
from metrics_local import nr_metrics, paired_metrics
from original_model import MultibandEnhancer
from runtime_local import sha, write_json


def deployment_model(config):
    actual = config['structure'] if config['variant'] == 'P4' else config['variant']
    if actual == 'P0':
        return MultibandEnhancer()
    return CompactFidelityEnhancer(affine=actual in ('P2', 'P3'), residual=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--niqe', action='store_true')
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if saved['config'].get('smoke'):
        raise ValueError('Smoke weights cannot be used for formal evaluation')
    model = deployment_model(saved['config']).cuda().eval()
    model.load_state_dict(saved['model'], strict=True)
    with (Path('manifests')/args.dataset/'test.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    inputs = np.load(Path('cache')/args.dataset/'test_input.npy', mmap_mode='r')
    paired = args.dataset not in ('U45', 'C60')
    targets = np.load(Path('cache')/args.dataset/'test_target.npy', mmap_mode='r') if paired else None
    if len(inputs) != len(rows) or (paired and len(targets) != len(rows)):
        raise ValueError('Manifest/cache count mismatch')
    niqe = None
    if args.niqe:
        import pyiqa
        niqe = pyiqa.create_metric('niqe', device='cuda')
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            raw = torch.from_numpy(np.array(inputs[i], copy=True)).permute(2, 0, 1)[None].cuda().float()/255
            prediction = model(raw).float()
            if not bool(torch.isfinite(prediction).all()):
                raise FloatingPointError(row['id'])
            image = prediction.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            record = {'id': row['id'], 'outside_fraction': float(((prediction<0)|(prediction>1)).float().mean())}
            if paired:
                record.update(paired_metrics(image, np.asarray(targets[i], dtype=np.float32)/255))
            if not paired or args.niqe:
                record.update(nr_metrics(image))
            if niqe is not None:
                record['niqe_pyiqa'] = float(niqe(prediction.clamp(0, 1)))
            if args.save_images:
                folder = args.output/'images'
                folder.mkdir(exist_ok=True)
                Image.fromarray(np.rint(image*255).astype(np.uint8)).save(folder/f'{i:06d}.png')
            results.append(record)
    with (args.output/'per_image.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    mean = {k: float(np.mean([r[k] for r in results])) for k in results[0] if k != 'id'}
    write_json(args.output/'summary.json', {'dataset': args.dataset, 'count': len(results),
                                          'mean': mean, 'checkpoint_sha256': sha(args.checkpoint),
                                          'checkpoint_step': saved['step'], 'config': saved['config'],
                                          'manifest_sha256': sha(Path('manifests')/args.dataset/'test.csv'),
                                          'protocol': '256x256 Pillow bilinear RGB float; clamp output; per-image means',
                                          'niqe': args.niqe, 'saved_images': args.save_images})
    print(f'{args.dataset} {saved["config"]["variant"]} n={len(results)} {json.dumps(mean)}', flush=True)


if __name__ == '__main__':
    main()

