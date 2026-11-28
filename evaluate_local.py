"""Score frozen validation-selected weights on untouched test manifests."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from metrics_local import nr_metrics, paired_metrics
from orm_model import build_model
from runtime_local import sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--niqe', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    if checkpoint['smoke']:
        raise ValueError('Cannot score a smoke checkpoint as a formal result')
    model = build_model(checkpoint['config']['variant']).cuda().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    digest = sha(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    with (Path('manifests') / args.dataset / 'test.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    inputs = np.load(Path('cache') / args.dataset / 'test_input.npy', mmap_mode='r')
    paired = args.dataset not in ('U45', 'C60')
    targets = np.load(Path('cache') / args.dataset / 'test_target.npy', mmap_mode='r') if paired else None
    niqe = None
    if args.niqe:
        import pyiqa
        niqe = pyiqa.create_metric('niqe', device='cuda')
    results = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            raw = torch.from_numpy(np.array(inputs[i], copy=True)).permute(2, 0, 1)[None].cuda().float()/255
            prediction = model(raw).float()
            if not torch.isfinite(prediction).all():
                raise FloatingPointError(row['id'])
            image = prediction.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            record = {'id': row['id'], 'input': row['input'], 'outside_fraction': float(((prediction<0)|(prediction>1)).float().mean())}
            if paired:
                record.update(paired_metrics(image, np.asarray(targets[i], dtype=np.float32)/255))
            record.update(nr_metrics(image))
            if niqe is not None:
                record['niqe_pyiqa'] = float(niqe(prediction.clamp(0, 1)))
            output = args.output / 'images' / f'{i:06d}.png'
            output.parent.mkdir(exist_ok=True)
            Image.fromarray(np.rint(image*255).astype(np.uint8)).save(output)
            results.append(record)
    with (args.output/'per_image.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    means = {key: float(np.mean([r[key] for r in results])) for key in results[0] if key not in ('id', 'input')}
    write_json(args.output/'summary.json', {'dataset': args.dataset, 'count': len(results), 'mean': means,
                                          'checkpoint_sha256': digest, 'config': checkpoint['config'],
                                          'epoch': checkpoint['epoch'],
                                          'manifest_sha256': sha(Path('manifests')/args.dataset/'test.csv'),
                                          'protocol': '256x256 Pillow bilinear; FP32; float output clamped; per-image means',
                                          'quantized_scores': False, 'niqe': args.niqe})
    print(json.dumps(means), flush=True)


if __name__ == '__main__':
    main()

