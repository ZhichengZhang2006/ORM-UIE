"""Verify every archived A0 start used the exact current train/val manifests."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_local import sha, write_json

datasets = {'UIEB', 'LSUI', 'UFO', 'EUVP-s', 'EUVP-d'}
rows = json.loads((ROOT/'reports/matched/results.json').read_text(encoding='utf-8'))
audit = []
seen = set()
for row in rows:
    key = (row['dataset'], row['seed'])
    if row['dataset'] not in datasets or key in seen:
        continue
    seen.add(key)
    checkpoint_path = ROOT/row['baseline_checkpoint']
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    manifests = {split: sha(ROOT/'manifests'/row['dataset']/(split+'.csv'))
                 for split in ('train', 'val')}
    matches = checkpoint['manifests'] == manifests
    audit.append({'dataset': row['dataset'], 'seed': row['seed'],
                  'checkpoint_sha256': sha(checkpoint_path),
                  'train_val_manifests_match': matches})
if len(audit) != 15 or not all(r['train_val_manifests_match'] for r in audit):
    raise ValueError(f'Incomplete or mismatched lineage: {audit}')
write_json(ROOT/'reports/fidelity_v3/lineage.json', audit)
print('All 15 archived A0 start checkpoints match current train/val manifests.')

