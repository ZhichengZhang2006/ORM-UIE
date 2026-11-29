"""Audit completed V3 runs, checkpoint lineage, test IDs, and cross-set weights."""
import csv
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime_local import sha, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def ids(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return [row['id'] for row in csv.DictReader(stream)]


def main():
    report=ROOT/'reports/fidelity_v3'
    if read(report/'final_status.json')['phase']!='completed':
        raise ValueError('Final queue is incomplete')
    plan=read(report/'final_plan.json')
    candidate=plan['candidate']
    runs=read(report/'final_runs.json')
    scores=read(report/'final_scores.json')
    if len(runs)!=30 or len(scores)!=34:
        raise ValueError(f'Expected 30 paired training runs and 34 tests, got {len(runs)} and {len(scores)}')
    verified=[]
    datasets=plan['datasets']
    seeds=plan['seeds']
    for dataset in datasets:
        manifest_ids=ids(ROOT/'manifests'/dataset/'test.csv')
        for seed in seeds:
            pair=[]
            for variant in ('P0',candidate):
                folder=ROOT/runs[f'{dataset}:{seed}:{variant}']
                summary=read(folder/'summary.json')
                if summary['smoke'] or summary['last_step']!=8000:
                    raise ValueError(f'Incomplete training {folder}')
                if summary['best_checkpoint_sha256']!=sha(folder/'best.pt') or summary['best_deploy_sha256']!=sha(folder/'best_deploy.pt'):
                    raise ValueError(f'Checkpoint changed {folder}')
                check=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
                if check['config']!=summary['config'] or check['best']!=summary['best']:
                    raise ValueError(f'Checkpoint selection mismatch {folder}')
                if any(sha(ROOT/path)!=digest for path,digest in check['provenance']['sources'].items()):
                    raise ValueError(f'Source changed after training {folder}')
                if any(sha(ROOT/'manifests'/dataset/(split+'.csv'))!=digest
                       for split,digest in check['provenance']['manifests'].items()):
                    raise ValueError(f'Train/val manifest changed {folder}')
                pair.append(summary['config']['init_sha256'])
                output=ROOT/'tests_fidelity_v3'/dataset/f'{variant}_s{seed}'
                test=read(output/'summary.json')
                if test['checkpoint_sha256']!=sha(folder/'best_deploy.pt') or test['count']!=len(manifest_ids):
                    raise ValueError(f'Test/checkpoint mismatch {output}')
                if test['manifest_sha256']!=sha(ROOT/'manifests'/dataset/'test.csv'):
                    raise ValueError(f'Test manifest mismatch {output}')
                if ids(output/'per_image.csv')!=manifest_ids:
                    raise ValueError(f'Test image IDs/order mismatch {output}')
                verified.append({'dataset':dataset,'seed':seed,'variant':variant,
                                 'best_step':summary['best']['step'],'test_count':test['count'],
                                 'init_sha256':pair[-1], 'best_deploy_sha256':test['checkpoint_sha256']})
            if pair[0]!=pair[1] or pair[0]!=plan['paired_initial_sha256'][f'{dataset}:{seed}']:
                raise ValueError(f'Pair starts differ: {dataset}/{seed}')
    for dataset in ('U45','C60'):
        manifest_ids=ids(ROOT/'manifests'/dataset/'test.csv')
        for variant in ('P0',candidate):
            result=read(ROOT/'tests_fidelity_v3'/dataset/f'{variant}_s42'/'summary.json')
            pair=next(row for row in verified if row['dataset']=='UIEB' and row['seed']==42 and row['variant']==variant)
            if result['checkpoint_sha256']!=pair['best_deploy_sha256'] or result['count']!=len(manifest_ids):
                raise ValueError(f'UIEB checkpoint mismatch {dataset}/{variant}')
            if ids(ROOT/'tests_fidelity_v3'/dataset/f'{variant}_s42'/'per_image.csv')!=manifest_ids:
                raise ValueError(f'Unpaired image IDs mismatch {dataset}/{variant}')
    output={'protocol':'V3 paired 8000-step continuation and unchanged test IDs',
            'training_count':len(verified),'test_count':len(scores),'paired_runs':verified,
            'pilot_selection_sha256':sha(report/'pilot_selection.json'),
            'quality_manifest_sha256':{d:sha(ROOT/'manifests'/d/'test.csv') for d in datasets}}
    write_json(report/'verification.json',output)
    print('V3 integrity passed: 30 training runs, 34 tests, unchanged test IDs and paired initial checkpoints.')


if __name__=='__main__':
    main()

