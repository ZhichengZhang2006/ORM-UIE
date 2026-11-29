"""Native-resolution U45/C60 no-reference evaluation of frozen UIEB V3 weights."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_local import rgb
from evaluate_fidelity_v3 import deployment_model
from metrics_local import nr_metrics
from orm_model import pad_grid
from runtime_local import sha, write_json


def main():
    import pyiqa
    torch.set_num_threads(4)
    candidate = json.loads((ROOT/'reports/fidelity_v3/pilot_selection.json').read_text(encoding='utf-8'))['candidate']
    niqe = pyiqa.create_metric('niqe', device='cuda')
    output = {}
    for variant in ('P0', candidate):
        path = ROOT/'runs_fidelity_v3/UIEB'/variant/'best_deploy.pt'
        saved = torch.load(path, weights_only=True, map_location='cpu')
        if saved['config'].get('smoke'):
            raise ValueError('Smoke checkpoint')
        model = deployment_model(saved['config']).cuda().eval()
        model.load_state_dict(saved['model'], strict=True)
        for dataset in ('U45','C60'):
            folder = ROOT/'tests_fidelity_v3_native'/dataset/variant
            folder.mkdir(parents=True, exist_ok=True)
            manifest = ROOT/'manifests'/dataset/'test.csv'
            with manifest.open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            records = []
            with torch.inference_mode():
                for index, row in enumerate(rows):
                    image = np.array(rgb(row['input']), copy=True)
                    x = torch.from_numpy(image).permute(2,0,1)[None].cuda().float()/255
                    h,w = x.shape[-2:]
                    predicted = model(pad_grid(x))[..., :h, :w].float().clamp(0,1)
                    if not bool(torch.isfinite(predicted).all()):
                        raise FloatingPointError(row['id'])
                    scores = nr_metrics(predicted[0].permute(1,2,0).cpu().numpy())
                    scores['niqe_pyiqa'] = float(niqe(predicted))
                    records.append({'id': row['id'], 'height': h, 'width': w, **scores})
                    if (index+1)%10==0 or index+1==len(rows):
                        print(f'native {dataset} {variant} {index+1}/{len(rows)}', flush=True)
                    del x, predicted
            with (folder/'per_image.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader(); writer.writerows(records)
            summary = {'dataset': dataset, 'variant': variant, 'count': len(records),
                       'mean': {key: float(np.mean([r[key] for r in records])) for key in
                                ('uiqm_block10_v1','uciqe_lab_unit_v1','niqe_pyiqa')},
                       'checkpoint_sha256': sha(path), 'manifest_sha256': sha(manifest),
                       'protocol': 'native size, replicate pad to multiple 4, FP32, clamp float RGB'}
            write_json(folder/'summary.json', summary)
            output[f'{dataset}:{variant}'] = summary
        del model
        torch.cuda.empty_cache()
    write_json(ROOT/'reports/fidelity_v3/native_quality.json', output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == '__main__':
    main()

