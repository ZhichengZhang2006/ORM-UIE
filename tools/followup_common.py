import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orm_model import build_model, pad_grid
from runtime_local import sha, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def status(phase, **detail):
    value = dict(phase=phase, detail=detail, updated=datetime.now().astimezone().isoformat(),
                 pid=int(os.environ.get('ORM_SUPERVISOR_PID', os.getpid())))
    write_json(ROOT/'reports/followup/status.json', value)
    print(phase, detail, flush=True)


def selected_weights():
    matched = read(ROOT/'reports/matched/results.json')
    baseline = next(row['baseline_checkpoint'] for row in matched if row['dataset']=='UIEB' and row['seed']==42)
    candidate = read(ROOT/'runs/UIEB/A1_real_s42/selection.json')['selected']
    return {'A0': ROOT/baseline, 'A1': ROOT/candidate}


def load_enhancer(path):
    import torch
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    if checkpoint['smoke']:
        raise ValueError('Smoke checkpoint cannot be used for downstream evaluation')
    model = build_model(checkpoint['config']['variant']).cuda().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


def enhance(model, image):
    height, width = image.shape[-2:]
    # Both models predict at full native resolution. All transforms are inside the timing scope.
    return model(pad_grid(image))[..., :height, :width].float().clamp(0, 1)

