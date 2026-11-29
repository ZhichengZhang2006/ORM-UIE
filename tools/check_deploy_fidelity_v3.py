"""Verify saved V3 deployment weights, including learned P3 training branches."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_fidelity_v3 import deployment_model
from fidelity_model import fuse_for_deployment
from train_fidelity_v3 import model_for
from runtime_local import sha, write_json

torch.set_num_threads(4)
torch.manual_seed(7)
x = torch.rand(1,3,256,256)
report=[]
for dataset in ('UIEB','LSUI','EUVP-d'):
    for variant in ('P0','P1','P2','P3'):
        folder=ROOT/'runs_fidelity_v3'/dataset/variant
        best=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        deploy=torch.load(folder/'best_deploy.pt',map_location='cpu',weights_only=True)
        if best['best']['step'] != deploy['step']:
            raise ValueError(f'Mismatched selected step: {folder}')
        train_model=model_for(variant).eval()
        train_model.load_state_dict(best['model'],strict=True)
        deploy_model=deployment_model(deploy['config']).eval()
        deploy_model.load_state_dict(deploy['model'],strict=True)
        with torch.inference_mode():
            diff=float((train_model(x)-deploy_model(x)).abs().max())
        if diff > 2e-5:
            raise ValueError(f'Deployment mismatch: {folder} {diff}')
        report.append({'dataset':dataset,'variant':variant,'selected_step':deploy['step'],
                       'max_error':diff,'checkpoint_sha256':sha(folder/'best_deploy.pt')})
    # This comparison includes learned nonzero 1x1 branches even when val
    # selected the initialization checkpoint for P3.
    last=torch.load(ROOT/'runs_fidelity_v3'/dataset/'P3'/'last.pt',map_location='cpu',weights_only=True)
    model=model_for('P3').eval()
    model.load_state_dict(last['model'],strict=True)
    folded=fuse_for_deployment(model)
    with torch.inference_mode():
        diff=float((model(x)-folded(x)).abs().max())
    if diff > 2e-5:
        raise ValueError(f'Learned P3 folding mismatch: {dataset} {diff}')
    report.append({'dataset':dataset,'variant':'P3_last_fold','selected_step':last['step'],
                   'max_error':diff})
write_json(ROOT/'reports/fidelity_v3/deployment_audit.json',report)
print(json.dumps(report,indent=2))

