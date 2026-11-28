"""Integration checks for deterministic synthesis, recovery, and float metrics."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from data_local import CachedPairs
from metrics_local import nr_metrics, paired_metrics
from objectives import GradientBalance
from optical_data import synthetic_group
from orm_model import build_model
from runtime_local import write_json
from train_core import train_step


def main():
    torch.set_num_threads(2)
    report = {}
    data = CachedPairs('UIEB', 'train')
    raw, target = data.batch(np.arange(8), 'cuda')
    for variant in ('A0', 'A1', 'A2', 'A3', 'A4'):
        model = build_model(variant).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        torch.cuda.reset_peak_memory_stats()
        result = train_step(model, optimizer, raw, target)
        report[variant] = {'finite_full_batch_step': np.isfinite(result['loss']).item(),
                           'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                           'parameters':sum(p.numel() for p in model.parameters())}
        assert report[variant]['finite_full_batch_step']
        del optimizer, model
    copies = []
    for _ in range(2):
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(123)
            torch.cuda.manual_seed_all(123)
            copies.append(synthetic_group(target[:1], 'haar', 2, 'noise'))
    assert torch.equal(copies[0][0], copies[1][0])
    assert all(torch.equal(a,b) for a,b in zip(copies[0][2], copies[1][2]))
    report['stat_control_identical_synthesis'] = True
    image = target[0].permute(1,2,0).cpu().numpy()
    values = paired_metrics(image, image)
    assert abs(values['ssim']-1) < 1e-5 and values['deltae00'] == 0
    assert all(np.isfinite(v) for v in nr_metrics(image).values())
    report['float_metric_identity'] = True
    report['niqe_parameter_present'] = Path('cache/torch/hub/pyiqa/niqe_modelparameters.mat').exists()
    # Interrupt only after epoch one checkpoints and history have been committed.
    suffix = __import__('datetime').datetime.now().strftime('%H%M%S')
    interrupted_run = Path('runs_smoke') / ('resume_' + suffix)
    args = ['--dataset','UIEB','--variant','A4','--mode','stat','--epochs','2',
            '--run',str(interrupted_run),'--smoke']
    code = '''import sys
import train_local
original = train_local.write_json
def interrupt(path, value):
    original(path, value)
    if str(path).endswith('epoch_001_objectives.json'):
        raise SystemExit(77)
train_local.write_json = interrupt
sys.argv = ['train_local.py'] + sys.argv[1:]
train_local.main()
'''
    first = subprocess.run([sys.executable, '-c', code, *args])
    assert first.returncode == 77
    subprocess.run([sys.executable,'train_local.py',*args], check=True)
    reference = torch.load('runs_smoke/A4_stat/last.pt',weights_only=True,map_location='cpu')
    resumed = torch.load(interrupted_run/'last.pt',weights_only=True,map_location='cpu')
    max_error = max(float((reference['model'][key]-value).abs().max()) for key,value in resumed['model'].items())
    # CUDA BF16 kernels are not forced deterministic. Bound the numerical drift explicitly.
    assert max_error < 1e-3, max_error
    validation_drift = abs(reference['history'][-1]['val_psnr']-resumed['history'][-1]['val_psnr'])
    assert validation_drift < 1e-3, validation_drift
    assert reference['scheduler'] == resumed['scheduler']
    report['interrupted_resume_max_weight_error'] = max_error
    report['interrupted_resume_validation_drift_db'] = validation_drift
    report['reproducibility'] = 'Seeded CUDA BF16, bounded numerical drift; bitwise deterministic kernels not enforced.'
    assert [row['epoch'] for row in resumed['history']] == [1,2]
    write_json('reports/local_integration_checks.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

