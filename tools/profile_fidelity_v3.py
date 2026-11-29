"""Measure deployment latency for frozen UIEB P0-P4 checkpoints."""
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_fidelity_v3 import deployment_model
from runtime_local import environment, sha, write_json


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    models = {}
    checksums = {}
    for variant in ('P0', 'P1', 'P2', 'P3', 'P4'):
        path = ROOT/'runs_fidelity_v3/UIEB'/variant/'best_deploy.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = deployment_model(saved['config']).cuda().eval()
        model.load_state_dict(saved['model'], strict=True)
        models[variant] = model
        checksums[variant] = sha(path)
    report = {'environment': environment(), 'protocol': 'CUDA events, FP32, batch 1, 20 warmups, 100 alternating trials, excludes disk and host transfer',
              'checkpoint_sha256': checksums, 'rows': []}
    for side in (256, 512):
        x = torch.rand(1, 3, side, side, device='cuda')
        with torch.inference_mode():
            for _ in range(20):
                for model in models.values():
                    model(x)
            torch.cuda.synchronize()
            samples = {name: [] for name in models}
            for iteration in range(100):
                names = list(models)
                names = names[iteration % len(names):] + names[:iteration % len(names)]
                for name in names:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record(); models[name](x); end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end))
        for name, values in samples.items():
            sorted_values = sorted(values)
            report['rows'].append({'variant': name, 'side': side,
                                   'parameters': sum(p.numel() for p in models[name].parameters()),
                                   'median_ms': statistics.median(values),
                                   'p95_ms': sorted_values[94],
                                   'min_ms': sorted_values[0], 'max_ms': sorted_values[-1]})
    write_json(ROOT/'reports/fidelity_v3/efficiency.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

