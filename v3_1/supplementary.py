"""Run no-reference, SIFT and GPU efficiency evaluations on the locked UIEB weights."""
import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from metrics_local import nr_metrics
from original_model import MultibandEnhancer
from runtime_local import environment, sha, write_json
from v3_1.final_quality import save_csv
from v3_1.train import ids_for, read

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from assess_followup import feature_metrics


def available_metrics(rows):
    return {metric: float(np.mean([r[metric] for r in rows if r[metric] is not None]))
            for metric in rows[0] if any(isinstance(r[metric], (float, int)) for r in rows)}


@torch.inference_mode()
def no_reference(models, history, output):
    try:
        import pyiqa
        niqe = pyiqa.create_metric('niqe', device='cuda')
    except Exception as error:
        niqe = None
        write_json(output / 'niqe_status.json', {'status': 'unavailable', 'error': str(error)})
    summary, rows = {}, []
    for dataset in ('U45', 'C60'):
        source = np.load(history / 'cache' / dataset / 'test_input.npy', mmap_mode='r')
        ids = ids_for(dataset, 'test')
        for label, model in models.items():
            records = []
            for name, image in zip(ids, source):
                prediction = predict(model, image)
                scores = nr_metrics(prediction)
                if niqe is not None:
                    scores['niqe'] = float(niqe(torch.from_numpy(prediction).cuda().permute(2, 0, 1)[None]))
                row = dict(dataset=dataset, method=label, id=name, **scores)
                records.append(row)
                rows.append(row)
            summary[f'{dataset}/{label}'] = available_metrics(records)
    save_csv(output / 'no_reference_per_image.csv', rows)
    write_json(output / 'no_reference.json', {'resolution': 256, 'means': summary, 'niqe': niqe is not None})


@torch.inference_mode()
def predict(model, image):
    if model is None:
        return image.astype(np.float32) / 255
    raw = torch.from_numpy(np.array(image, copy=True)).cuda().permute(2, 0, 1)[None].float().div_(255)
    return model(raw).float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()


def keypoints(models, history, output):
    rows = []
    grouped = defaultdict(list)
    for dataset in ('UIEB', 'U45', 'C60'):
        root = Path('.') if dataset == 'UIEB' else history
        source = np.load(root / 'cache' / dataset / 'test_input.npy', mmap_mode='r')
        for name, image in zip(ids_for(dataset, 'test'), source):
            for transform in ('shift_1px', 'rotate_scale'):
                matrix = np.eye(3, dtype=np.float32)
                if transform == 'shift_1px':
                    matrix[0, 2] = 1
                else:
                    matrix[:2] = cv2.getRotationMatrix2D((127.5, 127.5), 7, .95)
                target = cv2.warpPerspective(image, matrix, (256, 256), borderMode=cv2.BORDER_REFLECT_101)
                for method, model in {'raw': None, **models}.items():
                    score = feature_metrics(predict(model, image), predict(model, target), matrix)
                    row = dict(dataset=dataset, id=name, transform=transform, method=method, **score)
                    grouped[f'{dataset}/{transform}/{method}'].append(row)
                    rows.append(row)
    save_csv(output / 'keypoints.csv', rows)
    write_json(output / 'keypoints.json', {'geometry': 'synthetic 1px shift and 7-degree rotation with scale .95',
                                          'max_features': 512,
                                          'means': {key: available_metrics(value) for key, value in grouped.items()}})


@torch.inference_mode()
def efficiency(models, output):
    def gpu_status():
        return subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,clocks.current.sm,power.draw',
                               '--format=csv'], capture_output=True, text=True, check=False).stdout.strip()

    result = {'environment': environment(), 'before': gpu_status(), 'rows': []}
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for side in (256, 512):
        image = torch.rand((1, 3, side, side), device='cuda')
        for amp in (False, True):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                for _ in range(20):
                    for model in models.values():
                        model(image)
                torch.cuda.synchronize()
                times, peaks = defaultdict(list), defaultdict(int)
                arms = list(models)
                for i in range(100):
                    for arm in arms if i % 2 == 0 else arms[::-1]:
                        resident = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        models[arm](image)
                        end.record()
                        end.synchronize()
                        times[arm].append(start.elapsed_time(end))
                        peaks[arm] = max(peaks[arm], torch.cuda.max_memory_allocated() - resident)
            for arm, duration in times.items():
                result['rows'].append(dict(method=arm, resolution=side, precision='BF16' if amp else 'FP32',
                                           median_ms=float(np.median(duration)), p95_ms=float(np.percentile(duration, 95)),
                                           relative_to_f0=float(np.median(duration) / np.median(times['F0'])),
                                           peak_forward_mib=peaks[arm] / 2**20, parameters=115230))
    result['after'] = gpu_status()
    write_json(output / 'efficiency.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    entries = read(args.results / 'locked_test_plan.json')['entries']
    models = {}
    for entry in entries:
        if entry['dataset'] != 'UIEB' or entry['seed'] != 42:
            continue
        if sha(entry['checkpoint']) != entry['sha256']:
            raise ValueError('Locked UIEB checkpoint changed')
        model = MultibandEnhancer().cuda().eval()
        model.load_state_dict(torch.load(entry['checkpoint'], map_location='cpu', weights_only=True)['model'])
        models[entry['method']] = model
    efficiency(models, args.results)
    keypoints(models, args.history, args.results)
    no_reference(models, args.history, args.results)


if __name__ == '__main__':
    main()
