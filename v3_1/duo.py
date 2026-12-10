"""Compare original, identity and blended P4 on the historical DUO validation split."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from original_model import MultibandEnhancer
from runtime_local import sha, write_json
from v3_1.train import p4_start, read


@torch.inference_mode()
def export(row, source, model, folders):
    with Image.open(source) as opened:
        if opened.getexif().get(274, 1) != 1:
            raise ValueError(f'EXIF rotation needs annotation review: {source}')
        rgb = opened.convert('RGB')
    digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    if digest != row['rgb_hash'] or rgb.size != (row['width'], row['height']):
        raise ValueError(f'DUO geometry or hash mismatch: {source}')
    pixels = np.array(rgb, copy=True)
    device = next(model.parameters()).device
    raw = torch.from_numpy(pixels).to(device).permute(2, 0, 1)[None].float().div_(255)
    h, w = raw.shape[-2:]
    padded = F.pad(raw, (0, (-w) % 8, 0, (-h) % 8), mode='replicate')
    identity = padded[..., :h, :w]
    if not torch.equal(raw, identity):
        raise ValueError('Identity padding and cropping changed pixel values')
    residual = model(padded)[..., :h, :w].float() - raw
    if not bool(torch.isfinite(residual).all()):
        raise FloatingPointError(source)
    for strength, folder in folders.items():
        path = folder / f'{row["image_id"]:06d}.jpg'
        pred = identity if strength == 0 else (raw + strength * residual).clamp(0, 1)
        array = pred[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        if strength == 0 and not np.array_equal(array, pixels):
            raise ValueError('Alpha zero differs from decoded RGB')
        temp = path.with_suffix('.tmp')
        Image.fromarray(array).save(temp, format='JPEG', quality=95, subsampling=0)
        temp.replace(path)


def ground_truth(categories, rows):
    from pycocotools.coco import COCO

    annotations, images = [], []
    inverse = {i: cat['id'] for i, cat in enumerate(sorted(categories, key=lambda x: x['id']))}
    for row in rows:
        h, w = row['height'], row['width']
        images.append(dict(id=row['image_id'], height=h, width=w))
        for cat, x, y, bw, bh in row['labels']:
            bbox = [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]
            annotations.append(dict(id=len(annotations) + 1, image_id=row['image_id'], bbox=bbox,
                                    category_id=inverse[int(cat)], area=bbox[2] * bbox[3], iscrowd=0))
    coco = COCO()
    coco.dataset = dict(info={}, licenses=[], images=images, annotations=annotations, categories=categories)
    coco.createIndex()
    return coco, inverse


def score(detector, ground, inverse, paths, ids, device):
    from pycocotools.cocoeval import COCOeval

    output = []
    for begin in range(0, len(paths), 4):
        batch = paths[begin:begin + 4]
        results = detector.predict([str(path) for path in batch], stream=True, batch=4,
                                   rect=False, verbose=False, imgsz=640, conf=.001,
                                   iou=.7, max_det=300, device=0 if device == 'cuda' else 'cpu')
        for expected_path, image_id, prediction in zip(batch, ids[begin:begin + 4], results):
            if Path(prediction.path).name != expected_path.name:
                raise ValueError(f'Detector output order differs: {prediction.path}')
            for x0, y0, x1, y1, conf, cat in prediction.boxes.data.detach().cpu().tolist():
                output.append(dict(image_id=image_id, category_id=inverse[int(cat)],
                                   bbox=[x0, y0, x1 - x0, y1 - y0], score=conf))
    if not output:
        raise RuntimeError('The detector returned no predictions')
    metric = COCOeval(ground, ground.loadRes(output), 'bbox')
    metric.evaluate()
    metric.accumulate()
    metric.summarize()
    return dict(mAP50_95=float(metric.stats[0]), AP50=float(metric.stats[1]),
                APsmall=float(metric.stats[3]), detections=len(output))


def run(args):
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    config = args.out.resolve() / 'yolo_config'
    (config / 'Ultralytics').mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(config)
    torch.set_num_threads(args.threads)
    from ultralytics import YOLO

    snapshot = read(args.snapshot)
    detector_path = args.frozen / 'duo-v8n-raw.pt'
    manifest_path = args.frozen / 'duo-val.json'
    if sha(detector_path) != snapshot['checkpoints']['duo-v8n-raw']['sha256']:
        raise ValueError('Fixed detector checkpoint differs from the verified snapshot')
    if sha(manifest_path) != snapshot['duo_val']['portable_sha256']:
        raise ValueError('DUO split differs from the verified snapshot')
    manifest = read(manifest_path)
    rows = manifest['rows'][:args.limit or None]
    if not all(r['split'] == 'val' and r['original_split'] == 'train' for r in rows):
        raise ValueError('The alpha diagnostic accepts validation IDs only')
    weights, init = p4_start('UIEB')
    model = MultibandEnhancer().to(args.device).eval()
    model.load_state_dict(weights, strict=True)
    strengths = (0., .25, .5, .75, 1.)
    folders = {a: args.out / 'views' / f'alpha_{a:g}' for a in strengths}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    sources = [args.data / 'images' / r['original_split'] / r['filename'] for r in rows]
    for i, (row, source) in enumerate(zip(rows, sources), 1):
        export(row, source, model, folders)
        if i % 100 == 0 or i == len(rows):
            print(f'DUO export {i}/{len(rows)}', flush=True)
    del model
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    detector = YOLO(str(detector_path))
    ground, inverse = ground_truth(manifest['categories'], rows)
    ids = [r['image_id'] for r in rows]
    methods = {'original_direct': sources}
    methods.update({f'alpha_{a:g}': [folder / f'{i:06d}.jpg' for i in ids] for a, folder in folders.items()})
    summary = {'scores': {}, 'images': len(rows), 'smoke': bool(args.limit), 'enhancer': init, 'device': args.device,
               'detector_sha256': sha(detector_path), 'validation_manifest_sha256': sha(manifest_path),
               'protocol': 'Native EXIF-checked RGB, JPEG95 4:4:4 for every exported path, YOLO640',
               'selection': 'Diagnostic only. Historical validation is RGB-disjoint; scene disjointness unverified.'}
    for name, paths in methods.items():
        metrics = score(detector, ground, inverse, paths, ids, args.device)
        summary['scores'][name] = metrics
        write_json(args.out / 'detection_identity_alpha.json', summary)
        print(f'DUO {name} {metrics}', flush=True)
    summary['complete'] = True
    summary['identity_delta_map50_95'] = (summary['scores']['alpha_0']['mAP50_95']
                                          - summary['scores']['original_direct']['mAP50_95'])
    write_json(args.out / 'detection_identity_alpha.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    run(parser.parse_args())
