"""Resumable v3.1 paired continuation and from-scratch runs."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from data_local import CachedPairs
from fidelity_metrics import gaussian11_ssim
from original_model import MultibandEnhancer
from runtime_local import environment, save, seed_all, sha, write_json
from train_fidelity_v3 import augmentation, lr_at
from v3_1.objective import Recipe

METRICS = ('psnr', 'ssim', 'deltae00')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def manifest_hash(dataset, split):
    return sha(Path('manifests') / dataset / (split + '.csv'))


def p4_start(dataset):
    base = Path('runs_fidelity_v3') / dataset
    paths = [base / name / 'best_deploy.pt' for name in ('P4', 'P4_s42')]
    path = next((p for p in paths if p.is_file()), paths[0])
    evidence = Path('reports/fidelity_v3/verification.json')
    entry, = (r for r in read(evidence)['paired_runs']
              if (r['dataset'], r['variant'], r['seed']) == (dataset, 'P4', 42))
    if sha(path) != entry['best_deploy_sha256']:
        raise ValueError(f'Unverified P4 deployment weight: {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['config']['structure'] != 'P0' or checkpoint['step'] != entry['best_step']:
        raise ValueError(f'Wrong initialization: {path}')
    for split in ('train', 'val'):
        if checkpoint['provenance']['manifests'][split] != manifest_hash(dataset, split):
            raise ValueError(f'Initialization split mismatch: {dataset}/{split}')
    return checkpoint['model'], {'sha256': sha(path), 'source': str(path), 'source_step': checkpoint['step']}


def psnr(prediction, target):
    return -10 * (prediction.clamp(0, 1) - target).square().mean((1, 2, 3)).clamp_min(1e-12).log10()


@torch.inference_mode()
def validation(model, data, ids, device, batch=8):
    from skimage.color import deltaE_ciede2000, rgb2lab

    model.eval()
    rows = []
    for begin in range(0, len(data), batch):
        raw, target = data.batch(list(range(begin, min(begin + batch, len(data)))), device)
        pred = model(raw).float().clamp(0, 1)
        scores = psnr(pred, target).tolist()
        ssims = gaussian11_ssim(pred, target).tolist()
        for index, (p, t, score, ssim) in enumerate(zip(
                pred.permute(0, 2, 3, 1).cpu().numpy(), target.permute(0, 2, 3, 1).cpu().numpy(),
                scores, ssims)):
            rows.append(dict(id=ids[begin + index], psnr=score, ssim=ssim,
                             deltae00=float(deltaE_ciede2000(rgb2lab(p), rgb2lab(t)).mean())))
    return {key: float(np.mean([r[key] for r in rows])) for key in METRICS}, rows


@torch.inference_mode()
def training_scores(model, data, device, batch=8):
    model.eval()
    scores = []
    for begin in range(0, len(data), batch):
        raw, target = data.batch(list(range(begin, min(begin + batch, len(data)))), device)
        scores.extend(psnr(model(raw).float(), target).tolist())
    return np.asarray(scores)


def hard_distribution(anchor, current):
    loss = anchor - current
    order = np.argsort(-loss, kind='stable')
    selected = order[loss[order] > 0][:len(loss) // 4]
    beta = min(.25, len(selected) / len(loss))
    probability = np.full(len(loss), (1 - beta) / len(loss))
    if len(selected):
        probability[selected] += beta / len(selected)
    return probability, selected


def ids_for(dataset, split):
    with (Path('manifests') / dataset / (split + '.csv')).open(encoding='utf-8') as stream:
        return [row['id'] for row in csv.DictReader(stream)]


def run(args):
    torch.set_num_threads(4)
    seed_all(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('This protocol requires CUDA BF16')
    device = torch.device(args.device)
    if device.type != 'cuda' and not args.smoke:
        raise ValueError('CPU is only supported for software checks')
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoints = args.out / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    model = MultibandEnhancer().to(device)
    assert sum(p.numel() for p in model.parameters()) == 115230
    init = {}
    if args.scratch:
        init = {'seed': args.seed, 'source': 'random',
                'sha256': __import__('hashlib').sha256(b''.join(
                    x.detach().cpu().numpy().tobytes() for x in model.state_dict().values())).hexdigest()}
    else:
        weights, init = p4_start(args.dataset)
        model.load_state_dict(weights, strict=True)
    train = CachedPairs(args.dataset, 'train')
    val = CachedPairs(args.dataset, 'val')
    train_ids, val_ids = [ids_for(args.dataset, split) for split in ('train', 'val')]
    splits = {split: manifest_hash(args.dataset, split) for split in ('train', 'val', 'test')}
    audit = read(Path('cache') / args.dataset / 'v31_audit.json')
    if any(audit['splits'][s]['manifest_sha256'] != h for s, h in splits.items()):
        raise ValueError('Cache audit and manifest disagree')
    if len(train_ids) != len(train) or len(val_ids) != len(val):
        raise ValueError('Cache and manifest lengths disagree')
    sources = ('v3_1/train.py', 'v3_1/objective.py', 'original_model.py', 'original_loss.py',
               'data_local.py', 'fidelity_objective.py', 'fidelity_metrics.py', 'train_fidelity_v3.py')
    top, bottom, warmup = (1e-3, 4e-5, 1000) if args.scratch else (2e-4, 1e-6, 500)
    config = dict(dataset=args.dataset, name=args.name, recipe=args.recipe, seed=args.seed,
                  scratch=args.scratch, hard=args.hard, steps=args.steps, val_every=args.val_every,
                  batch=8, lr=top, lr_min=bottom, warmup=warmup, weight_decay=1e-3,
                  device=args.device, smoke=args.smoke,
                  init=init, manifests=splits, sources={p: sha(p) for p in sources},
                  pixel_epsilon=1e-6 if args.recipe == 'E0' else None if args.recipe == 'E2' else 1e-4)
    balancer = Recipe(args.recipe, args.scratch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=top, weight_decay=1e-3)
    last = args.out / 'last.pt'
    anchor = probability = None
    history, best, start = [], None, 0
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['config'] != config:
            raise ValueError('Resume protocol, weights or code changed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        balancer.load_state_dict(state['balancer'])
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
        start, best, history = state['step'], state['best'], state['history']
        anchor, probability = [state[k].numpy() if state[k] is not None else None for k in ('anchor', 'probability')]
    write_json(args.out / 'metadata.json', {'config': config, 'size': 256, 'params': 115230,
                                           'environment': environment() if device.type == 'cuda' else {'cpu': True}})

    def record(step, diagnostics):
        nonlocal best
        mean, rows = validation(model, val, val_ids, device)
        mean['step'] = step
        if best is None or (mean['psnr'], mean['ssim']) > (best['psnr'], best['ssim']):
            best = mean
        history.append(mean)
        stamp = f'{step:06d}'
        write_json(checkpoints / (stamp + '.json'), {'summary': mean, 'per_image': rows})
        save(checkpoints / (stamp + '.pt'), {'model': model.state_dict(), 'config': config, 'step': step})
        write_json(args.out / ('diagnostics_' + stamp + '.json'), diagnostics)
        save(last, {'config': config, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'balancer': balancer.state_dict(), 'step': step, 'best': best, 'history': history,
                    'anchor': torch.from_numpy(anchor) if anchor is not None else None,
                    'probability': torch.from_numpy(probability) if probability is not None else None,
                    'rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None})
        write_json(args.out / 'status.json', {'step': step, 'total': args.steps, 'validation': mean, 'best': best})
        print(f'{args.dataset} {args.name} step={step}/{args.steps} valPSNR={mean["psnr"]:.4f} '
              f'valSSIM={mean["ssim"]:.5f} best={best["psnr"]:.4f}@{best["step"]}', flush=True)

    if not last.exists():
        if args.hard and not args.scratch:
            anchor = training_scores(model, train, device)
        record(0, [])
    epoch_steps = math.ceil(len(train) / 8)
    diagnostics = []
    for step in range(start + 1, args.steps + 1):
        if probability is None:
            epoch, offset = divmod(step - 1, epoch_steps)
            order = np.random.default_rng(args.seed + epoch * 100003).permutation(len(train))
            indices = order[(np.arange(8) + offset * 8) % len(train)]
        else:
            indices = np.random.default_rng([args.seed, step, 14]).choice(len(train), 8, p=probability)
        raw, target = augmentation(*train.batch(indices, device), step - 1, args.seed)
        lr = lr_at(step - 1, args.steps, warmup=warmup, top=top, bottom=bottom)
        optimizer.param_groups[0]['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        model.train()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            prediction = model(raw)
        loss, mse, terms = balancer(prediction, target, model.head[0].weight, step, True)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'Nonfinite training loss at update {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        diagnostics.append({'step': step, 'lr': lr, 'loss': float(loss.detach()),
                            'mse': float(mse), 'grad_norm': float(norm), 'stat_batch': 8, **terms})
        if args.hard and args.scratch and step == 5000:
            anchor = training_scores(model, train, device)
        if args.hard and step >= (10000 if args.scratch else 2000) and step % 2000 == 0:
            probability, selected = hard_distribution(anchor, training_scores(model, train, device))
            write_json(args.out / f'sampler_{step:06d}.json',
                       {'step': step, 'count': len(selected), 'ids': [train_ids[i] for i in selected],
                        'max_uniform_ratio': float(max(probability) * len(probability))})
        if step % args.val_every == 0 or step == args.steps:
            record(step, diagnostics)
            diagnostics = []
    write_json(args.out / 'summary.json', {'last_step': args.steps, 'config': config,
                                          'best': best, 'no_new_checkpoint': best['step'] == 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--recipe', choices=('E0', 'E1', 'E2', 'E3'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=16000)
    parser.add_argument('--val-every', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scratch', action='store_true')
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.val_every < 1:
        parser.error('Positive step and validation budgets are required')
    run(args)


if __name__ == '__main__':
    main()
