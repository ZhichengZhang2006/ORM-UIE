"""Equal-update V3 fidelity experiment with step-atomic resume and val selection."""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data_local import CachedPairs
from fidelity_metrics import validation
from fidelity_model import CompactFidelityEnhancer, add_training_reparam, fuse_for_deployment
from fidelity_objective import AdaptiveFidelityLoss, objective
from original_model import MultibandEnhancer
from runtime_local import environment, save, seed_all, sha, write_json

SOURCES = ('train_fidelity_v3.py', 'fidelity_model.py', 'fidelity_objective.py',
           'fidelity_metrics.py', 'original_model.py', 'original_loss.py',
           'data_local.py', 'runtime_local.py')


def model_for(variant, structure='P2'):
    actual = structure if variant == 'P4' else variant
    if actual == 'P0':
        model = MultibandEnhancer()
    else:
        model = CompactFidelityEnhancer(affine=actual in ('P2', 'P3'), residual=True)
    if actual == 'P3':
        add_training_reparam(model)
    return model


def initialize(model, variant, structure, checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model']
    actual = structure if variant == 'P4' else variant
    if actual == 'P0':
        model.load_state_dict(state, strict=True)
    elif actual == 'P3':
        # The 30-channel archived head migrates before adding train-only branches.
        plain = CompactFidelityEnhancer(affine=True, residual=True)
        plain.load_archived(state)
        add_training_reparam(plain)
        model.load_state_dict(plain.state_dict(), strict=True)
    else:
        model.load_archived(state)


def augmentation(raw, target, step, seed):
    rng = np.random.default_rng(seed * 1000003 + step)
    k = int(rng.integers(0, 4))
    if k:
        raw, target = torch.rot90(raw, k, (-2, -1)), torch.rot90(target, k, (-2, -1))
    if int(rng.integers(0, 2)):
        raw, target = raw.flip(-1), target.flip(-1)
    if int(rng.integers(0, 2)):
        raw, target = raw.flip(-2), target.flip(-2)
    dy, dx = rng.integers(0, 4, size=2)
    if dx or dy:
        h, w = raw.shape[-2:]
        raw = F.pad(raw, (3, 3, 3, 3), mode='reflect')[:, :, dy:dy+h, dx:dx+w]
        target = F.pad(target, (3, 3, 3, 3), mode='reflect')[:, :, dy:dy+h, dx:dx+w]
    return raw, target


def lr_at(step, total, warmup=500, top=2e-4, bottom=1e-6):
    if step < warmup:
        return top * (step+1)/warmup
    t = min(1., (step-warmup)/max(1, total-warmup))
    return bottom + (top-bottom)*.5*(1+math.cos(math.pi*t))


def write_history(path, records):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--variant', choices=('P0', 'P1', 'P2', 'P3', 'P4'), required=True)
    parser.add_argument('--structure', choices=('P0', 'P1', 'P2', 'P3'), default='P2')
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--val-every', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true', help='Software check; never use for formal scoring')
    args = parser.parse_args()
    if args.steps <= 0 or args.val_every <= 0:
        parser.error('steps and val-every must be positive')
    torch.set_num_threads(4)
    seed_all(args.seed)
    device = torch.device('cuda')
    args.run.mkdir(parents=True, exist_ok=True)
    config = {'dataset': args.dataset, 'variant': args.variant, 'structure': args.structure,
              'init': str(args.init), 'init_sha256': sha(args.init), 'steps': args.steps,
              'val_every': args.val_every, 'seed': args.seed, 'batch': 8,
              'lr': 2e-4, 'lr_min': 1e-6, 'warmup_steps': 500,
              'weight_decay': 1e-3, 'grad_clip': 5, 'amp': 'bf16',
              'augmentation': 'shared flip/rot90/reflected shift 0-3 pixels'}
    config['smoke'] = args.smoke
    provenance = {'sources': {p: sha(p) for p in SOURCES},
                  'manifests': {s: sha(Path('manifests')/args.dataset/(s+'.csv'))
                                for s in ('train', 'val')},
                  'protocol': '256x256 RGB float, validation selection by mean per-image PSNR'}
    train, val = CachedPairs(args.dataset, 'train'), CachedPairs(args.dataset, 'val')
    model = model_for(args.variant, args.structure)
    initialize(model, args.variant, args.structure, args.init)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    balancer = AdaptiveFidelityLoss() if args.variant == 'P4' else None
    checkpoint_path = args.run/'last.pt'
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if checkpoint['config'] != config or checkpoint['provenance'] != provenance:
            raise ValueError('Resume differs in configuration, code, or data manifest')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        if balancer:
            balancer.load_state_dict(checkpoint['balancer'])
        torch.set_rng_state(checkpoint['rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        start, best = checkpoint['step'], checkpoint['best']
        records = checkpoint['history']
    else:
        initial = validation(model, val, device)
        start, best = 0, {'step': 0, **initial}
        records = [{'step': 0, 'epoch_equivalent': 0., 'train_loss': '',
                    'val_psnr': initial['psnr'], 'val_ssim': initial['ssim'],
                    'best_psnr': initial['psnr'], 'best_step': 0, 'lr': '',
                    'seconds': 0., 'grad_norm': '', 'ssim_weight': ''}]
        initial_state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'balancer': balancer.state_dict() if balancer else None,
                         'step': 0, 'best': best, 'history': records,
                         'config': config, 'provenance': provenance, 'smoke': args.smoke,
                         'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        save(checkpoint_path, initial_state)
        save(args.run/'best.pt', initial_state)
        deployed = fuse_for_deployment(model).cpu().eval()
        save(args.run/'best_deploy.pt', {'model': deployed.state_dict(), 'config': config,
                                        'provenance': provenance, 'step': 0, 'val': initial})
        write_history(args.run/'history.csv', records)
    write_json(args.run/'metadata.json', {'config': config, 'provenance': provenance,
                                          'environment': environment(), 'train_count': len(train),
                                          'val_count': len(val),
                                          'train_parameters': sum(p.numel() for p in model.parameters())})
    steps_per_epoch = math.ceil(len(train)/8)
    losses, grads, weights = [], [], []
    began = time.perf_counter()
    for step in range(start, args.steps):
        epoch = step // steps_per_epoch
        offset = step % steps_per_epoch
        order = np.random.default_rng(args.seed + epoch*100003).permutation(len(train))
        indices = order[(np.arange(8) + offset*8) % len(order)]
        raw, target = train.batch(indices, device)
        raw, target = augmentation(raw, target, step, args.seed)
        lr = lr_at(step, args.steps)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            prediction = model(raw)
        loss, terms = objective(prediction, target, raw, args.variant, balancer,
                                model.head[0].weight, step)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'Non-finite loss at step {step+1}')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        grads.append(float(grad))
        if balancer:
            weights.append(balancer.weight)
        completed = step+1
        if completed % args.val_every != 0 and completed != args.steps:
            continue
        torch.cuda.synchronize()
        scores = validation(model, val, device)
        if scores['psnr'] > best['psnr']:
            best = {'step': completed, **scores}
            improved = True
        else:
            improved = False
        record = {'step': completed, 'epoch_equivalent': completed/steps_per_epoch,
                  'train_loss': float(np.mean(losses)), 'val_psnr': scores['psnr'],
                  'val_ssim': scores['ssim'], 'best_psnr': best['psnr'],
                  'best_step': best['step'], 'lr': lr, 'seconds': time.perf_counter()-began,
                  'grad_norm': float(np.mean(grads)),
                  'ssim_weight': float(np.mean(weights)) if weights else ''}
        records.append(record)
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'balancer': balancer.state_dict() if balancer else None,
                 'step': completed, 'best': best, 'history': records,
                 'config': config, 'provenance': provenance, 'smoke': args.smoke,
                 'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        save(checkpoint_path, state)
        if improved:
            save(args.run/'best.pt', state)
            deployed = fuse_for_deployment(model).cpu().eval()
            save(args.run/'best_deploy.pt', {'model': deployed.state_dict(), 'config': config,
                                            'provenance': provenance, 'step': completed,
                                            'val': scores})
        write_history(args.run/'history.csv', records)
        write_json(args.run/'status.json', {'step': completed, 'total': args.steps,
                                           'epoch_equivalent': record['epoch_equivalent'],
                                           'val': scores, 'best': best, 'terms': terms})
        print(f'{args.dataset} {args.variant} seed={args.seed} step={completed}/{args.steps} '
              f'epoch={record["epoch_equivalent"]:.2f} loss={record["train_loss"]:.5f} '
              f'valPSNR={scores["psnr"]:.4f} valSSIM={scores["ssim"]:.5f} '
              f'best={best["psnr"]:.4f}@{best["step"]}', flush=True)
        losses.clear(); grads.clear(); weights.clear()
        began = time.perf_counter()
    write_json(args.run/'summary.json', {'config': config, 'best': best, 'last_step': args.steps,
                                         'smoke': args.smoke,
                                         'best_checkpoint_sha256': sha(args.run/'best.pt'),
                                         'best_deploy_sha256': sha(args.run/'best_deploy.pt')})


if __name__ == '__main__':
    main()

