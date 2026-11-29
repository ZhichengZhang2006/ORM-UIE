"""Numerical audit of V3 migration, branches, gradients, and SSIM convention."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fidelity_metrics import gaussian11_ssim
from fidelity_model import CompactFidelityEnhancer, add_training_reparam, fuse_for_deployment
from original_model import MultibandEnhancer
from runtime_local import sha, write_json

torch.set_num_threads(4)
torch.manual_seed(42)
image = torch.rand(1, 3, 256, 256)
target = torch.rand_like(image)
roots = {
    'UIEB': 'runs/UIEB/A0_real_s42/initial/best.pt',
    'LSUI': 'runs_matched/LSUI/A0_s42/extend_96/best.pt',
    'EUVP-d': 'runs/EUVP-d/A0_real_s42/initial/best.pt',
}
result = {'migration': {}, 'new_head_gradients': {}, 'reparam': {}}
for dataset, path in roots.items():
    state = torch.load(ROOT/path, map_location='cpu', weights_only=True)['model']
    baseline = MultibandEnhancer().eval()
    baseline.load_state_dict(state, strict=True)
    record = {'checkpoint_sha256': sha(ROOT/path)}
    with torch.inference_mode():
        reference = baseline(image)
        for name, affine, residual in (('P1', False, True), ('P2', True, True)):
            model = CompactFidelityEnhancer(affine=affine, residual=residual).eval()
            model.load_archived(state)
            error = float((model(image)-reference).abs().max())
            assert error < 1e-6
            record[name+'_max_error'] = error
    result['migration'][dataset] = record

model = CompactFidelityEnhancer()
model.load_archived(torch.load(ROOT/roots['UIEB'], map_location='cpu', weights_only=True)['model'])
prediction = model(image)
(prediction-target).square().mean().backward()
for name, grad in (('gain', model.head[-1].weight.grad[30:33]),
                   ('pixel_residual', model.head[-1].weight.grad[33:])):
    result['new_head_gradients'][name] = float(grad.norm())
    assert result['new_head_gradients'][name] > 0
model.eval()
add_training_reparam(model)
with torch.no_grad():
    for branch in (model.local, model.context):
        for block in branch:
            block.depth.conv1.weight.normal_(0, .01)
            block.depth.conv1.bias.normal_(0, .01)
deployed = fuse_for_deployment(model)
with torch.inference_mode():
    result['reparam']['max_error'] = float((model(image)-deployed(image)).abs().max())
assert result['reparam']['max_error'] < 2e-5
result['reparam']['train_parameters'] = sum(p.numel() for p in model.parameters())
result['reparam']['deploy_parameters'] = sum(p.numel() for p in deployed.parameters())

gpu_ssim = float(gaussian11_ssim(image, target)[0])
skimage_ssim = float(structural_similarity(image[0].permute(1, 2, 0).numpy(),
                                           target[0].permute(1, 2, 0).numpy(),
                                           data_range=1, channel_axis=-1,
                                           gaussian_weights=True, sigma=1.5,
                                           use_sample_covariance=False, win_size=11))
result['ssim'] = {'torch': gpu_ssim, 'skimage': skimage_ssim,
                  'absolute_error': abs(gpu_ssim-skimage_ssim)}
assert result['ssim']['absolute_error'] < 1e-5
write_json(ROOT/'reports/fidelity_v3/integration.json', result)
print(json.dumps(result, indent=2))

