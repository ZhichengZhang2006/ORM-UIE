import json
import argparse
from pathlib import Path
import torch
from torch import nn
from model import MultibandEnhancer
from compact_revision import CompactFidelityEnhancer, add_training_reparam, fuse_for_deployment

torch.set_num_threads(2)
torch.manual_seed(42)
parser=argparse.ArgumentParser(description='Numerical checks only; no dataset metrics')
parser.add_argument('--checkpoint-dir', type=Path, default=None)
args=parser.parse_args()
checkpoint_dir=args.checkpoint_dir
x=torch.rand(1,3,256,256)
report={'scope':'CPU FP32, synthetic inputs; no real-data training or timing benchmark', 'variants':{},'checkpoint_checks':{}}
for name,m in [('base',MultibandEnhancer()),('affine_only',CompactFidelityEnhancer(residual=False)),
               ('residual_only',CompactFidelityEnhancer(affine=False)),('affine_residual',CompactFidelityEnhancer())]:
    mac=[0]
    def hook(mod,args,out):
        mac[0]+=out.numel()*(mod.in_channels//mod.groups)*mod.kernel_size[0]*mod.kernel_size[1]
    handles=[mod.register_forward_hook(hook) for mod in m.modules() if isinstance(mod,nn.Conv2d)]
    with torch.inference_mode():
        y=m.eval()(x)
    for h in handles:h.remove()
    report['variants'][name]={'parameters':sum(p.numel() for p in m.parameters()),'conv_macs_256':mac[0],
                              'fresh_identity_max_error':float((y-x).abs().max())}
    assert (y-x).abs().max()==0
m=CompactFidelityEnhancer().eval()
for p in sorted(checkpoint_dir.glob('*.pt')) if checkpoint_dir is not None else []:
    state=torch.load(p,map_location='cpu',weights_only=True)['model']
    b=MultibandEnhancer().eval();b.load_state_dict(state,strict=True)
    m=CompactFidelityEnhancer().eval();m.load_archived(state)
    with torch.inference_mode():
        y0,y1=b(x),m(x)
    err=float((y0-y1).abs().max());assert err<1e-5
    report['checkpoint_checks'][p.name]=err
m=add_training_reparam(m)
# Nonzero branch perturbation checks equivalence after learning, not only insertion.
with torch.no_grad():
    for branch in (m.local,m.context):
        for block in branch:
            block.depth.conv1.weight.normal_(0,.01)
            block.depth.conv1.bias.normal_(0,.01)
fused=fuse_for_deployment(m)
with torch.inference_mode():
    a,b=m.eval()(x),fused(x)
err=float((a-b).abs().max());assert err<2e-5
report['reparameterization']={'train_parameters':sum(p.numel() for p in m.parameters()),
                            'deploy_parameters':sum(p.numel() for p in fused.parameters()),
                            'output_max_abs_error':err}
m=CompactFidelityEnhancer().train()
pred=m(x); loss=(pred-torch.rand_like(x)).square().mean();loss.backward()
report['new_head_gradient_norms']={'gain':float(m.head[-1].weight.grad[30:33].norm()),
                                 'pixel_residual':float(m.head[-1].weight.grad[33:].norm())}
assert all(v>0 for v in report['new_head_gradient_norms'].values())
Path(__file__).with_name('audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
