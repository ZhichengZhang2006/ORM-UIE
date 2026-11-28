import json, pathlib, zipfile, io
import torch
from torch.nn import functional as F
from orm_model import (build_model, decompose, reconstruct, structured_wiener)
from objectives import GradientBalance
from train_core import build_optimizer,train_step
from optical_data import synthetic_group

torch.set_num_threads(2)
torch.manual_seed(42)
report={}
x=torch.rand(1,3,64,72)
for kind in ('pool','haar'):
    for levels in (1,2,3):
        l,b=decompose(x,kind,levels)
        err=(reconstruct(l,b,kind,levels)-x).abs().max().item()
        assert err<1e-6
        report[f'roundtrip_{kind}_{levels}']=err
# Verify closed-form operator against dense matrix solve, with same local mean.
z=torch.randn(2,3,8,8)
s=torch.rand_like(z)*.1+.001
u=torch.randn_like(z)*.1
n=torch.rand_like(z)*.01+1e-6
mu=F.avg_pool2d(F.pad(z,(1,1,1,1),mode='replicate'),3,stride=1)
vec=lambda a:a.permute(0,2,3,1)
S=torch.diag_embed(vec(s))+vec(u)[...,None]*vec(u)[...,None,:]
N=torch.diag_embed(vec(n)+1e-7)
dense=vec(mu)+(S@torch.linalg.solve(S+N,vec(z-mu)[...,None])).squeeze(-1)
err=(vec(structured_wiener(z,s,u,n))-dense).abs().max().item()
assert err<1e-5
report['wiener_dense_max_error']=err
for v in ('A0','A1','A1_raw','A2','A3','A4'):
    m=build_model(v)
    y=m(x)
    assert y.shape==x.shape and torch.isfinite(y).all()
    report[v]={'params':sum(p.numel() for p in m.parameters()),
               'initial_max_error':(y-x).abs().max().item()}
    if v in ('A3','A4'):
        optimizer,_=build_optimizer(m)
        bal=GradientBalance()
        # A5 then A6 optimizer-step checks; random data, not a quality evaluation.
        report[v]['A5_step']=train_step(m,optimizer,x,torch.rand_like(x),bal,x,
                                         axis='noise',use_stat=True,amp=False)
        grad=m.head[-1].weight.grad[6:].reshape(m.n_bands,m.block,*m.head[-1].weight.shape[1:])
        report[v]['u_gradient_norm']=float(grad[:,6:9].norm())
        report[v]['n_gradient_norm']=float(grad[:,9:12].norm())
        assert grad[:,6:9].norm()>0 and grad[:,9:12].norm()>0
        report[v]['A5_active_step']=train_step(m,optimizer,x,torch.rand_like(x),bal,x,
                                                axis='noise',use_stat=True,amp=False)
        assert report[v]['A5_active_step']['weights']['stat']>0
        bal=GradientBalance() # reset EMA when changing the anchor definition
        report[v]['A6_step']=train_step(m,optimizer,x,torch.rand_like(x),bal,x,
                                         axis='medium',use_stat=True,simplified=True,amp=False)
        assert report[v]['A6_step']['weights']['stat']>0 and report[v]['A6_step']['weights']['ssim']>0
        assert torch.isfinite(m(x)).all()
    if v!='A0':
        with torch.no_grad():
            odd=torch.rand(1,3,63,91)
            native=m(odd,predictor_side=64)
            assert native.shape==odd.shape and torch.isfinite(native).all()
            report[v]['native_shape']=list(native.shape)
# Check parameter and forward on actual archived checkpoint, if present beside package.
archive=pathlib.Path(__file__).resolve().parent.parent/'Multiband-UIE-portable.zip'
if archive.exists():
    report['archived_A1_raw_max_errors']={}
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not name.endswith('.pt'):
                continue
            ckpt=torch.load(io.BytesIO(zf.read(name)),map_location='cpu',weights_only=True)
            state=ckpt['model']
            base=build_model('A0');base.load_state_dict(state)
            m=build_model('A1_raw');m.load_archived(state)
            with torch.no_grad():
                err=(base(x)-m(x)).abs().max().item()
            assert err<1e-5
            report['archived_A1_raw_max_errors'][pathlib.Path(name).name]=err
source=build_model('A4')
source_opt,_=build_optimizer(source)
train_step(source,source_opt,x,torch.rand_like(x),amp=False)
m=build_model('A4',gate=True)
m.load_stat_candidate(source)
opt,_=build_optimizer(m)
bal=GradientBalance()
report['B6_gate_warmup']=train_step(m,opt,x,torch.rand_like(x),bal,
                                  simplified=True,amp=False,use_gate_loss=True)
report['B6_gate_active_step']=train_step(m,opt,x,torch.rand_like(x),bal,
                                  simplified=True,amp=False,use_gate_loss=True)
assert report['B6_gate_active_step']['weights']['gate']>0
# At actual archived resolution (one random sample), forward+backward.
x256=torch.rand(1,3,256,256)
m=build_model('A4')
opt,_=build_optimizer(m)
report['A4_256_step']=train_step(m,opt,x256,torch.rand_like(x256),amp=False)
assert torch.isfinite(m(x256)).all()
print(json.dumps(report,indent=2,ensure_ascii=False))

