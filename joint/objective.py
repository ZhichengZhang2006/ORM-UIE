import torch
from original_loss import local_ssim
from fidelity_metrics import gaussian11_ssim


def overlap(first,second,dx,dy,border=16):
    """Second view samples first at (x+dx,y+dy). No circular wrap."""
    h,w=first.shape[-2:]
    y0=max(border,border-dy); y1=min(h-border,h-border-dy)
    x0=max(border,border-dx); x1=min(w-border,w-border-dx)
    return first[...,y0+dy:y1+dy,x0+dx:x1+dx],second[...,y0:y1,x0:x1]


def fidelity(pred,target,gaussian):
    pixel=((pred.float()-target.float()).square().mean((1,2,3))+1e-4).log().mean()
    structure=gaussian11_ssim(pred,target).mean() if gaussian else local_ssim(pred.float().clamp(0,1),target.float())
    return pixel+(1-structure)


def equivariance(outputs,shifts,variant):
    y,c,d=outputs
    chosen=(y,) if variant=='J2' else (c,d)
    errors=[]
    for tensor in chosen:
        for index,(dx,dy) in enumerate(shifts):
            a,b=overlap(tensor[2*index:2*index+1],tensor[2*index+1:2*index+2],dx,dy)
            errors.append((a-b).abs().mean())
    # Component objective is mean(C errors)+mean(D errors).
    return torch.stack(errors).sum()/len(shifts)


class GradientBudget:
    def __init__(self):
        self.fid=None; self.eq=None; self.ratio=0.; self.cosine=0.; self.valid=False

    def update(self,fid,eq,parameters):
        parameters=tuple(parameters)
        a=torch.autograd.grad(fid,parameters,retain_graph=True,allow_unused=True)
        b=torch.autograd.grad(eq,parameters,retain_graph=True,allow_unused=True)
        a=torch.cat([g.detach().float().flatten() if g is not None else torch.zeros_like(p).flatten() for g,p in zip(a,parameters)])
        b=torch.cat([g.detach().float().flatten() if g is not None else torch.zeros_like(p).flatten() for g,p in zip(b,parameters)])
        na,nb=float(a.norm()),float(b.norm())
        self.valid=na>1e-12 and nb>1e-12 and bool(torch.isfinite(a).all()&torch.isfinite(b).all())
        if not self.valid:
            self.ratio=0.;return
        self.fid=na if self.fid is None else .95*self.fid+.05*na
        self.eq=nb if self.eq is None else .95*self.eq+.05*nb
        self.ratio=self.fid/(self.eq+1e-12)
        self.cosine=float(torch.dot(a,b)/(na*nb))

    def weight(self,step):
        rho=.10*min(1.,max(0.,(step-5000)/10000))
        return rho*self.ratio if self.valid else 0.
