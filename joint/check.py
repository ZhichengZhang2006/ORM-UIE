"""Regression checks for the unchanged deployment, SSIM and paired geometry."""
import sys
from pathlib import Path
import numpy as np
import torch
from skimage.metrics import structural_similarity
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from original_model import MultibandEnhancer
from joint.model import ORM
from joint.objective import overlap,fidelity,equivariance,GradientBudget
from fidelity_metrics import gaussian11_ssim


def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    x=torch.rand(2,3,64,64);target=torch.rand_like(x)
    model=ORM();torch.nn.init.normal_(model.head[-1].weight,std=.01)
    base=MultibandEnhancer();base.load_state_dict(model.state_dict())
    assert sum(p.numel() for p in model.parameters())==115230
    assert torch.equal(base(x),model(x))
    actual=gaussian11_ssim(x,target).numpy()
    expected=[structural_similarity(a.permute(1,2,0).numpy(),b.permute(1,2,0).numpy(),data_range=1.,
                                   gaussian_weights=True,sigma=1.5,use_sample_covariance=False,win_size=11,channel_axis=-1)
              for a,b in zip(x,target)]
    error=float(np.max(np.abs(actual-expected)))
    assert error<2e-5,error
    for dx,dy in ((1,0),(-1,0),(0,3),(3,-2),(-3,-3)):
        source=torch.arange(64*64).reshape(1,1,64,64).float()
        padded=torch.nn.functional.pad(source,(3,3,3,3),mode='reflect')
        shifted=padded[...,3+dy:67+dy,3+dx:67+dx]
        a,b=overlap(source,shifted,dx,dy)
        assert torch.equal(a,b)
    outputs=model(x,components=True)
    loss=fidelity(outputs[0],target,True)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad()
    outputs=model(x,components=True)
    fid=fidelity(outputs[0],target,True)
    eq=equivariance(outputs,[(1,0)],'J3')
    budget=GradientBudget();budget.update(fid,eq,model.head[0].parameters())
    assert budget.valid and budget.weight(15000)>0
    (fid+budget.weight(15000)*eq).backward()
    print({'parameters':115230,'deployment_exact_match':True,'gaussian11_skimage_error':error,
           'valid_overlap_all_signs':True,'differentiable_gaussian':True},flush=True)


if __name__=='__main__':main()
