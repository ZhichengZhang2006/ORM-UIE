"""60k-step source-balanced J0-J3 training; one validation-selected shared weight."""
import argparse
import csv
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from joint.model import ORM
from joint.data import Data,NAMES,FAMILIES
from joint.objective import fidelity,equivariance,GradientBudget
from joint.runtime import ROOT,provenance,save,json_write,sha
from fidelity_metrics import gaussian11_ssim

STOP=False


def request_stop(signum,frame):
    global STOP
    STOP=True


def macro(metrics,leave=None):
    values=[metrics[family]['psnr'] if family!='EUVP' else .5*(metrics['EUVP-s']['psnr']+metrics['EUVP-d']['psnr'])
            for family in FAMILIES if family!=leave]
    return sum(values)/len(values)


@torch.inference_mode()
def evaluate(model,data,split='val',leave=None,limit=None):
    from skimage.color import rgb2lab,deltaE_ciede2000
    model.eval();result={};images={}
    for name in NAMES:
        if leave and (name==leave or (leave=='EUVP' and name.startswith('EUVP'))):
            continue
        source=data.arrays[name,split,'input'];target=data.arrays[name,split,'target']
        rows=[]
        for start in range(0,min(len(source),limit or len(source)),8):
            stop=min(start+8,len(source),limit or len(source))
            x=torch.from_numpy(np.array(source[start:stop],copy=True)).permute(0,3,1,2).cuda().float()/255
            t=torch.from_numpy(np.array(target[start:stop],copy=True)).permute(0,3,1,2).cuda().float()/255
            y=model(x).float().clamp(0,1)
            psnr=(-10*(y-t).square().mean((1,2,3)).clamp_min(1e-12).log10()).tolist()
            ssim=gaussian11_ssim(y,t).tolist()
            a=y.permute(0,2,3,1).cpu().numpy(); b=t.permute(0,2,3,1).cpu().numpy()
            de=deltaE_ciede2000(rgb2lab(a),rgb2lab(b)).mean((1,2))
            for j,p in enumerate(psnr):
                rows.append(dict(index=start+j,psnr=p,ssim=ssim[j],deltae00=float(de[j])))
        result[name]={key:float(np.mean([r[key] for r in rows])) for key in ('psnr','ssim','deltae00')}
        images[name]=rows
    return result,images


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=('J0','J1','J2','J3'),required=True)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=60000)
    parser.add_argument('--leave',choices=FAMILIES)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    torch.backends.cudnn.benchmark=False
    run=ROOT/('smoke' if args.smoke else 'checkpoints')/(args.variant+'_s'+str(args.seed)+('_leave_'+args.leave if args.leave else ''))
    run.mkdir(parents=True,exist_ok=True)
    config=vars(args);sources=provenance()
    data=Data();model=ORM().cuda()
    assert sum(p.numel() for p in model.parameters())==115230
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    budget=GradientBudget();start=0;best=-1e9;best_step=0;best_metrics={}
    if (run/'last.pt').exists():
        state=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
        if state['config']!=config or state['sources']!=sources:
            raise ValueError('Refuse resume after source/config/data changes')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        budget.__dict__.update(state['budget'])
        start=state['step'];best=state['best'];best_step=state['best_step'];best_metrics=state['best_metrics']
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    began=time.perf_counter();interval=0
    def checkpoint(step):
        return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),budget=budget.__dict__,step=step,
                    config=config,sources=sources,best=best,best_step=best_step,best_metrics=best_metrics,
                    rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                    schedule=dict(warmup=1000,total=args.steps,min_lr=4e-5),smoke=args.smoke)
    def validate(step):
        nonlocal best,best_step,best_metrics
        metrics,images=evaluate(model,data,leave=args.leave,limit=2 if args.smoke else None)
        value=macro(metrics,args.leave)
        if value>best:
            best=value;best_step=step;best_metrics=metrics;save(run/'best.pt',checkpoint(step))
        json_write(run/('val_%06d.json'%step),dict(metrics=metrics,per_image=images,macro=value))
        print(json.dumps(dict(variant=args.variant,step=step,macro=value,best=best,best_step=best_step,val=metrics)),flush=True)
    if start==0:
        save(run/'start.pt',checkpoint(0));validate(0)
    limit=min(args.steps,4) if args.smoke else args.steps
    for step in range(start+1,limit+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        lr=.001*step/1000 if step<=1000 else 4e-5+(.001-4e-5)*.5*(1+math.cos(math.pi*(step-1000)/max(1,args.steps-1000)))
        for group in optimizer.param_groups:group['lr']=lr
        x,t,shifts,ids=data.batch(step-1,args.seed,'cuda',args.leave)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=model(x,components=True)
        with torch.autocast('cuda',enabled=False):
            fid=fidelity(output[0],t,args.variant!='J0')
            eq=equivariance(output,shifts,args.variant) if args.variant in ('J2','J3') else fid.new_zeros(())
            if args.variant in ('J2','J3') and step>5000 and (step==5001 or step%100==0):
                budget.update(fid,eq,model.head[0].parameters())
            weight=budget.weight(step);loss=fid+weight*eq
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step();interval+=1
        if step%100==0 or args.smoke:
            row=dict(step=step,log_mse_ssim=float(fid.detach()),eq=float(eq.detach()),eq_weight=weight,
                     grad_cosine=budget.cosine,grad_fid_ema=budget.fid,grad_eq_ema=budget.eq,
                     grad_norm=float(norm),lr=lr,unique_image_exposures=step*4,supervised_views=step*8,
                     seconds_per_update=(time.perf_counter()-began)/max(interval,1),
                     color_rms=float(output[1].detach().square().mean().sqrt()),detail_rms=float(output[2].detach().square().mean().sqrt()))
            coefficients=torch.nn.functional.interpolate(model.coarse[:,3:],size=x.shape[-2:],mode='bilinear',align_corners=False)
            row['matrix_saturation_fraction']=float((coefficients.tanh().abs()>.99).float().mean())
            row['weighted_gradient_ema_fraction']=weight*budget.eq/max(budget.fid,1e-12) if budget.valid else 0.
            for label,tensor in (('input',x),('output',output[0].detach())):
                row[label+'_edge_energy']=float((tensor[...,1:,:]-tensor[...,:-1,:]).square().mean()+(tensor[...,:,1:]-tensor[...,:,:-1]).square().mean())
            del coefficients
            with (run/'training.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
            print(json.dumps(dict(variant=args.variant,**row)),flush=True)
        if step%1000==0 or step==limit:
            validate(step);began=time.perf_counter();interval=0
        if step%500==0 or step==limit or STOP:
            save(run/'last.pt',checkpoint(step))
            json_write(ROOT/'logs/status.json',dict(variant=args.variant,step=step,total=args.steps,seed=args.seed,
                                                    state='paused' if STOP else 'running',best=best,best_step=best_step))
        if STOP:return
    json_write(run/'complete.json',dict(step=limit,smoke=args.smoke,best=best,best_step=best_step,
                                       best_metrics=best_metrics,checkpoint_sha256=sha(run/'best.pt')))


if __name__=='__main__':main()
