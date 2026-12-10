"""No-training P4 phase diagnostic on fixed 32 validation images per source."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from joint.model import ORM
from joint.data import SOURCE,NAMES
from joint.objective import overlap
from joint.runtime import ROOT,json_write,sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run");args=parser.parse_args()
    torch.set_num_threads(4)
    records=[];energies=[]
    for name in NAMES:
        path=Path(args.run)/'best.pt' if args.run else ROOT/'weights'/(name+'_P4.pt')
        state=torch.load(path,map_location='cpu',weights_only=False)
        model=ORM().cuda().eval();model.load_state_dict(state['model'])
        images=np.load(SOURCE/'cache'/name/'val_input.npy',mmap_mode='r')
        indices=np.random.default_rng(42).choice(len(images),min(32,len(images)),replace=False)
        with torch.inference_mode():
            for index in indices:
                x=torch.from_numpy(np.array(images[index],copy=True)).permute(2,0,1)[None].cuda().float()/255
                original=model(x,components=True)
                coefficients=F.interpolate(model.coarse[:,3:],size=x.shape[-2:],mode='bilinear',align_corners=False)
                energy=dict(dataset=name,index=int(index),matrix_saturation_fraction=float((coefficients.tanh().abs()>.99).float().mean()))
                for label,tensor in (('color',original[1]),('detail',original[2])):
                    energy[label+'_rms']=float(tensor.square().mean().sqrt())
                for label,tensor in (('input',x),('output',original[0])):
                    energy[label+'_edge_energy']=float((tensor[...,1:,:]-tensor[...,:-1,:]).square().mean()+(tensor[...,:,1:]-tensor[...,:,:-1]).square().mean())
                energies.append(energy)
                del coefficients
                for delta in (1,2,3,4,8):
                    for dx,dy in ((delta,0),(0,delta)):
                        pad=F.pad(x,(8,8,8,8),mode='reflect')
                        shifted=pad[...,8+dy:264+dy,8+dx:264+dx]
                        other=model(shifted,components=True)
                        row=dict(dataset=name,index=int(index),dx=dx,dy=dy,checkpoint_sha256=sha(path))
                        for border in (16,32):
                            for label,a,b in zip(('output','color','detail'),original,other):
                                aa,bb=overlap(a,b,dx,dy,border)
                                row[label+'_mae_border'+str(border)]=float((aa-bb).abs().mean())
                                if label=='output':
                                    row['clipped_output_mae_border'+str(border)]=float((aa.clamp(0,1)-bb.clamp(0,1)).abs().mean())
                        row['color_rms']=float(original[1].square().mean().sqrt())
                        row['detail_rms']=float(original[2].square().mean().sqrt())
                        records.append(row)
        print('phase diagnostic',name,'32 val images complete',flush=True)
    json_write(ROOT/'results'/('correction_energy_'+(Path(args.run).name if args.run else 'P4')+'.json'),dict(records=energies))
    json_write(ROOT/'results'/('equivariance_components_'+(Path(args.run).name if args.run else 'P4')+'.json'),dict(records=records,selection='seed42 fixed32 validation per source; no test-based selection',
               interpretation='Two positive integer translation axes, 16/32 borders. Boundary and global-summary effects remain possible.'))


if __name__=='__main__':main()
