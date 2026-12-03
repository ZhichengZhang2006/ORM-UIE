import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path(os.environ.get('ORM_DATA_PROJECT',str(ROOT.parent)))
NAMES=('UIEB','LSUI','UFO','EUVP-s','EUVP-d')
FAMILIES=('UIEB','LSUI','UFO','EUVP')
SHIFTS=((1,0),(0,1),(1,1),(2,0),(0,2),(3,0),(0,3))


class Data:
    def __init__(self):
        audit=json.loads((ROOT/'manifests/audit.json').read_text())
        if audit['requires_review']:
            raise ValueError('Perceptual overlap candidates require documented review before training')
        self.indices=audit['train_indices']
        self.arrays={}
        for dataset in (*NAMES,'U45','C60'):
            for split in ('train','val','test') if dataset in NAMES else ('test',):
                self.arrays[dataset,split,'input']=np.load(SOURCE/'cache'/dataset/(split+'_input.npy'),mmap_mode='r')
                if dataset in NAMES:
                    self.arrays[dataset,split,'target']=np.load(SOURCE/'cache'/dataset/(split+'_target.npy'),mmap_mode='r')

    def batch(self,step,seed,device,leave=None):
        rng=np.random.default_rng(seed*1000003+step)
        families=[family for family in FAMILIES if family!=leave]
        selected=[families[(step*4+i)%len(families)] for i in range(4)]
        xs=[];ts=[];shifts=[];identities=[]
        for family in selected:
            dataset=('EUVP-s' if step%2==0 else 'EUVP-d') if family=='EUVP' else family
            index=int(rng.choice(self.indices[dataset]))
            x=np.array(self.arrays[dataset,'train','input'][index],copy=True)
            t=np.array(self.arrays[dataset,'train','target'][index],copy=True)
            flip=bool(rng.integers(2)); rotations=int(rng.integers(4))
            dx,dy=SHIFTS[int(rng.integers(len(SHIFTS)))]; sign=1 if step%2==0 else -1
            dx*=sign;dy*=sign
            for arrays,im in ((xs,x),(ts,t)):
                if flip: im=im[:,::-1]
                im=np.rot90(im,rotations).copy()
                tensor=torch.from_numpy(im).permute(2,0,1).float()/255
                # Match the existing 0..3 augmentation before the new paired shift.
                base_x,base_y=int(rng.integers(4)),int(rng.integers(4))
                # Base geometry must be shared between input and reference.
                if arrays is xs:
                    base=(base_x,base_y)
                else:
                    base_x,base_y=base
                tensor=F.pad(tensor[None],(3,3,3,3),mode='reflect')[0,:,3+base_y:259+base_y,3+base_x:259+base_x]
                padded=F.pad(tensor[None],(3,3,3,3),mode='reflect')[0]
                shifted=padded[:,3+dy:259+dy,3+dx:259+dx]
                arrays.extend((tensor,shifted))
            shifts.append((dx,dy));identities.append((dataset,index))
        return torch.stack(xs).to(device),torch.stack(ts).to(device),shifts,identities
