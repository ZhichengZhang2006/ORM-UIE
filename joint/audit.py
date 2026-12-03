"""Audit cross-library exact overlap and enumerate perceptual candidates for review."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('ORM_DATA_PROJECT', str(ROOT.parent)))
NAMES = ('UIEB','LSUI','UFO','EUVP-s','EUVP-d','U45','C60')


def main():
    out=ROOT/'manifests'
    out.mkdir(exist_ok=True)
    records=[]
    for name in NAMES:
        for split in ('train','val','test') if name not in ('U45','C60') else ('test',):
            file=SOURCE/'manifests'/name/(split+'.csv')
            with file.open(encoding='utf-8-sig') as stream:
                rows=list(csv.DictReader(stream))
            cache=SOURCE/'cache'/name/(split+'_input.npy')
            inputs=np.load(cache,mmap_mode='r')
            targets=np.load(SOURCE/'cache'/name/(split+'_target.npy'),mmap_mode='r') if name not in ('U45','C60') else None
            assert len(rows)==len(inputs)
            for index,row in enumerate(rows):
                im=Image.fromarray(inputs[index]).convert('L').resize((32,32),Image.Resampling.BILINEAR)
                block=dctn(np.asarray(im,dtype=float),norm='ortho')[:8,:8].flatten()
                bits=np.packbits(block>np.median(block[1:]))
                records.append(dict(dataset=name,split=split,index=index,id=row['id'],
                                    hashes=[row.get('input_hash',''),row.get('target_hash',''),
                                            hashlib.sha256(inputs[index].tobytes()).hexdigest()]+
                                           ([hashlib.sha256(targets[index].tobytes()).hexdigest()] if targets is not None else []),
                                    phash=bits,thumb=np.asarray(im,dtype=np.float32)/255))
    protected=[r for r in records if r['split']!='train']
    train=[r for r in records if r['split']=='train']
    reserved={value for r in protected for value in r['hashes'] if value}
    exact=[]; candidates=[]
    lookup=np.array([int(i).bit_count() if hasattr(int,'bit_count') else bin(i).count('1') for i in range(256)],dtype=np.uint8)
    hashes=np.stack([r['phash'] for r in protected])
    identity=lambda r:{k:r[k] for k in ('dataset','split','index','id')}
    kept={name:[] for name in NAMES[:5]}
    for r in train:
        if any(v in reserved for v in r['hashes'] if v):
            exact.append(identity(r));continue
        distances=lookup[np.bitwise_xor(hashes,r['phash'])].sum(1)
        for index in np.where(distances<=4)[0]:
            other=protected[index]
            error=float(np.mean(np.abs(r['thumb']-other['thumb'])))
            candidates.append(dict(train=identity(r),protected=identity(other),hamming=int(distances[index]),gray_mae=error))
        kept[r['dataset']].append(r['index'])
    review=out/'perceptual_review.json'
    review.write_text(json.dumps(candidates,indent=2),encoding='utf-8')
    plan={'source_project':str(SOURCE),'exact_train_exclusions':exact,'train_indices':kept,
          'perceptual_candidates':len(candidates),'requires_review':bool(candidates),
          'scope':'Exact original and 256 RGB SHA-256 plus 64-bit pHash candidates at Hamming<=4. No sequence metadata provided.',
          'validation_test_policy':'All validation and test images across libraries and U45/C60 protected from training.'}
    (out/'audit.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print('Exact exclusions',len(exact),'review candidates',len(candidates),flush=True)
    print('Remaining counts',{k:len(v) for k,v in kept.items()},flush=True)


if __name__=='__main__':
    main()
