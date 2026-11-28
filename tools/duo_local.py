"""Native-size DUO export with immutable common image/annotation identities."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from followup_common import ROOT, enhance, load_enhancer, read, selected_weights, sha, status, write_json

SOURCE = Path('D:/DataSet/DUO/DUO')
DESTINATION = ROOT/'detection_data'


def image_info(item):
    split, row = item
    source = SOURCE/'images'/split/row['file_name']
    with Image.open(source) as opened:
        image = opened.convert('RGB')
        if image.size != (row['width'],row['height']):
            raise ValueError(f'COCO/image dimensions mismatch {source}')
        if opened.getexif().get(274,1) != 1:
            raise ValueError(f'Nontrivial EXIF orientation needs annotation review {source}')
        digest = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
    return dict(original_split=split,source=str(source),image_id=row['id'],filename=row['file_name'],
                width=row['width'],height=row['height'],rgb_hash=digest)


def prepare():
    from concurrent.futures import ThreadPoolExecutor
    DESTINATION.mkdir(parents=True,exist_ok=True)
    marker = DESTINATION/'manifest.json'
    if marker.exists():
        saved=read(marker)
        actual={key:sha(path) for key,path in selected_weights().items()}
        if saved['enhancer_checkpoint_sha256']!=actual:
            raise ValueError('DUO export was prepared for different enhancement checkpoints')
        return saved
    originals={split:read(SOURCE/'annotations'/f'instances_{split}.json') for split in ('test','train')}
    categories=originals['train']['categories']
    if originals['test']['categories'] != categories:
        raise ValueError('Train/test categories differ')
    category_map={row['id']:index for index,row in enumerate(sorted(categories,key=lambda row:row['id']))}
    with ThreadPoolExecutor(max_workers=4) as executor:
        test=list(executor.map(image_info,(('test',row) for row in originals['test']['images'])))
        train=list(executor.map(image_info,(('train',row) for row in originals['train']['images'])))
    test_hashes={row['rgb_hash'] for row in test}
    removed=[row for row in train if row['rgb_hash'] in test_hashes]
    train=[row for row in train if row['rgb_hash'] not in test_hashes]
    groups=sorted({row['rgb_hash'] for row in train})
    rng=np.random.default_rng(42)
    rng.shuffle(groups)
    validation=set(groups[:max(1,round(len(groups)*0.15))])
    for row in train:
        row['split']='val' if row['rgb_hash'] in validation else 'train'
    for row in test:
        row['split']='test'
    rows=train+test
    annotations={split:{} for split in originals}
    audit={'removed_cross_split_images':removed,'clipped_boxes':0,'ignored_boxes':0,'degenerate_boxes':0,
           'limitations':'Exact decoded RGB grouping; neighboring frames and near-duplicate scenes unverified.'}
    for split,data in originals.items():
        for annotation in data['annotations']:
            annotations[split].setdefault(annotation['image_id'],[]).append(annotation)
    test_coco={'images':originals['test']['images'],'categories':categories,'annotations':[],
               'info':{'description':'DUO fixed common filtered bbox annotations'},'licenses':[]}
    for row in rows:
        width,height=row['width'],row['height']
        labels=[]
        for box in annotations[row['original_split']].get(row['image_id'],[]):
            if box.get('ignore',0) or box.get('iscrowd',0):
                audit['ignored_boxes']+=1
                continue
            x,y,w,h=map(float,box['bbox'])
            x0,y0=max(0.,x),max(0.,y)
            x1,y1=min(float(width),x+w),min(float(height),y+h)
            if x1<=x0 or y1<=y0:
                audit['degenerate_boxes']+=1
                continue
            if (x0,y0,x1-x0,y1-y0)!=(x,y,w,h):
                audit['clipped_boxes']+=1
            labels.append([category_map[box['category_id']],(x0+x1)/2/width,(y0+y1)/2/height,
                           (x1-x0)/width,(y1-y0)/height])
            if row['split']=='test':
                clean={k:v for k,v in box.items() if k!='segmentation'}
                clean.update(bbox=[x0,y0,x1-x0,y1-y0],area=(x1-x0)*(y1-y0),iscrowd=0)
                test_coco['annotations'].append(clean)
        row['labels']=labels
        row['key']=f'{row["image_id"]:06d}'
    for split in ('train','val','test'):
        audit[split]=sum(row['split']==split for row in rows)
    result=dict(rows=rows,categories=categories,category_map=category_map,audit=audit,
                annotation_sha256={key:sha(SOURCE/'annotations'/f'instances_{key}.json') for key in originals},
                enhancer_checkpoint_sha256={key:sha(path) for key,path in selected_weights().items()})
    write_json(DESTINATION/'test_coco.json',test_coco)
    write_json(marker,result)
    return result


def export(method, manifest):
    folder=DESTINATION/method
    model=None if method=='raw' else load_enhancer(selected_weights()[method])
    for number,row in enumerate(manifest['rows']):
        destination=folder/'images'/row['split']/(row['key']+'.jpg')
        label=folder/'labels'/row['split']/(row['key']+'.txt')
        if not destination.exists():
            if shutil.disk_usage(ROOT).free < 8*1024**3:
                raise OSError('Less than 8 GiB free during native DUO export')
            destination.parent.mkdir(parents=True,exist_ok=True)
            with Image.open(row['source']) as opened:
                image=np.array(opened.convert('RGB'))
            if model is not None:
                tensor=torch.from_numpy(image).permute(2,0,1)[None].cuda().float()/255
                with torch.inference_mode():
                    result=enhance(model,tensor)
                if not torch.isfinite(result).all():
                    raise FloatingPointError(row['source'])
                image=np.rint(result[0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                del tensor,result
            temporary=destination.with_suffix('.tmp')
            Image.fromarray(image).save(temporary,format='JPEG',quality=95,subsampling=0)
            temporary.replace(destination)
        with Image.open(destination) as saved:
            if saved.size!=(row['width'],row['height']):
                raise ValueError('Export changed annotation geometry')
        label.parent.mkdir(parents=True,exist_ok=True)
        text='\n'.join(' '.join(str(v) for v in annotation) for annotation in row['labels'])
        label.write_text(text+'\n' if text else '',encoding='utf-8')
        if number%25==0 or number+1==len(manifest['rows']):
            status('duo_export',method=method,image=number+1,total=len(manifest['rows']))
    data={'path':str(folder),'train':'images/train','val':'images/val','test':'images/test',
          'names':{i:category['name'] for i,category in enumerate(sorted(manifest['categories'],key=lambda row:row['id']))}}
    (folder/'dataset.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    write_json(folder/'export_complete.json',dict(count=len(manifest['rows']),method=method,
                                                 checkpoint_sha256=sha(selected_weights()[method]) if method!='raw' else None))
    del model
    torch.cuda.empty_cache()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    manifest=prepare()
    if not args.audit_only:
        for method in ('raw','A0','A1'):
            export(method,manifest)

