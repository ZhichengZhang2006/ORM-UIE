"""Frozen-detector native-size DUO validation identity and C/D diagnostics.

Default CPU execution keeps the primary training GPU reserved for J0-J3.
No alpha search and no DUO test access. COCO AP uses maxDets=[1,10,100].
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'vendor'))
config=ROOT/'detector_resources/config/Ultralytics';config.mkdir(parents=True,exist_ok=True)
os.environ['YOLO_CONFIG_DIR']=str(config.parent)
os.environ['YOLO_AUTOINSTALL']='false'
from joint.model import ORM
from joint.runtime import json_write,sha


def encode(image):
    buffer=io.BytesIO()
    Image.fromarray(np.rint(image.clip(0,1)*255).astype(np.uint8)).save(buffer,format='JPEG',quality=95,subsampling=0)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert('RGB'))


def main():
    from ultralytics import YOLO,settings
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    settings.update({'sync':False,'weights_dir':str(ROOT/'detector_resources'),'runs_dir':str(ROOT/'results/detection_runs')})
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',default=str(ROOT/'weights/UIEB_P4.pt'))
    parser.add_argument('--device',default='cpu');parser.add_argument('--limit',type=int);args=parser.parse_args()
    torch.set_num_threads(2)
    model=ORM().to(args.device).eval()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['model'])
    detector=YOLO(str(ROOT/'detector_resources/v8n_raw.pt'))
    resource=ROOT/'duo_validation'
    manifest=json.loads((resource/'manifest.json').read_text());rows=manifest['rows'][:args.limit]
    if any(row['split']!='val' for row in rows):raise ValueError('Validation-only diagnostic')
    predictions={key:[] for key in ('raw_direct','raw_encoded','color','detail','full')}
    ground=dict(images=[],annotations=[],categories=manifest['categories'],info={'description':'DUO validation'},licenses=[]);identity_errors=[]
    directory=ROOT/'results'/('detection_smoke' if args.limit else 'detection_components_'+Path(args.checkpoint).parent.name)
    directory.mkdir(parents=True,exist_ok=True)
    for index,row in enumerate(rows):
        image=np.asarray(Image.open(resource/'images'/row['filename']).convert('RGB'))
        import hashlib
        if hashlib.sha256(str((image.shape[1],image.shape[0])).encode()+image.tobytes()).hexdigest()!=row['rgb_hash']:raise ValueError('DUO decoded image hash mismatch')
        h,w=image.shape[:2];image_id=row['image_id']
        ground['images'].append(dict(id=image_id,width=w,height=h,file_name=row['filename']))
        for category,cx,cy,bw,bh in row['labels']:
            box=[(cx-bw/2)*w,(cy-bh/2)*h,bw*w,bh*h]
            ground['annotations'].append(dict(id=len(ground['annotations'])+1,image_id=image_id,
                       category_id=int(category)+1,bbox=box,area=box[2]*box[3],iscrowd=0))
        source=image.astype(np.float32)/255
        with torch.inference_mode():
            x=torch.from_numpy(np.array(image,copy=True)).permute(2,0,1)[None].to(args.device).float()/255
            padded=F.pad(x,(0,(-w)%4,0,(-h)%4),mode='reflect')
            _,c,d=model(padded,components=True)
            c=c[0,:,:h,:w].permute(1,2,0).cpu().numpy();d=d[0,:,:h,:w].permute(1,2,0).cpu().numpy()
        views={'raw_direct':image,'raw_encoded':encode(source),'color':encode(source+c),
               'detail':encode(source+d),'full':encode(source+c+d)}
        identity_errors.append(float(np.mean(np.abs(views['raw_encoded'].astype(float)-image))/255))
        for method,view in views.items():
            result=detector.predict(np.ascontiguousarray(view[...,::-1]),device=args.device,imgsz=640,conf=.001,
                                    iou=.7,max_det=300,verbose=False,save=False)[0]
            for box,score,cls in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
                predictions[method].append(dict(image_id=image_id,category_id=int(cls)+1,
                           bbox=[float(box[0]),float(box[1]),float(box[2]-box[0]),float(box[3]-box[1])],score=float(score)))
        if (index+1)%25==0 or index+1==len(rows):print('DUO validation',index+1,'/',len(rows),flush=True)
    json_write(directory/'ground_truth.json',ground)
    truth=COCO(str(directory/'ground_truth.json'));scores={}
    for method,values in predictions.items():
        json_write(directory/(method+'_predictions.json'),values)
        if values:
            evaluator=COCOeval(truth,truth.loadRes(values),'bbox')
            evaluator.evaluate();evaluator.accumulate();evaluator.summarize()
            scores[method]=dict(coco_map5095=float(evaluator.stats[0]),coco_map50=float(evaluator.stats[1]))
        else:scores[method]=dict(coco_map5095=0.,coco_map50=0.)
    json_write(directory/'summary.json',dict(mean=scores,images=len(rows),smoke=bool(args.limit),
               enhancement_sha256=sha(args.checkpoint),detector_sha256=sha(ROOT/'detector_resources/v8n_raw.pt'),
               manifest_sha256=sha(resource/'manifest.json'),identity_rgb_mae=float(np.mean(identity_errors)),
               protocol='DUO validation only. Frozen v8n raw-trained, native ORM FP32, RGB round then JPEG95/subsampling0 for all encoded methods, BGR array, identical detector640 letterbox/conf0.001/IoU0.7/maxDet300; COCO maxDets100. Raw_direct skips recompression. C/D mask is diagnostic, not retrained mechanism ablation.'))


if __name__=='__main__':main()
