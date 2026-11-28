"""Compatibility checks for native restoration, SIFT geometry and the detector API."""
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from followup_common import ROOT, enhance, load_enhancer, read, selected_weights, write_json
from assess_followup import feature_metrics


def main():
    torch.set_num_threads(2)
    report={}
    weights=selected_weights()
    for method,path in weights.items():
        model=load_enhancer(path)
        with torch.inference_mode():
            prediction=enhance(model,torch.rand(1,3,63,91,device='cuda'))
        assert prediction.shape==(1,3,63,91) and torch.isfinite(prediction).all()
        report[method+'_native_shape']=list(prediction.shape)
        del model,prediction
    image=np.load(ROOT/'cache/UIEB/val_input.npy',mmap_mode='r')[0].astype(np.float32)/255
    identity=feature_metrics(image,image,np.eye(3,dtype=np.float32))
    assert identity['keypoints_a']>4 and identity['repeatability']==1 and identity['correct_match_rate']==1
    report['sift_identity']=identity
    from detection_local import configure
    configure()
    from ultralytics import YOLO
    source=Path('D:/DataSet/DUO/DUO')
    annotations=read(source/'annotations/instances_train.json')
    fixture=ROOT/'runs_smoke/detector_data'
    for split,indices in (('train',(0,1)),('val',(2,3))):
        for index in indices:
            record=annotations['images'][index]
            image_path=fixture/'images'/split/record['file_name']
            label_path=(fixture/'labels'/split/record['file_name']).with_suffix('.txt')
            image_path.parent.mkdir(parents=True,exist_ok=True)
            label_path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/'images/train'/record['file_name'],image_path)
            labels=[]
            for annotation in annotations['annotations']:
                if annotation['image_id']!=record['id'] or annotation.get('ignore',0) or annotation.get('iscrowd',0):
                    continue
                x,y,width,height=annotation['bbox']
                labels.append([annotation['category_id']-1,(x+width/2)/record['width'],
                               (y+height/2)/record['height'],width/record['width'],height/record['height']])
            label_path.write_text('\n'.join(' '.join(map(str,line)) for line in labels)+'\n',encoding='utf-8')
    data={'path':str(fixture),'train':'images/train','val':'images/val','test':'images/val',
          'names':{i:item['name'] for i,item in enumerate(annotations['categories'])}}
    dataset=fixture/'dataset.yaml'
    dataset.write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    detector=YOLO(str(ROOT/'weights/yolov8n.pt'))
    detector.train(data=str(dataset),epochs=1,imgsz=640,batch=2,nbs=2,workers=0,device=0,
                   seed=42,optimizer='SGD',amp=True,cache=False,plots=False,val=True,
                   project=str(ROOT/'runs_smoke'),name='detector_gpu_check',exist_ok=True)
    metric=detector.val(data=str(dataset),imgsz=640,batch=2,workers=0,device=0,save_json=True,
                        project=str(ROOT/'runs_smoke'),name='detector_score_check',exist_ok=True,plots=False)
    report['detector_training_validation_api']=True
    report['smoke_only']=True
    report['formal_epochs']=100
    write_json(ROOT/'reports/followup_integration.json',report)
    print(report)


if __name__=='__main__':
    main()

