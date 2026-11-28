"""Approved fixed-detector, retrained-detector and model-capacity transfer protocols."""
import argparse
import csv
import os
from pathlib import Path

from followup_common import ROOT, read, sha, status, write_json


def configure():
    os.environ['YOLO_CONFIG_DIR']=str(ROOT/'cache/ultralytics')
    os.environ['YOLO_AUTOINSTALL']='false'
    (ROOT/'cache/ultralytics/Ultralytics').mkdir(parents=True,exist_ok=True)
    from ultralytics import settings
    settings.update({'sync':False,'weights_dir':str(ROOT/'weights'),
                     'datasets_dir':str(ROOT/'detection_data'),'runs_dir':str(ROOT/'detection_runs')})


def train(name, model_name, method):
    from ultralytics import YOLO
    directory=ROOT/'detection_runs'/name
    marker=directory/'summary.json'
    weights=ROOT/'weights'/(model_name+'.pt')
    dataset=ROOT/'detection_data'/method/'dataset.yaml'
    if marker.exists():
        saved=read(marker)
        if saved['dataset_sha256']!=sha(dataset) or saved['best_sha256']!=sha(directory/'weights/best.pt'):
            raise ValueError('Completed detector training integrity mismatch')
        return directory/'weights/best.pt'
    epochs=100
    history=directory/'results.csv'
    last=directory/'weights/last.pt'
    with history.open(encoding='utf-8') if history.exists() else __import__('io').StringIO('') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)<epochs:
        model=YOLO(str(last if last.exists() else weights))
        def progress(trainer):
            metrics=trainer.metrics
            status('detector_training',model=name,method=method,epoch=trainer.epoch+1,total=epochs,
                   val_map50=float(metrics.get('metrics/mAP50(B)',0)),
                   val_map5095=float(metrics.get('metrics/mAP50-95(B)',0)),run=str(directory))
        model.add_callback('on_fit_epoch_end',progress)
        status('detector_training',model=name,method=method,epoch=len(rows),total=epochs,run=str(directory))
        if last.exists():
            model.train(resume=True)
        else:
            model.train(data=str(dataset),epochs=epochs,imgsz=640,batch=4,nbs=4,workers=0,device=0,
                        seed=42,deterministic=True,amp=True,optimizer='SGD',lr0=0.01,momentum=0.937,
                        weight_decay=0.0005,cos_lr=True,patience=0,cache=False,
                        project=str(ROOT/'detection_runs'),name=name,exist_ok=True,plots=True)
    with history.open(encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=epochs or not (directory/'weights/best.pt').exists():
        raise ValueError('Incomplete detector training budget')
    write_json(marker,dict(epochs=epochs,dataset_sha256=sha(dataset),pretrained_sha256=sha(weights),
                           best_sha256=sha(directory/'weights/best.pt'),run=str(directory)))
    return directory/'weights/best.pt'


def evaluate(checkpoint, method, name):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    directory=ROOT/'detection_eval'/name
    marker=directory/'summary.json'
    dataset=ROOT/'detection_data'/method/'dataset.yaml'
    if marker.exists():
        old=read(marker)
        if old['checkpoint_sha256']!=sha(checkpoint) or old['dataset_sha256']!=sha(dataset):
            raise ValueError('Existing detector score has a different checkpoint or dataset')
        return old
    status('detector_testing',model=name,method=method,checkpoint=str(checkpoint))
    model=YOLO(str(checkpoint))
    metrics=model.val(data=str(dataset),split='test',imgsz=640,batch=4,workers=0,device=0,
                      conf=0.001,iou=0.7,max_det=300,save_json=True,plots=True,
                      project=str(ROOT/'detection_eval'),name=name,exist_ok=True)
    predictions=read(directory/'predictions.json')
    category_ids=[row['id'] for row in sorted(read(ROOT/'detection_data/manifest.json')['categories'],key=lambda row:row['id'])]
    for prediction in predictions:
        # Ultralytics 8.3.237 exports custom-dataset categories as 1..nc.
        category=prediction['category_id']-1
        if not 0<=category<len(category_ids):
            raise ValueError('Unexpected non-COCO category mapping from YOLO validator')
        prediction['category_id']=category_ids[category]
        prediction['image_id']=int(prediction['image_id'])
    write_json(directory/'predictions_coco.json',predictions)
    ground_truth=COCO(str(ROOT/'detection_data/test_coco.json'))
    if predictions:
        detected=ground_truth.loadRes(predictions)
        evaluator=COCOeval(ground_truth,detected,'bbox')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        statistics=[float(value) if value>=0 else None for value in evaluator.stats]
    else:
        statistics=[0.]*12
    result=dict(checkpoint_sha256=sha(checkpoint),dataset_sha256=sha(dataset),method=method,
                mAP50=float(metrics.box.map50),mAP5095=float(metrics.box.map),
                per_class_AP=[float(value) for value in metrics.box.maps],
                coco_mAP5095=statistics[0],coco_mAP50=statistics[1],coco_APsmall=statistics[3],
                coco_max_dets=[1,10,100],detector_max_det=300,
                count=sum(row['split']=='test' for row in read(ROOT/'detection_data/manifest.json')['rows']),
                protocol='Original-size exported JPEG views; detector letterbox 640; conf 0.001; NMS IoU 0.7; max_det 300')
    write_json(marker,result)
    return result


def run():
    import torch
    import ultralytics
    write_json(ROOT/'reports/followup/detector_environment.json',
               dict(torch=str(torch.__version__),ultralytics=ultralytics.__version__,
                    pretrained_sha256={name:sha(ROOT/'weights'/(name+'.pt')) for name in ('yolov8n','yolov8s')},
                    manifest_sha256=sha(ROOT/'detection_data/manifest.json')))
    raw_n=train('v8n_raw','yolov8n','raw')
    records={}
    for method in ('raw','A0','A1'):
        records['fixed_n_'+method]=evaluate(raw_n,method,'fixed_n_'+method)
    for method in ('A0','A1'):
        checkpoint=train('v8n_'+method,'yolov8n',method)
        records['retrained_n_'+method]=evaluate(checkpoint,method,'retrained_n_'+method)
    records['retrained_n_raw']=records['fixed_n_raw']
    raw_s=train('v8s_raw','yolov8s','raw')
    for method in ('raw','A0','A1'):
        records['transfer_s_'+method]=evaluate(raw_s,method,'transfer_s_'+method)
    write_json(ROOT/'reports/followup/detection.json',records)
    lines=['# DUO 目标检测结果','','原图、A0、A1 的图像 ID、测试标注和原尺寸一致。', '',
           '| 协议 / 输入 | mAP50 | mAP50:95 | COCO APsmall |','|---|---:|---:|---:|']
    for key,value in records.items():
        small=f'{value["coco_APsmall"]:.4f}' if value['coco_APsmall'] is not None else '无有效小目标'
        lines.append(f'| {key} | {value["mAP50"]:.4f} | {value["mAP5095"]:.4f} | {small} |')
    (ROOT/'reports/followup/DETECTION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    os.chdir(ROOT)
    configure()
    run()

