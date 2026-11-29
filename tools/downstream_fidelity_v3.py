"""Locked UIEB V3 weights in native DUO fixed-detector and 256px SIFT tests."""
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_fidelity_v3 import deployment_model
from orm_model import pad_grid
from runtime_local import sha, write_json
from assess_followup import feature_metrics
from detection_local import configure, evaluate

REPORT = ROOT/'reports/fidelity_v3'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def selected():
    candidate = read(REPORT/'pilot_selection.json')['candidate']
    result = {}
    for variant in ('P0', candidate):
        path = ROOT/'runs_fidelity_v3/UIEB'/variant/'best_deploy.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['config'].get('smoke'):
            raise ValueError('Smoke weights')
        model = deployment_model(saved['config']).cuda().eval()
        model.load_state_dict(saved['model'], strict=True)
        result[variant] = (model, path)
    return result


def predict(model, image):
    x = torch.from_numpy(np.array(image, copy=True, order='C')).permute(2,0,1)[None].cuda().float()/255
    h,w = x.shape[-2:]
    with torch.inference_mode():
        result = model(pad_grid(x))[..., :h, :w].float().clamp(0,1)
    return result[0].permute(1,2,0).cpu().numpy()


def keypoints(models):
    methods = ('raw', *models.keys())
    records = []
    for dataset in ('UIEB','U45','C60'):
        images = np.load(ROOT/'cache'/dataset/'test_input.npy', mmap_mode='r')
        for index, image in enumerate(images):
            for transform in ('shift_1px','rotate_scale'):
                matrix = np.eye(3, dtype=np.float32)
                if transform=='shift_1px':
                    matrix[0,2] = 1
                else:
                    matrix[:2] = cv2.getRotationMatrix2D((127.5,127.5),7,.95)
                warped = cv2.warpPerspective(image,matrix,(256,256),flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REFLECT_101)
                for method in methods:
                    first = image.astype(np.float32)/255 if method=='raw' else predict(models[method][0],image)
                    second = warped.astype(np.float32)/255 if method=='raw' else predict(models[method][0],warped)
                    score = feature_metrics(first,second,matrix)
                    aligned = cv2.warpPerspective(first,matrix,(256,256),flags=cv2.INTER_LINEAR,
                                                  borderMode=cv2.BORDER_REFLECT_101)
                    score['shift_equivariance_mse'] = float(np.mean((aligned[4:-4,4:-4]-second[4:-4,4:-4])**2))
                    records.append({'dataset':dataset,'index':index,'transform':transform,
                                    'method':method,**score})
            if (index+1)%10==0 or index+1==len(images):
                print(f'SIFT {dataset} {index+1}/{len(images)}',flush=True)
    with (REPORT/'keypoints.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    summary={}
    for dataset in ('UIEB','U45','C60'):
        for transform in ('shift_1px','rotate_scale'):
            for method in methods:
                group=[row for row in records if row['dataset']==dataset and row['transform']==transform and row['method']==method]
                summary[f'{dataset}/{transform}/{method}']={key:float(np.mean([r[key] for r in group]))
                    for key in ('repeatability','correct_match_rate','correct_matches','keypoints_a','shift_equivariance_mse')}
    write_json(REPORT/'keypoint_summary.json', {'protocol':'SIFT max512, known 1px shift and 7deg/0.95 scale, mutual Lowe 0.75, 3px geometry',
                                                'weights':{k:sha(p) for k,(_,p) in models.items()},
                                                'mean':summary})


def export_test_view(method, model, checkpoint):
    source = read(ROOT/'detection_data/manifest.json')
    rows = [row for row in source['rows'] if row['split']=='test']
    folder = ROOT/'detection_data'/('v3_'+method)
    image_dir = folder/'images/test'
    label_dir = folder/'labels/test'
    image_dir.mkdir(parents=True,exist_ok=True)
    label_dir.mkdir(parents=True,exist_ok=True)
    marker = folder/'export_complete.json'
    if marker.exists():
        old=read(marker)
        if old['checkpoint_sha256'] != sha(checkpoint) or old['count'] != len(rows):
            raise ValueError(f'Existing DUO view mismatch: {method}')
        if len(list(image_dir.glob('*.jpg'))) == len(rows):
            return folder
    for index,row in enumerate(rows):
        destination=image_dir/(row['key']+'.jpg')
        if not destination.exists():
            if shutil.disk_usage(ROOT).free < 8*1024**3:
                raise OSError('Less than 8 GiB free for DUO test export')
            with Image.open(row['source']) as opened:
                image=np.asarray(opened.convert('RGB'))
            result=predict(model,image)
            out=np.rint(result*255).astype(np.uint8)
            temporary=destination.with_suffix('.tmp')
            Image.fromarray(out).save(temporary,format='JPEG',quality=95,subsampling=0)
            temporary.replace(destination)
            del image,result,out
        label=label_dir/(row['key']+'.txt')
        if not label.exists():
            shutil.copyfile(ROOT/'detection_data/raw/labels/test'/label.name,label)
        if (index+1)%25==0 or index+1==len(rows):
            print(f'DUO {method} {index+1}/{len(rows)}',flush=True)
    raw_data=yaml.safe_load((ROOT/'detection_data/raw/dataset.yaml').read_text(encoding='utf-8'))
    data={'path':str(folder),'train':'images/test','val':'images/test','test':'images/test',
          'names':raw_data['names']}
    (folder/'dataset.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    write_json(marker,{'count':len(rows),'checkpoint_sha256':sha(checkpoint),
                       'raw_manifest_sha256':sha(ROOT/'detection_data/manifest.json'),
                       'protocol':'native RGB, JPEG quality95 subsampling0, unchanged DUO test labels'})
    return folder


def detector(models):
    configure()
    source = read(ROOT/'reports/followup/detection.json')
    results={'fixed_n_raw':source['fixed_n_raw'],'transfer_s_raw':source['transfer_s_raw']}
    items=list(models.items())
    first_state=items[0][1][0].state_dict()
    second_state=items[1][1][0].state_dict()
    same_weights=first_state.keys()==second_state.keys() and all(
        torch.equal(first_state[key],second_state[key]) for key in first_state)
    for index,(method,(model,checkpoint)) in enumerate(items):
        if index==1 and same_weights:
            for protocol in ('fixed_n','transfer_s'):
                results[protocol+'_'+method]={**results[protocol+'_'+items[0][0]],
                                               'equivalent_to':items[0][0],
                                               'enhancer_checkpoint_sha256':sha(checkpoint)}
            write_json(REPORT/'detection.json',results)
            print(f'DUO {method}: exact same model tensors as {items[0][0]}, reused identical predictions',flush=True)
            continue
        export_test_view(method,model,checkpoint)
        key='v3_'+method
        results['fixed_n_'+method]=evaluate(ROOT/'detection_runs/v8n_raw/weights/best.pt',key,'v3_fixed_n_'+method)
        results['transfer_s_'+method]=evaluate(ROOT/'detection_runs/v8s_raw/weights/best.pt',key,'v3_transfer_s_'+method)
        write_json(REPORT/'detection.json',results)
    print(json.dumps({k:v['mAP5095'] for k,v in results.items()},indent=2),flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('keypoints','detector'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    models=selected()
    {'keypoints':keypoints,'detector':detector}[args.task](models)


if __name__=='__main__':
    main()

