"""Full-forward efficiency, native NR quality, and geometric feature evaluation."""
import argparse
import csv
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from followup_common import ROOT, enhance, load_enhancer, read, selected_weights, sha, status, write_json
from data_local import rgb
from metrics_local import nr_metrics


def profile():
    weights = selected_weights()
    models = {key: load_enhancer(path) for key, path in weights.items()}
    output = {'checkpoint_sha256': {k:sha(p) for k,p in weights.items()},
              'scope':'CUDA batch-1 full FP32 forward including decomposition, interpolation and reconstruction; excludes disk IO',
              'memory_scope':'Increment above the shared resident-model and input allocations',
              'gpu':torch.cuda.get_device_name(), 'sizes': {}}
    query=['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader']
    output['gpu_snapshot_before']=subprocess.run(query,capture_output=True,text=True,check=False).stdout.strip()
    with torch.inference_mode():
        for side in (256, 512):
            status('profiling', side=side, stage='warmup')
            image = torch.rand(1,3,side,side,device='cuda')
            for _ in range(10):
                for model in models.values():
                    enhance(model, image)
            times = {key: [] for key in models}
            peaks = {key: 0 for key in models}
            for repeat in range(100):
                for key in (('A0','A1') if repeat%2==0 else ('A1','A0')):
                    torch.cuda.synchronize()
                    resident = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    result = enhance(models[key], image)
                    end.record()
                    torch.cuda.synchronize()
                    times[key].append(start.elapsed_time(end))
                    peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated()-resident)
                    del result
            output['sizes'][str(side)] = {key:dict(p50_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),
                                                    extra_peak_mib=peaks[key]/2**20,
                                                    parameters=sum(p.numel() for p in models[key].parameters()))
                                               for key,values in times.items()}
    output['gpu_snapshot_after']=subprocess.run(query,capture_output=True,text=True,check=False).stdout.strip()
    write_json(ROOT/'reports/followup/efficiency.json', output)


def predict_numpy(model, image):
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2,0,1)[None].cuda().float()/255
    with torch.inference_mode():
        result = enhance(model, tensor)[0].permute(1,2,0).cpu().numpy()
    return result


def native_nr():
    import pyiqa
    niqe = pyiqa.create_metric('niqe', device='cuda')
    weights = selected_weights()
    for method in ('raw','A0','A1'):
        model = None if method=='raw' else load_enhancer(weights[method])
        for dataset in ('U45','C60'):
            directory = ROOT/'tests_native'/dataset/method
            if (directory/'summary.json').exists():
                continue
            directory.mkdir(parents=True,exist_ok=True)
            with (ROOT/'manifests'/dataset/'test.csv').open(encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            records = []
            for index,row in enumerate(rows):
                image = np.asarray(rgb(row['input']))
                prediction = image.astype(np.float32)/255 if model is None else predict_numpy(model,image)
                scores = nr_metrics(prediction)
                tensor = torch.from_numpy(np.ascontiguousarray(prediction)).permute(2,0,1)[None].cuda()
                with torch.inference_mode():
                    scores['niqe_pyiqa'] = float(niqe(tensor))
                records.append(dict(id=row['id'],height=image.shape[0],width=image.shape[1],**scores))
                status('native_testing',dataset=dataset,method=method,image=index+1,total=len(rows))
            with (directory/'per_image.csv').open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(records[0]))
                writer.writeheader(); writer.writerows(records)
            write_json(directory/'summary.json',dict(count=len(records),mean={k:float(np.mean([r[k] for r in records])) for k in scores},
                                                      protocol='Native image size, full-resolution coefficient prediction, FP32, floating RGB',
                                                      checkpoint_sha256=sha(weights[method]) if model is not None else None))
        del model
        torch.cuda.empty_cache()


def feature_metrics(image_a, image_b, homography, max_features=512):
    sift=cv2.SIFT_create(nfeatures=max_features)
    to_gray=lambda image:cv2.cvtColor(np.rint(image*255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    ka,da=sift.detectAndCompute(to_gray(image_a),None)
    kb,db=sift.detectAndCompute(to_gray(image_b),None)
    ka=sorted(enumerate(ka),key=lambda pair:pair[1].response,reverse=True)[:max_features]
    kb=sorted(enumerate(kb),key=lambda pair:pair[1].response,reverse=True)[:max_features]
    points_a=np.array([point.pt for _,point in ka],dtype=np.float32).reshape(-1,2)
    points_b=np.array([point.pt for _,point in kb],dtype=np.float32).reshape(-1,2)
    warped=cv2.perspectiveTransform(points_a[None],homography)[0] if len(ka) else points_a
    height,width=image_b.shape[:2]
    valid=(warped[:,0]>=0)&(warped[:,0]<width)&(warped[:,1]>=0)&(warped[:,1]<height)
    repeatable=0
    if len(kb) and valid.any():
        neighbors=cKDTree(points_b).query_ball_point(warped[valid],r=3)
        source_indices=[]
        target_indices=[]
        for source_index,targets in enumerate(neighbors):
            source_indices.extend([source_index]*len(targets))
            target_indices.extend(targets)
        adjacency=csr_matrix((np.ones(len(source_indices)),(source_indices,target_indices)),
                             shape=(int(valid.sum()),len(kb)))
        assignment=maximum_bipartite_matching(adjacency,perm_type='column')
        repeatable=int((assignment>=0).sum())
    matches=[]
    if len(ka)>=2 and len(kb)>=2:
        da=np.asarray([da[i] for i,_ in ka]); db=np.asarray([db[i] for i,_ in kb])
        matcher=cv2.BFMatcher(cv2.NORM_L2)
        forward=matcher.knnMatch(da,db,k=2)
        reverse={m.queryIdx:m.trainIdx for pair in matcher.knnMatch(db,da,k=2) if len(pair)==2 for m,n in [pair] if m.distance<0.75*n.distance}
        matches=[m for pair in forward if len(pair)==2 for m,n in [pair] if m.distance<0.75*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
    errors=np.array([np.linalg.norm(warped[m.queryIdx]-points_b[m.trainIdx]) for m in matches])
    inliers=0
    if len(matches)>=4:
        _,mask=cv2.findHomography(np.asarray([points_a[m.queryIdx] for m in matches]),np.asarray([points_b[m.trainIdx] for m in matches]),cv2.RANSAC,3.0)
        inliers=int(mask.sum()) if mask is not None else 0
    return dict(keypoints_a=len(ka),keypoints_b=len(kb),valid_a=int(valid.sum()),repeatability=repeatable/max(int(valid.sum()),1),
                mutual_matches=len(matches),correct_matches=int((errors<=3).sum()),
                correct_match_rate=float((errors<=3).sum()/max(len(matches),1)),
                ransac_inlier_rate=inliers/max(len(matches),1),
                reprojection_mean_px=float(errors.mean()) if len(errors) else None)


def keypoints():
    models={key:load_enhancer(path) for key,path in selected_weights().items()}
    records=[]
    for dataset in ('UIEB','U45','C60'):
        inputs=np.load(ROOT/'cache'/dataset/'test_input.npy',mmap_mode='r')
        for index,image in enumerate(inputs):
            for transform in ('shift_1px','rotate_scale'):
                homography=np.eye(3,dtype=np.float32)
                if transform=='shift_1px':
                    homography[0,2]=1
                else:
                    homography[:2]=cv2.getRotationMatrix2D((127.5,127.5),7,0.95)
                warped=cv2.warpPerspective(image,homography,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                for method in ('raw','A0','A1'):
                    first=image.astype(np.float32)/255 if method=='raw' else predict_numpy(models[method],image)
                    second=warped.astype(np.float32)/255 if method=='raw' else predict_numpy(models[method],warped)
                    scores=feature_metrics(first,second,homography)
                    aligned=cv2.warpPerspective(first,homography,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                    scores['shift_equivariance_mse']=float(np.mean((aligned[4:-4,4:-4]-second[4:-4,4:-4])**2))
                    records.append(dict(dataset=dataset,index=index,transform=transform,method=method,**scores))
            status('keypoint_testing',dataset=dataset,image=index+1,total=len(inputs))
    directory=ROOT/'reports/followup'
    with (directory/'keypoints.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    grouped={}
    for row in records:
        key='/'.join((row['dataset'],row['transform'],row['method']))
        grouped.setdefault(key,[]).append(row)
    means={key:{metric:float(np.mean([row[metric] for row in rows if row[metric] is not None]))
                for metric in ('repeatability','correct_match_rate','ransac_inlier_rate','correct_matches','keypoints_a','keypoints_b','shift_equivariance_mse')}
           for key,rows in grouped.items()}
    write_json(directory/'keypoints.json',dict(protocol='256x256; SIFT maximum K=512 per image; actual available counts reported; mutual Lowe ratio 0.75; geometry tolerance 3px',
                                              interpretation='Known synthetic homographies, not actual stereo/video ground truth',mean=means))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('profile','native','keypoints'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    (ROOT/'reports/followup').mkdir(parents=True,exist_ok=True)
    {'profile':profile,'native':native_nr,'keypoints':keypoints}[args.task]()

