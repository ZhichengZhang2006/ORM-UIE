"""Known-transform SIFT diagnostics with a shared point count across methods/views.

Validation images only. Runs on CPU to avoid competing with formal GPU training.
"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from joint.data import SOURCE,NAMES
from joint.model import ORM
from joint.runtime import ROOT,sha,json_write


def features(image,homography,second):
    gray=cv2.cvtColor(np.rint(image.clip(0,1)*255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    points,descriptors=cv2.SIFT_create(nfeatures=512).detectAndCompute(gray,None)
    positions=np.array([p.pt for p in points],dtype=np.float32).reshape(-1,2)
    if not len(positions):return positions,np.empty((0,128),np.float32)
    mapped=cv2.perspectiveTransform(positions[None],np.linalg.inv(homography) if second else homography)[0]
    valid=((positions>=16)&(positions<240)).all(1)&((mapped>=16)&(mapped<240)).all(1)
    indices=sorted(np.where(valid)[0],key=lambda i:points[i].response,reverse=True)[:512]
    return positions[indices],descriptors[indices]


def metrics(a,b,h):
    pa,da=a;pb,db=b
    wa=cv2.perspectiveTransform(pa[None],h)[0] if len(pa) else pa
    repeatable=0
    if len(pa) and len(pb):
        neighbors=cKDTree(pb).query_ball_point(wa,r=3)
        ij=[(i,j) for i,js in enumerate(neighbors) for j in js]
        row=[i for i,j in ij];col=[j for i,j in ij]
        adjacency=csr_matrix((np.ones(len(ij)),(row,col)),shape=(len(pa),len(pb)))
        repeatable=int((maximum_bipartite_matching(adjacency,perm_type='column')>=0).sum())
    matches=[]
    if len(pa)>=2 and len(pb)>=2:
        matcher=cv2.BFMatcher(cv2.NORM_L2)
        reverse={m.queryIdx:m.trainIdx for pair in matcher.knnMatch(db,da,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance}
        matches=[m for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
    correct=[m for m in matches if np.linalg.norm(wa[m.queryIdx]-pb[m.trainIdx])<=3]
    cells={tuple(np.clip(((pa[m.queryIdx]-16)/224*8).astype(int),0,7)) for m in correct}
    return dict(points_a=len(pa),points_b=len(pb),repeatability=repeatable/max(len(pa),1),
                matches=len(matches),correct_matches=len(correct),correct_match_rate=len(correct)/max(len(matches),1),
                correct_match_grid_coverage=len(cells)/64.)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runs',nargs='*',default=[]);args=parser.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(2)
    records=[];weights={}
    for dataset in NAMES:
        models={}
        paths={'P4':ROOT/'weights'/(dataset+'_P4.pt')}
        paths.update({Path(run).name:Path(run)/'best.pt' for run in args.runs})
        for name,path in paths.items():
            model=ORM().eval();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
            models[name]=model;weights[dataset+'/'+name]=sha(path)
        images=np.load(SOURCE/'cache'/dataset/'val_input.npy',mmap_mode='r')
        indices=np.random.default_rng(42).choice(len(images),min(32,len(images)),replace=False)
        for index in indices:
            image=np.array(images[index],copy=True)
            for transform in ('shift_1px','rotate_scale'):
                h=np.eye(3,dtype=np.float32)
                if transform=='shift_1px':h[0,2]=1
                else:h[:2]=cv2.getRotationMatrix2D((127.5,127.5),7,.95)
                warped=cv2.warpPerspective(image,h,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                source=np.stack((image,warped)).astype(np.float32)/255
                views={'raw':source}
                with torch.inference_mode():
                    x=torch.from_numpy(source).permute(0,3,1,2)
                    for name,model in models.items():views[name]=model(x).clamp(0,1).permute(0,2,3,1).numpy()
                all_features={name:(features(pair[0],h,False),features(pair[1],h,True)) for name,pair in views.items()}
                count=min(256,*(len(v[0]) for pair in all_features.values() for v in pair))
                for method,pair in all_features.items():
                    for protocol in ('fixed_common','max512'):
                        selected=tuple((v[0][:count],v[1][:count]) for v in pair) if protocol=='fixed_common' else pair
                        records.append(dict(dataset=dataset,index=int(index),transform=transform,method=method,protocol=protocol,
                                            common_k=count,insufficient_common_points=count<16,**metrics(*selected,h)))
        print('SIFT equal-count validation complete',dataset,flush=True)
    json_write(ROOT/'results'/('keypoints_fixed_count'+('_joint' if args.runs else '_P4')+'.json'),
               dict(records=records,checkpoint_sha256=weights,scope='Fixed seed42 validation 32/source. SIFT response-ranked, common K<=256 across all methods and both views; border16; mutual Lowe0.75; known-transform3px, coverage8x8. Counts<16 retained and flagged. No RANSAC ground truth.'))


if __name__=='__main__':main()
