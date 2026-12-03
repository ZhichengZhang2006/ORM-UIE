"""One frozen shared checkpoint across five test sets plus U45/C60."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from joint.model import ORM
from joint.data import Data,NAMES,SOURCE
from joint.runtime import ROOT,sha,json_write
from metrics_local import paired_metrics,nr_metrics


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run');args=parser.parse_args()
    run=Path(args.run);state=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    if state['smoke'] or state['config']['steps']!=60000:
        raise ValueError('Formal evaluation requires a frozen 60k-step run')
    complete=__import__('json').loads((run/'complete.json').read_text())
    if complete['step']!=60000:raise ValueError('Incomplete budget')
    model=ORM().cuda().eval();model.load_state_dict(state['model'])
    data=Data();rows=[]
    torch.set_num_threads(4)
    with torch.inference_mode():
        for name in (*NAMES,'U45','C60'):
            with (SOURCE/'manifests'/name/'test.csv').open(encoding='utf-8') as stream:ids=list(csv.DictReader(stream))
            for index,image in enumerate(data.arrays[name,'test','input']):
                x=torch.from_numpy(np.array(image,copy=True)).permute(2,0,1)[None].cuda().float()/255
                y=model(x)[0].clamp(0,1).permute(1,2,0).cpu().numpy()
                scores=nr_metrics(y)
                if name in NAMES:scores.update(paired_metrics(y,np.asarray(data.arrays[name,'test','target'][index],dtype=np.float32)/255))
                rows.append(dict(dataset=name,id=ids[index]['id'],**scores))
    directory=ROOT/'results'/run.name;directory.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (directory/'quality_per_image.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    summary={}
    for name in (*NAMES,'U45','C60'):
        values=[row for row in rows if row['dataset']==name]
        summary[name]={k:float(np.mean([r[k] for r in values])) for k in values[0] if k not in ('dataset','id')}
    json_write(directory/'quality.json',dict(checkpoint_sha256=sha(run/'best.pt'),shared_weight=True,step=state['step'],mean=summary))


if __name__=='__main__':main()
