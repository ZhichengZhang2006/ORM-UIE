"""Atomic state, provenance and strict optimizer-boundary recovery."""
import hashlib
import json
import os
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def json_write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)


def save(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    torch.save(value,temp);os.replace(temp,path)


def provenance():
    files=list((ROOT/'joint').glob('*.py'))+[ROOT/'original_model.py',ROOT/'original_loss.py',ROOT/'fidelity_metrics.py',ROOT/'configs/protocol.json',ROOT/'manifests/audit.json',ROOT/'manifests/data_identity.json']
    return {path.relative_to(ROOT).as_posix():sha(path) for path in sorted(files)}
