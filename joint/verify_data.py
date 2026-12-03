"""Verify the remote caches are byte-identical to the audited local arrays."""
import json
from joint.runtime import ROOT,sha,json_write
from joint.data import SOURCE


def main():
    identities=json.loads((ROOT/'manifests/data_identity.json').read_text())
    for relative,digest in identities.items():
        if sha(SOURCE/relative)!=digest:
            raise ValueError('Cached array mismatch: '+relative)
    json_write(ROOT/'results/data_verified.json',dict(arrays=len(identities),source=str(SOURCE),verified=True))
    print('Verified',len(identities),'cached arrays',flush=True)


if __name__=='__main__':main()
