"""Conservatively isolate perceptual-hash groups for from-scratch comparisons."""
import argparse
import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from runtime_local import sha, write_json
from v3_1.prepare import decode

SPLITS = ('train', 'val', 'test')
FIELDS = ('input', 'target')


def groups(rows, codes):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[find(i)] = find(j)

    for field_codes in codes:
        seen, buckets = {}, defaultdict(list)
        for i, code in enumerate(field_codes):
            if code in seen:
                join(i, seen[code])
                continue
            keys = [(j, (code >> offset) & ((1 << width) - 1))
                    for j, (offset, width) in enumerate(((0, 13), (13, 13), (26, 13), (39, 13), (52, 12)))]
            for previous in set(old for k in keys for old in buckets[k]):
                if bin(code ^ previous).count('1') <= 4:
                    join(i, seen[previous])
            for k in keys:
                buckets[k].append(code)
            seen[code] = i
    components = defaultdict(list)
    for i in range(len(rows)):
        components[find(i)].append(i)
    return components.values()


def build(dataset, data_root, output):
    manifests = output / 'manifests' / dataset
    cache = output / 'cache' / dataset
    marker = cache / 'v31_audit.json'
    if marker.exists():
        print(f'{dataset}: scratch split already locked', flush=True)
        return
    manifests.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        with (Path('manifests') / dataset / f'{split}.csv').open(encoding='utf-8') as stream:
            rows.extend((split, i, row) for i, row in enumerate(csv.DictReader(stream)))
    codes = []
    for field in FIELDS:
        values = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for start in range(0, len(rows), 48):
                block = rows[start:start + 48]
                values.extend(code for _, code in pool.map(lambda item: decode(item[2], field, data_root), block))
        codes.append(values)
    keep, membership = defaultdict(list), []
    for component in groups(rows, codes):
        priority = max(SPLITS.index(rows[i][0]) for i in component)
        signature = '\n'.join(sorted(rows[i][2]['input_hash'] for i in component))
        group_id = hashlib.sha256(signature.encode()).hexdigest()[:20]
        for i in component:
            split, index, row = rows[i]
            retained = SPLITS.index(split) == priority
            membership.append(dict(split=split, id=row['id'], proxy_group=group_id, retained=retained))
            if retained:
                keep[split].append((index, row))
    summary = {}
    for split in SPLITS:
        items = sorted(keep[split])
        if not items:
            raise ValueError(f'No {dataset}/{split} images after filtering')
        indices, records = zip(*items)
        path = manifests / f'{split}.csv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        for field in FIELDS:
            filename = f'{split}_{field}.npy'
            original = np.load(Path('cache') / dataset / filename, mmap_mode='r')
            array = np.lib.format.open_memmap(cache / filename, mode='w+', dtype=np.uint8,
                                             shape=(len(indices), *original.shape[1:]))
            for begin in range(0, len(indices), 64):
                batch = indices[begin:begin + 64]
                array[begin:begin + len(batch)] = original[list(batch)]
            array.flush()
            del array
        summary[split] = {'manifest_sha256': sha(path), 'count': len(records),
                          'removed': sum(r['split'] == split and not r['retained'] for r in membership)}
    write_json(manifests / 'group_membership.json', membership)
    write_json(marker, {'dataset': dataset, 'splits': summary, 'rgb_hashes_verified': True,
                        'scene_ids': 'Perceptual-hash proxy; source scene/video IDs unavailable',
                        'policy': 'Connected components for input and target dHash distance <=4. '
                                  'Keep the highest-priority split in each component: test > val > train.'})
    print(dataset, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('datasets', nargs='+')
    args = parser.parse_args()
    for dataset in args.datasets:
        build(dataset, args.data, args.out)
