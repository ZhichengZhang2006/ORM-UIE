"""Score the frozen raw-image YOLOv8n on the 17 unique DUO interventions."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from .diagnose import STRENGTH, load, rgb8
from .io import checked_rgb, read_json, sha, write_csv, write_json
from .model import components


def label(arm, a, b):
    return "raw" if a == b == 0 else f"{arm}-c{a:g}-d{b:g}"


def generate_ground_truth(frozen, rows):
    categories = sorted(frozen["categories"], key=lambda row: row["id"])
    inverse = {i:category["id"] for i,category in enumerate(categories)}
    annotations = []
    for row in rows:
        height, width = row["height"], row["width"]
        for cat, x, y, w, h in row["labels"]:
            bbox = [(x-w/2)*width, (y-h/2)*height, w*width, h*height]
            annotations.append(dict(id=len(annotations)+1, image_id=row["image_id"],
                                    category_id=inverse[int(cat)], bbox=bbox,
                                    area=bbox[2]*bbox[3], iscrowd=0))
    ground = COCO()
    ground.dataset = dict(info={}, licenses=[], categories=categories, annotations=annotations,
                          images=[dict(id=row["image_id"], width=row["width"],height=row["height"])
                                  for row in rows])
    ground.createIndex()
    return ground, inverse


def score(ground, predictions, label, names, output):
    if predictions:
        detections = ground.loadRes(predictions)
    else:
        detections = COCO()
        detections.dataset = dict(images=ground.dataset["images"],categories=ground.dataset["categories"],annotations=[])
        detections.createIndex()
    result = COCOeval(ground, detections, "bbox")
    result.evaluate()
    result.accumulate()
    result.summarize()
    summary = dict(variant=label, mAP50_95=float(result.stats[0]), AP50=float(result.stats[1]),
                   APsmall=float(result.stats[3]), predictions=len(predictions))
    for index, cat_id in enumerate(result.params.catIds):
        precision = result.eval["precision"][:,:,index,0,-1]
        valid = precision[precision >= 0]
        summary["AP_"+names[cat_id]] = float(valid.mean()) if len(valid) else -1.
    misses = {}
    for item in result.evalImgs:
        if not item or item["aRng"] != result.params.areaRng[1]:
            continue
        count = ((item["gtMatches"][0] == 0) & ~np.asarray(item["gtIgnore"], dtype=bool)).sum()
        image_id = int(item["image_id"])
        misses[image_id] = misses.get(image_id, 0)+int(count)
    write_json(output/f"{label}_small_errors.json",
               sorted((dict(image_id=k, unmatched_small_gt_at_iou50=v) for k,v in misses.items()),
                      key=lambda row:-row["unmatched_small_gt_at_iou50"]))
    write_json(output/f"{label}_predictions.json", predictions)
    return summary


@torch.inference_mode()
def evaluate(args):
    snapshot = read_json(args.snapshot)
    detector_path = args.frozen/"duo-v8n-raw.pt"
    manifest_path = args.frozen/"duo-val.json"
    if sha(detector_path)!=snapshot["checkpoints"]["duo-v8n-raw"]["sha256"] or sha(manifest_path)!=snapshot["duo_val"]["portable_sha256"]:
        raise ValueError("Frozen DUO assets differ from the historical manifest")
    manifest = read_json(manifest_path)
    rows = manifest["rows"][:args.limit or None]
    variants = [("raw",0.,0.), *((arm,a,b) for arm in ("A0","A1")
                                for a in STRENGTH for b in STRENGTH if a or b)]
    directories = {label(*item):args.out/"exports"/label(*item) for item in variants}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    models = {arm:load(args.frozen/f"UIEB-{arm}.pt",
                       snapshot["checkpoints"][f"UIEB-{arm}"]["sha256"],arm) for arm in ("A0","A1")}
    for pos, row in enumerate(rows,1):
        raw = checked_rgb(args.duo/"images"/row["original_split"]/row["filename"], row["rgb_hash"])
        name = f"{row['image_id']:06d}.jpg"
        raw.save(directories["raw"]/name, quality=95, subsampling=0)
        tensor = torch.from_numpy(np.array(raw)).to("cuda").permute(2,0,1)[None].float()/255
        for arm, model in models.items():
            reference, color, detail, _ = components(model,tensor,arm)
            if (reference-tensor-color-detail).abs().max() > 2e-6:
                raise ValueError(f"Residual reconstruction failed on DUO {name}")
            for a in STRENGTH:
                for b in STRENGTH:
                    if a or b:
                        image = (tensor + a*color+b*detail).clamp(0,1)
                        Image.fromarray(rgb8(image)).save(directories[label(arm,a,b)]/name,
                                                          quality=95, subsampling=0)
        if pos%50==0:
            print("DUO export",pos,len(rows),flush=True)
    del models
    detector = YOLO(str(detector_path))
    ground, inverse = generate_ground_truth(manifest,rows)
    names = {cat["id"]:cat["name"] for cat in manifest["categories"]}
    result = []
    for method, directory in directories.items():
        predictions = []
        paths = sorted(directory.glob("*.jpg"))
        if len(paths)!=len(rows):
            raise ValueError(f"Unexpected cached exports in {directory}")
        for start in range(0, len(paths), 8):
            batch_paths = [str(path) for path in paths[start:start+8]]
            outputs = detector.predict(source=batch_paths, batch=8, stream=True, rect=False,
                                       conf=0.001, iou=0.7, max_det=300, imgsz=640, device=0, verbose=False)
            for item in outputs:
                for x0,y0,x1,y1,confidence,category in item.boxes.data.detach().cpu().tolist():
                    predictions.append(dict(image_id=int(Path(item.path).stem),category_id=inverse[int(category)],
                                            bbox=[x0,y0,x1-x0,y1-y0],score=confidence))
        result.append(score(ground,predictions,method,names,args.out))
        print("DUO", result[-1],flush=True)
    base = result[0]
    for row in result:
        for key in ("mAP50_95","AP50","APsmall", *(f"AP_{n}" for n in names.values())):
            row[f"{key}_minus_raw"] = row[key]-base[key]
    write_csv(args.out/"D1_duo_strength_grid.csv",result)
    write_json(args.out/"provenance.json",dict(validation_count=len(rows), detector_sha256=sha(detector_path),
                                              manifest_sha256=sha(manifest_path), geometry="native JPEG 95 4:4:4; YOLO640",
                                              detector_max_det=300,coco_max_dets=[1,10,100],smoke=bool(args.limit)))
    (args.out/"COMPLETE").touch()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen",type=Path,required=True)
    parser.add_argument("--snapshot",type=Path,default=Path("V2_SNAPSHOT.json"))
    parser.add_argument("--duo",type=Path,default=Path("/home/user/UnderWaterDataset/DUO"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--limit",type=int,default=0)
    evaluate(parser.parse_args())

