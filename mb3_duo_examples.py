"""Produce native-JPEG DUO examples ranked by additional unmatched small GT."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw
from multiband_v3.io import read_csv, read_json, write_json


def misses(folder, method):
    path = folder / f"{method}_small_errors.json"
    return {row["image_id"]:row["unmatched_small_gt_at_iou50"] for row in read_json(path)}


def view(path, labels, title):
    with Image.open(path) as source:
        im = source.convert("RGB")
    draw = ImageDraw.Draw(im)
    width, height = im.size
    for cls,x,y,w,h in labels:
        if w*h*width*height < 32**2:
            draw.rectangle(((x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height),
                           outline="#ffcf00",width=2)
    im.thumbnail((620,390))
    canvas = Image.new("RGB",(640,422),"white")
    canvas.paste(im,((640-im.width)//2,30))
    ImageDraw.Draw(canvas).text((10,10),title,fill="black")
    return canvas


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--manifest",type=Path,required=True)
    args=parser.parse_args()
    folder=args.folder
    labels={item["image_id"]:item["labels"] for item in read_json(args.manifest)["rows"]}
    raw=misses(folder,"raw")
    rows=read_csv(folder/"D1_duo_strength_grid.csv")
    leaders=["A0-c1-d1","A1-c1-d1",
             max(rows[1:],key=lambda row:float(row["mAP50_95"]))["variant"]]
    created=[]
    for method in dict.fromkeys(leaders):
        candidate=misses(folder,method)
        ranked=sorted(labels,key=lambda i:(candidate.get(i,0)-raw.get(i,0),candidate.get(i,0)),reverse=True)
        for rank, image_id in enumerate(ranked[:4],1):
            name=f"{image_id:06d}.jpg"
            panels=[view(folder/"exports"/tag/name,labels[image_id],f"{tag}, unmatched small GT {issue.get(image_id,0)}")
                    for tag,issue in (("raw",raw),(method,candidate))]
            example=Image.new("RGB",(1280,422),"white")
            for col, panel in enumerate(panels):
                example.paste(panel,(col*640,0))
            filename=f"{method}-{rank}-{image_id}.png"
            output=folder/"small_examples"
            output.mkdir(exist_ok=True)
            example.save(output/filename)
            created.append(dict(file=filename,case=method,image_id=image_id))
    write_json(folder/"small_examples/index.json",created)


if __name__=="__main__":
    main()

