"""Render V3 diagnostic curves and fixed-example crops."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def plot_shifts(root):
    with (root/"D2_shift_profile.csv").open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(8.7,6.2), layout="constrained")
    for ax, field, title in zip(axes.flat, ("clipped_trim32","color_trim32","detail_trim32","coeff_trim32"),
                                ("Clipped output","Color correction","Detail correction","Coefficient fields")):
        for dataset, style in (("UIEB","-"),("LSUI","--")):
            for arm, color, marker in (("A0","#0072B2","o"),("A1","#D55E00","s")):
                profile = []
                for displacement in (1,2,3,4,8):
                    values = [float(r[field]) for r in rows if r["dataset"]==dataset and r["arm"]==arm
                              and int(r["dy"])+int(r["dx"])==displacement]
                    profile.append(sum(values)/len(values))
                ax.plot((1,2,3,4,8),profile,linestyle=style,color=color,marker=marker,label=f"{dataset} {arm}")
        ax.set_title(title,loc="left")
        ax.set_xlabel("Displacement (pixels)")
        ax.set_ylabel("Mean absolute discrepancy")
        ax.set_xticks([1,2,3,4,8])
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(root/"D2_shift_curves.svg")
    plt.close(fig)


def contact_sheet(folder):
    for root in sorted(folder.glob("*/*")):
        out = Image.new("RGB",(3*170+70,3*164+28),"white")
        draw = ImageDraw.Draw(out)
        for i, a in enumerate((0.,.5,1.)):
            draw.text((3,34+i*164),f"color {a:g}",fill="black")
            for j,b in enumerate((0.,.5,1.)):
                if i==0:
                    draw.text((60+j*170,6),f"detail {b:g}",fill="black")
                with Image.open(root/f"0_{a}_{b}.png") as image:
                    crop = image.crop((48,48,208,208))
                out.paste(crop,(60+j*170,27+i*164))
        out.save(root/"center_crop_grid.png")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    plot_shifts(args.directory)
    contact_sheet(args.directory/"samples")

