"""Build a small report from the frozen diagnostic and completed run summaries."""
import argparse
from pathlib import Path

from multiband_v3.io import read_csv, read_json


def group(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[field] for field in key), []).append(row)
    return groups


def diagnostics(root):
    table = ["## 冻结权重诊断", ""]
    if not (root/"diagnostics/COMPLETE").exists():
        return table + ["正在运行。", ""]
    directory = root/"diagnostics"
    data = read_csv(directory/"D1_strength_grid.csv")
    fits = group(read_csv(directory/"D3_box_fit.csv"), ("dataset","arm"))
    table += ["PSNR 与 SIFT 结果来自同一批验证图。参考拟合为诊断量。", "",
              "| 数据 | 权重 | 完整 PSNR | 九宫格最佳 PSNR（颜色，细节） | 32×32 参考拟合 PSNR | 完整一像素 SIFT 重复率 |",
              "|---|---|---:|---|---:|---:|"]
    for (dataset,arm), rows in group(data, ("dataset","arm")).items():
        full = next(row for row in rows if row["alpha_color"]==row["alpha_detail"]=="1.0")
        best = max(rows, key=lambda row: float(row["psnr"]))
        bound = next(row for row in fits[(dataset,arm)] if row["block"]=="32")
        table.append(f"| {dataset} | {arm} | {float(full['psnr']):.4f} | {float(best['psnr']):.4f} "
                     f"({best['alpha_color']}, {best['alpha_detail']}) | {float(bound['psnr']):.4f} | {float(full['repeatability']):.4f} |")
    table += [""]
    if (root/"duo/COMPLETE").exists():
        data = read_csv(root/"duo/D1_duo_strength_grid.csv")
        raw = data[0]
        assert raw["variant"]=="raw"
        table += ["| DUO 方案 | COCO mAP50:95 | APsmall |","|---|---:|---:|"]
        chosen = [raw] + [row for row in data if row["variant"].endswith("c1-d1")]
        table += [f"| {row['variant']} | {100*float(row['mAP50_95']):.2f}% | {100*float(row['APsmall']):.2f}% |" for row in chosen]
        best = max(data[1:],key=lambda row:float(row["mAP50_95"]))
        table += [f"| 最佳增强强度 {best['variant']} | {100*float(best['mAP50_95']):.2f}% | {100*float(best['APsmall']):.2f}% |",""]
    else:
        table += ["DUO 冻结检测结果待运行。",""]
    return table


def training(root):
    table = ["## 步数匹配训练","",
             "| 数据 | 组别 | 更新数 | 最佳步 | PSNR | SSIM | ΔE00 | 位移 MAE | SIFT 重复率 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for file in sorted(root.glob("training/*/*/summary.json")):
        run = read_json(file)
        if not (file.parent/"COMPLETE").exists():
            continue
        table.append(f"| {run['dataset']} | {run['arm']} | {run['completed_updates']} | {run['best_step']} | "
                     f"{run['psnr']:.4f} | {run['ssim']:.5f} | {run['deltae00']:.4f} | "
                     f"{run['mean_shift_mae_trim32']:.6f} | {run['sift_repeatability']:.4f} |")
    table += [""]
    decision = root/"ui_eb_decision.json"
    if decision.exists():
        result = read_json(decision)
        if result["winner"]:
            table += [f"UIEB 筛选保留 {result['winner']}，进入跨库验证。",""]
        else:
            table += ["UIEB 候选均未通过预设筛选线，当前协议结束扩展。",""]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    lines=["# Multiband-UIE v3.0-dev 实验记录","",
           "V2 记录使用已冻结权重。R 系列用于开发集筛选，按验证 PSNR 选择检查点。","",
           *diagnostics(args.root),*training(args.root),
           "代码、清单与结果文件分别保留哈希。G 和 T 根据 D/R 结果进入，历史 V2 测试值仍属于原协议。",""]
    args.output.write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()

