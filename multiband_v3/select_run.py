"""Apply the documented development gates before multiset confirmation."""
import argparse
from pathlib import Path
from .io import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = read_json(args.directory/"R0/summary.json")
    evidence = {}
    for arm in ("R1", "R2", "R3"):
        path = args.directory / arm / "summary.json"
        if not path.is_file():
            continue
        candidate = read_json(path)
        psnr = candidate["psnr"] - base["psnr"]
        ssim = candidate["ssim"] - base["ssim"]
        deltae = candidate["deltae00"] - base["deltae00"]
        shift_gain = 1 - candidate["mean_shift_mae_trim32"]/base["mean_shift_mae_trim32"]
        sift_delta = candidate["sift_repeatability"] - base["sift_repeatability"]
        matches = candidate["sift_correct_matches"]/max(base["sift_correct_matches"], 1)
        quality = psnr >= 0.15 and ssim >= -0.001 and deltae <= 0.10
        geometry = shift_gain >= 0.20 and sift_delta >= -0.01 and matches >= 0.95
        evidence[arm] = dict(psnr_delta=psnr, ssim_delta=ssim, deltae_delta=deltae,
                             shift_mae_reduction=shift_gain, sift_repeatability_delta=sift_delta,
                             sift_match_ratio=matches, quality_gate=quality, geometry_gate=geometry)
    useful = [name for name,row in evidence.items() if row["quality_gate"] or row["geometry_gate"]]
    winner = max(useful, key=lambda n:(evidence[n]["quality_gate"],evidence[n]["psnr_delta"],
                                     evidence[n]["shift_mae_reduction"])) if useful else ""
    write_json(args.output, dict(winner=winner, contrasts=evidence,
                                 gates=dict(psnr=0.15, ssim_tolerance=0.001, deltae_tolerance=0.10,
                                            shift_reduction=0.2, sift_tolerance=0.01, match_ratio=0.95)))
    print(winner)


if __name__=="__main__":
    main()

