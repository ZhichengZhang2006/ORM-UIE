# ORM-UIE (v5_gold) Full 43-Metric Evaluation Report

## 1. Computational Efficiency (1x3x256x256 FP32, 30-run sync avg)
- **Params**: 0.3791M (379,121; thop: 0.3768M)
- **FLOPs (thop 2xMACs)**: 1.0274G (MACs: 0.5137G)
- **Runtime**: 0.0097s/img (median: 0.0097s, FPS: 102.6)

## 2. Benchmark Peer Scorecard (33 Metrics)
- **Rank 1**: 3/11 (27.3%)
- **Top 3**: 6/11 (54.5%)

| Metric | Ours | Best Peer | Rank |
|---|---:|---:|---:|
| UFO_SSIM | 0.8680 | 0.8794 | 2/11 |
| UFO_PSNR | 28.0178 | 28.6144 | 3/11 |
| UFO_MSE | 128.5445 | 112.8465 | 3/11 |
| EUVP-s_SSIM | 0.8232 | 0.9157 | 10/11 |
| EUVP-s_PSNR | 26.5506 | 30.0251 | 7/11 |
| EUVP-s_MSE | 176.7715 | 79.7207 | 6/10 |
| EUVP-s_UIQM | 3.2522 | 3.7025 | 5/11 |
| EUVP-s_UCIQE | 0.3837 | 0.4696 | 5/9 |
| Params_M | 0.3791 | 0.4520 | 1/11 |
| FLOPs_G | 1.0274 | 6.2510 | 1/11 |
| Runtime_s | 0.0097 | 0.0176 | 1/11 |

## 3. Full-Reference Metrics (12 FR + 2 FR-Downstream, 256x256 RGB [0,1])
| Dataset | N | PSNR↑ | MSE↓ | MAE↓ | SSIM(M5)↑ | SSIM(G11)↑ | SSIM(B5)↑ | MS-SSIM↑ | LPIPS↓ | VIFp↑ | PCQI↑ | GMSD↓ | dE00↓ | dE76↓ | SAM(°)↓ | Edge-F1↑ | Sal-Corr↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UFO | 120 | 28.0178 | 128.54 | 8.00 | 0.8680 | 0.8772 | 0.8695 | 0.9689 | 0.1898 | 0.5140 | 0.8541 | 0.0351 | 4.497 | 5.887 | 3.601 | 0.9196 | 0.9937 |
| EUVP-s | 219 | 26.5506 | 176.77 | 9.18 | 0.8232 | 0.8335 | 0.8248 | 0.9702 | 0.2363 | 0.4484 | 0.7480 | 0.0317 | 4.546 | 5.788 | 3.133 | 0.9084 | 0.9948 |

## 4. No-Reference Image Quality Metrics (13 NR Metrics)
| Dataset | N | UIQM↑ | UICM↑ | UISM↑ | UIConM↑ | UCIQE↑ | CCF↑ | NIQE↓ | URanker↑ | Entropy↑ | AG↑ | SF↑ | Colorfulness↑ | RMS-C↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UFO (FR) | 120 | 3.2249 | 7.086 | 7.419 | 0.233 | 0.3959 | 29.700 | 4.7491 | 1.3260 | 7.0910 | 7.661 | 15.940 | 65.04 | 43.27 |
| EUVP-s (FR) | 219 | 3.2522 | 6.257 | 7.524 | 0.239 | 0.3837 | 30.018 | 4.5340 | 1.4874 | 7.1832 | 8.403 | 16.954 | 59.64 | 44.11 |
