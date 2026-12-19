# ORM-UIE (v5_gold) Full 43-Metric Evaluation Report

## 1. Computational Efficiency (1x3x256x256 FP32, 30-run sync avg)
- **Params**: 0.3791M (379,121; thop: 0.3768M)
- **FLOPs (thop 2xMACs)**: 1.0274G (MACs: 0.5137G)
- **Runtime**: 0.0074s/img (median: 0.0074s, FPS: 135.4)

## 2. Benchmark Peer Scorecard (33 Metrics)
- **Rank 1**: 3/11 (27.3%)
- **Top 3**: 5/11 (45.5%)

| Metric | Ours | Best Peer | Rank |
|---|---:|---:|---:|
| UFO_SSIM | 0.8626 | 0.8794 | 5/11 |
| UFO_PSNR | 28.0594 | 28.6144 | 3/11 |
| UFO_MSE | 127.3642 | 112.8465 | 3/11 |
| EUVP-s_SSIM | 0.8172 | 0.9157 | 10/11 |
| EUVP-s_PSNR | 26.5011 | 30.0251 | 7/11 |
| EUVP-s_MSE | 178.8628 | 79.7207 | 6/10 |
| EUVP-s_UIQM | 3.2544 | 3.7025 | 5/11 |
| EUVP-s_UCIQE | 0.3822 | 0.4696 | 5/9 |
| Params_M | 0.3791 | 0.4520 | 1/11 |
| FLOPs_G | 1.0274 | 6.2510 | 1/11 |
| Runtime_s | 0.0074 | 0.0176 | 1/11 |

## 3. Full-Reference Metrics (12 FR + 2 FR-Downstream, 256x256 RGB [0,1])
| Dataset | N | PSNR↑ | MSE↓ | MAE↓ | SSIM(M5)↑ | SSIM(G11)↑ | SSIM(B5)↑ | MS-SSIM↑ | LPIPS↓ | VIFp↑ | PCQI↑ | GMSD↓ | dE00↓ | dE76↓ | SAM(°)↓ | Edge-F1↑ | Sal-Corr↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UFO | 120 | 28.0594 | 127.36 | 7.96 | 0.8626 | 0.8722 | 0.8641 | 0.9678 | 0.1979 | 0.5112 | 0.8471 | 0.0351 | 4.596 | 5.964 | 3.709 | 0.9172 | 0.9940 |
| EUVP-s | 219 | 26.5011 | 178.86 | 9.23 | 0.8172 | 0.8276 | 0.8188 | 0.9688 | 0.2430 | 0.4447 | 0.7390 | 0.0320 | 4.578 | 5.852 | 3.209 | 0.9006 | 0.9948 |

## 4. No-Reference Image Quality Metrics (13 NR Metrics)
| Dataset | N | UIQM↑ | UICM↑ | UISM↑ | UIConM↑ | UCIQE↑ | CCF↑ | NIQE↓ | URanker↑ | Entropy↑ | AG↑ | SF↑ | Colorfulness↑ | RMS-C↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UFO (FR) | 120 | 3.2313 | 7.115 | 7.422 | 0.235 | 0.3952 | 29.402 | 4.6119 | 1.2968 | 7.0892 | 7.516 | 15.550 | 65.16 | 43.09 |
| EUVP-s (FR) | 219 | 3.2544 | 6.263 | 7.493 | 0.242 | 0.3822 | 29.625 | 4.4697 | 1.4623 | 7.1770 | 8.196 | 16.432 | 59.42 | 43.82 |
