# ORM-UIE (v5_gold) Full 43-Metric Evaluation Report

## 1. Computational Efficiency (1x3x256x256 FP32, 30-run sync avg)
- **Params**: 0.3791M (379,121; thop: 0.3768M)
- **FLOPs (thop 2xMACs)**: 1.0274G (MACs: 0.5137G)
- **Runtime**: 0.0096s/img (median: 0.0096s, FPS: 103.8)

## 2. Benchmark Peer Scorecard (33 Metrics)
- **Rank 1**: 8/14 (57.1%)
- **Top 3**: 9/14 (64.3%)

| Metric | Ours | Best Peer | Rank |
|---|---:|---:|---:|
| C60_UCIQE | 0.3624 | 0.5019 | 7/11 |
| C60_NIQE | 5.3243 | 5.0298 | 3/11 |
| C60_Uranker | 1.3419 | 1.6102 | 7/11 |
| C60_Entropy | 7.2749 | 7.3900 | 6/11 |
| C60_UIQM | 3.4796 | 4.1013 | 5/11 |
| U45_UCIQE | 0.3923 | 0.3903 | 1/11 |
| U45_NIQE | 4.1082 | 4.1440 | 1/11 |
| U45_Uranker | 2.0151 | 1.9722 | 1/11 |
| U45_Entropy | 7.5784 | 7.5508 | 1/11 |
| U45_UIQM | 3.4517 | 3.5997 | 5/11 |
| Params_M | 0.3791 | 0.4520 | 1/11 |
| FLOPs_G | 1.0274 | 6.2510 | 1/11 |
| Runtime_s | 0.0096 | 0.0176 | 1/11 |
| Keypoints | 405.7333 | 380.8000 | 1/11 |

## 4. No-Reference Image Quality Metrics (13 NR Metrics)
| Dataset | N | UIQM↑ | UICM↑ | UISM↑ | UIConM↑ | UCIQE↑ | CCF↑ | NIQE↓ | URanker↑ | Entropy↑ | AG↑ | SF↑ | Colorfulness↑ | RMS-C↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CH60 | 60 | 3.4796 | 4.636 | 7.847 | 0.289 | 0.3624 | 21.276 | 5.3243 | 1.3419 | 7.2749 | 5.856 | 14.137 | 43.97 | 48.71 |
| U45 | 45 | 3.4517 | 5.588 | 7.847 | 0.273 | 0.3923 | 29.493 | 4.1082 | 2.0151 | 7.5784 | 10.135 | 20.576 | 52.25 | 55.07 |

## 5. Downstream Vision Tasks — Feature / Edge / Saliency (CH60, U45, SQUID)
| Dataset | N | SIFT-KP↑ | SIFT-512↑ | ORB-KP↑ | AKAZE-KP↑ | SIFT-Match↑ | SIFT-Inlier↑ | Canny(%)↑ | Sal-Contrast↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CH60 | 60 | 820.90 | 405.73 | 1235.68 | 261.42 | 473.88 | 470.17 | 11.00 | 0.3726 |
| U45 | 45 | 710.96 | 447.51 | 1264.64 | 222.16 | 417.13 | 412.42 | 17.35 | 0.3527 |
