# ORM-UIE (v5_gold) Full 43-Metric Evaluation Report

## 1. Computational Efficiency (1x3x256x256 FP32, 30-run sync avg)
- **Params**: 0.3791M (379,121; thop: 0.3768M)
- **FLOPs (thop 2xMACs)**: 1.0274G (MACs: 0.5137G)
- **Runtime**: 0.0074s/img (median: 0.0074s, FPS: 135.7)

## 2. Benchmark Peer Scorecard (33 Metrics)
- **Rank 1**: 7/14 (50.0%)
- **Top 3**: 9/14 (64.3%)

| Metric | Ours | Best Peer | Rank |
|---|---:|---:|---:|
| C60_UCIQE | 0.3692 | 0.5019 | 4/11 |
| C60_NIQE | 5.3370 | 5.0298 | 3/11 |
| C60_Uranker | 1.3493 | 1.6102 | 7/11 |
| C60_Entropy | 7.2916 | 7.3900 | 5/11 |
| C60_UIQM | 3.4602 | 4.1013 | 5/11 |
| U45_UCIQE | 0.3943 | 0.3903 | 1/11 |
| U45_NIQE | 4.1601 | 4.1440 | 2/11 |
| U45_Uranker | 1.9825 | 1.9722 | 1/11 |
| U45_Entropy | 7.5820 | 7.5508 | 1/11 |
| U45_UIQM | 3.4493 | 3.5997 | 5/11 |
| Params_M | 0.3791 | 0.4520 | 1/11 |
| FLOPs_G | 1.0274 | 6.2510 | 1/11 |
| Runtime_s | 0.0074 | 0.0176 | 1/11 |
| Keypoints | 404.9000 | 380.8000 | 1/11 |

## 4. No-Reference Image Quality Metrics (13 NR Metrics)
| Dataset | N | UIQM↑ | UICM↑ | UISM↑ | UIConM↑ | UCIQE↑ | CCF↑ | NIQE↓ | URanker↑ | Entropy↑ | AG↑ | SF↑ | Colorfulness↑ | RMS-C↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CH60 | 60 | 3.4602 | 4.811 | 7.818 | 0.284 | 0.3692 | 21.018 | 5.3370 | 1.3493 | 7.2916 | 5.744 | 13.851 | 43.84 | 49.54 |
| U45 | 45 | 3.4493 | 5.903 | 7.838 | 0.271 | 0.3943 | 29.274 | 4.1601 | 1.9825 | 7.5820 | 9.899 | 20.153 | 53.83 | 55.51 |

## 5. Downstream Vision Tasks — Feature / Edge / Saliency (CH60, U45, SQUID)
| Dataset | N | SIFT-KP↑ | SIFT-512↑ | ORB-KP↑ | AKAZE-KP↑ | SIFT-Match↑ | SIFT-Inlier↑ | Canny(%)↑ | Sal-Contrast↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CH60 | 60 | 807.50 | 404.90 | 1222.02 | 256.10 | 470.13 | 465.97 | 10.93 | 0.3689 |
| U45 | 45 | 683.04 | 438.49 | 1233.53 | 214.13 | 401.24 | 399.29 | 16.82 | 0.3538 |
