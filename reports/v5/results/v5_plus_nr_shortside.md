# ORM-UIE (v5_plus) Full 43-Metric Evaluation Report

## 1. Computational Efficiency (1x3x256x256 FP32, 30-run sync avg)
- **Params**: 0.3717M (371,653; thop: 0.3677M)
- **FLOPs (thop 2xMACs)**: 1.1307G (MACs: 0.5653G)
- **Runtime**: 0.0104s/img (median: 0.0102s, FPS: 96.1)

## 2. Benchmark Peer Scorecard (33 Metrics)
- **Rank 1**: 7/14 (50.0%)
- **Top 3**: 10/14 (71.4%)

| Metric | Ours | Best Peer | Rank |
|---|---:|---:|---:|
| C60_UCIQE | 0.3635 | 0.5019 | 7/11 |
| C60_NIQE | 5.3659 | 5.0298 | 3/11 |
| C60_Uranker | 1.2977 | 1.6102 | 8/11 |
| C60_Entropy | 7.2661 | 7.3900 | 6/11 |
| C60_UIQM | 3.4834 | 4.1013 | 5/11 |
| U45_UCIQE | 0.3974 | 0.3903 | 1/11 |
| U45_NIQE | 4.1411 | 4.1440 | 1/11 |
| U45_Uranker | 1.9504 | 1.9722 | 2/11 |
| U45_Entropy | 7.5826 | 7.5508 | 1/11 |
| U45_UIQM | 3.4655 | 3.5997 | 3/11 |
| Params_M | 0.3717 | 0.4520 | 1/11 |
| FLOPs_G | 1.1307 | 6.2510 | 1/11 |
| Runtime_s | 0.0104 | 0.0176 | 1/11 |
| Keypoints | 401.2167 | 380.8000 | 1/11 |

## 4. No-Reference Image Quality Metrics (13 NR Metrics)
| Dataset | N | UIQM↑ | UICM↑ | UISM↑ | UIConM↑ | UCIQE↑ | CCF↑ | NIQE↓ | URanker↑ | Entropy↑ | AG↑ | SF↑ | Colorfulness↑ | RMS-C↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CH60 | 60 | 3.4834 | 4.759 | 7.829 | 0.290 | 0.3635 | 20.673 | 5.3659 | 1.2977 | 7.2661 | 5.604 | 13.584 | 43.57 | 48.73 |
| U45 | 45 | 3.4655 | 5.850 | 7.860 | 0.274 | 0.3974 | 29.451 | 4.1411 | 1.9504 | 7.5826 | 9.981 | 20.341 | 53.88 | 55.41 |

## 5. Downstream Vision Tasks — Feature / Edge / Saliency (CH60, U45, SQUID)
| Dataset | N | SIFT-KP↑ | SIFT-512↑ | ORB-KP↑ | AKAZE-KP↑ | SIFT-Match↑ | SIFT-Inlier↑ | Canny(%)↑ | Sal-Contrast↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CH60 | 60 | 785.02 | 401.22 | 1204.58 | 244.25 | 455.97 | 453.37 | 10.74 | 0.3630 |
| U45 | 45 | 692.91 | 446.07 | 1259.76 | 217.67 | 407.47 | 405.98 | 17.12 | 0.3540 |
