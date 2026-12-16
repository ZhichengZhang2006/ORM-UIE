# ORM-UIE (v5_plus) Full 43-Metric Evaluation Report

## 1. Computational Efficiency (1x3x256x256 FP32, 30-run sync avg)
- **Params**: 0.3717M (371,653; thop: 0.3677M)
- **FLOPs (thop 2xMACs)**: 1.1307G (MACs: 0.5653G)
- **Runtime**: 0.0103s/img (median: 0.0103s, FPS: 97.3)

## 2. Benchmark Peer Scorecard (33 Metrics)
- **Rank 1**: 3/3 (100.0%)
- **Top 3**: 3/3 (100.0%)

| Metric | Ours | Best Peer | Rank |
|---|---:|---:|---:|
| Params_M | 0.3717 | 0.4520 | 1/11 |
| FLOPs_G | 1.1307 | 6.2510 | 1/11 |
| Runtime_s | 0.0103 | 0.0176 | 1/11 |

## 4. No-Reference Image Quality Metrics (13 NR Metrics)
| Dataset | N | UIQM↑ | UICM↑ | UISM↑ | UIConM↑ | UCIQE↑ | CCF↑ | NIQE↓ | URanker↑ | Entropy↑ | AG↑ | SF↑ | Colorfulness↑ | RMS-C↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SQUID | 57 | 3.3149 | 4.455 | 7.186 | 0.298 | 0.3820 | 18.723 | 6.2269 | 0.7792 | 7.1854 | 3.723 | 9.966 | 57.03 | 46.37 |

## 5. Downstream Vision Tasks — Feature / Edge / Saliency (CH60, U45, SQUID)
| Dataset | N | SIFT-KP↑ | SIFT-512↑ | ORB-KP↑ | AKAZE-KP↑ | SIFT-Match↑ | SIFT-Inlier↑ | Canny(%)↑ | Sal-Contrast↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SQUID | 57 | 238.68 | 228.09 | 496.25 | 56.23 | 146.75 | 144.82 | 5.80 | 0.3803 |
