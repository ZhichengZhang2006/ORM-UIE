# ORM-UIE V2 实验数据归档

队列于 2026-11-28 17:27:23 完成。

[完整实验报告](ORM-UIE_V2_实验报告_2026-11-28.md)

| 文件 | 内容 |
|---|---|
| quality_by_seed.csv | 五库和无参考主表的各种子 A0/A1 指标、预算及权重哈希 |
| quality_three_seed_summary.csv | 五库 PSNR、SSIM、ΔE00 三种子均值、标准差及配对差值 |
| detection.csv | 固定检测器、分别重训和不同容量迁移检测指标 |
| native_quality.csv | U45/C60 原尺寸无参考指标 |
| keypoint_summary.csv | SIFT 匹配、重复率、平移一致性 |
| efficiency.csv | 256/512 完整前向时延和增量峰值显存 |
| verification.json | 49 套增强评分的数量及哈希核验结果 |

原始逐图结果保留于 tests_output、tests_matched、tests_native、detection_eval 与 reports/followup/keypoints.csv。训练及权重保留于 runs、runs_matched、detection_runs。完整程序与数据预处理协议保留于项目根目录和 tools。

