# Multiband v3.0-dev｜独立的几何稳定性研发线

该分支从 v2.0 冻结基线分出，与正式 v3.0 的 P0–P4 保真续训分别归档。冻结诊断使用已核验的 A0/A1 权重，测试颜色和细节强度、1–8 像素位移、参考引导的二维约束拟合及 DUO 检测。R0–R4 从头训练并匹配数据顺序、两视图监督与步数。

| 组别 | 模块 |
|---|---|
| R0 | 原池化差分频带与原增强目标 |
| R1 | 改用非降采样 RGB 频带 |
| R2 | R0 加平移一致性 |
| R3 | R1 加平移一致性 |
| R4 | R0 的 H/4 局部支路加一个同宽 ConvBlock，增加 4,928 参数 |

### 已完成的逐库验证

以下为各组按验证 PSNR 选出的检查点在其验证集上的逐图均值。最佳步数、色差、裁边位移误差和 SIFT 重复率见 CSV。

| 数据集 | 组别 | 更新步数 | PSNR（dB） | SSIM |
|---|---|---:|---:|---:|
| UIEB | R0 | 5,696 | 23.6879 | .90871 |
| UIEB | R1 | 5,696 | 23.6482 | .90762 |
| UIEB | R2 | 5,696 | 23.7248 | .90699 |
| UIEB | R3 | 5,696 | 23.5658 | .90741 |
| UIEB | R4 | 5,696 | 23.5749 | .90854 |
| LSUI | R0 | 27,136 | 28.9361 | .92627 |
| LSUI | R2 | 27,136 | 28.3192 | .92037 |
| EUVP-d | R0 | 35,328 | 22.6698 | .91367 |
| EUVP-d | R2 | 35,328 | 22.6514 | .91313 |

UIEB 的 R2 裁边位移误差比 R0 下降 40.9%，进入扩大验证阶段。UIEB 的 R1–R3 均未达到质量门槛，LSUI 的 R2 PSNR 也低于 R0。九组完成及十八份检查点的版本和哈希记录已归档。冻结 DUO 强度网格的原图 mAP50:95 为 62.39%，各增强条件见 CSV。独立正式测试和多种子结果尚无记录。

### 入口及环境

代码在 [multiband_v3](multiband_v3/)，含模型、训练、选模、图像诊断和冻结检测。原队列使用 school-gpu、CDF_FFT，工作目录为 /home/user/multiband_v3_20261202。

- [主队列](run_mb3.sh)、[历史 R4 运行脚本](run_r4.sh)、[R4 协议](R4_PROTOCOL.md)、[指标校验脚本](mb3_verify.py)。重跑需配置目录、原始验证数据、冻结权重和清单。
- [逐库开发结果](reports/multiband_v3/development_quality.csv)、[晋级决策](reports/multiband_v3/ui_eb_decision.json)、[检查点与源码哈希](reports/multiband_v3/verification.json)。
- [强度网格](reports/multiband_v3/D1_strength_grid.csv)、[位移诊断](reports/multiband_v3/D2_shift_profile.csv)、[约束拟合](reports/multiband_v3/D3_box_fit.csv)、[DUO 网格](reports/multiband_v3/D1_duo_strength_grid.csv)、[A100 效率测量](reports/multiband_v3/efficiency.json)。
- [原始运行记录](reports/multiband_v3/DEPLOYMENT.md) 和 [全项目版本导航](https://github.com/ZhichengZhang2006/ORM-UIE#版本导航)。
