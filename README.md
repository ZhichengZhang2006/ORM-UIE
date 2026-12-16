# ORM-UIE 水下图像增强

ORM-UIE 是一组围绕轻量 Multiband 主干的水下增强实验。原始 A0 使用低分辨率特征预测颜色修正与三个细节频带的 RGB 调制矩阵，并在原分辨率完成重建，共 115,230 个参数。各版本检验的改动、训练协议和数据范围不同。

## 版本导航

| 入口 | 做了什么 | 当前证据 |
|---|---|---|
| [v2.0.0 分支](https://github.com/ZhichengZhang2006/ORM-UIE/tree/v2.0.0) · [说明](versions/v2.0/README.md) | A0–A6，颜色仿射、Haar 或池化子带、统计重建及双轴合成 | 五库匹配三种子。A1 的 PSNR 小幅一致收益集中在 EUVP-d |
| [v3.0.0 分支](https://github.com/ZhichengZhang2006/ORM-UIE/tree/v3.0.0) · [说明](versions/v3.0/README.md) | P0–P4，子像素残差、仿射、训练分支折叠及保真损失 | P1–P3 未晋级。P4 保留原结构，五库配对测试的改进有限 |
| [v3.1.0 分支](https://github.com/ZhichengZhang2006/ORM-UIE/tree/v3.1.0) · [说明](versions/v3.1/README.md) | E0–E4、F0/F1，损失、困难样本重采样、从头训练 | 三库续训、两库从头验证与旧 P4 的 DUO 强度诊断完成。未触发正式五库测试 |
| [v4.0.0 分支](https://github.com/ZhichengZhang2006/ORM-UIE/tree/v4.0.0) · [说明](versions/v4.0/README.md) | J0–J3，来源均衡联合训练、输出和分量平移一致性 | 四组各 60,000 步，五个有参考库及 U45/C60 全部测试。J1–J3 未晋级 |
| [v5.0.0 分支](https://github.com/ZhichengZhang2006/ORM-UIE/tree/v5.0.0) · [说明](versions/v5.0/README.md) | `v5_base` / `v5_plus` / `v5_gold`，轻量多尺度光学残差 + 2D DCT + 43 项评测（含 SQUID/DUO） | `v5_plus`（0.37M/1.13G）5 大配对库 15 项全 Top-3（6 项 #1），`v5_gold` 源码与消融脚本已就绪 |
| [v3.0-dev 研发线](https://github.com/ZhichengZhang2006/ORM-UIE/tree/experiment/multiband-v3) | D0–D3 冻结诊断、R0–R4 频带/平移/容量对照 | 九组开发验证和效率、DUO 诊断已归档 |
| [A0 五库复跑](https://github.com/ZhichengZhang2006/ORM-UIE/tree/experiment/a0-school-gpu-20261207) | 原 Multiband A0，种子 42，五库各自重训 | 五套测试权重与逐库 PSNR、SSIM、UIQM、UCIQE、LPIPS 结果均已核验 |

## 第一次接手

1. 先选要解释的版本，打开该分支的 README，再看它链接的实验报告。
2. 查共同结构从 [original_model.py](original_model.py) 开始。查 v4 的训练差异，从 [锁定配置](configs/protocol.json)、[训练入口](joint/train.py) 和 [损失实现](joint/objective.py) 开始。
3. 查结果时先确认是验证、正式测试或旧权重诊断。v2/v3/v3.1 和 A0 复跑按数据集分别训练。v4 每个 J 组训练一份跨来源共享权重。
4. 复现历史训练请切到对应分支并按该版本重新准备缓存。不同版本的清单、缓存及检查点分别保存。
5. 先做只依赖合成输入的检查。在已装 PyTorch、NumPy 和 scikit-image 的 Python 环境中，从仓库根目录执行下面的命令。

```bash
python -m joint.check
```

v4 的七个测试集结果按库列在 [完整逐库报告](reports/ORM_v4_逐数据集实验报告_2026-12-09.md)，包括 PSNR、SSIM、ΔE00、无参考分数及逐图退化比例。版本冻结方式、原始训练提交和数据依赖见 [VERSIONING.md](VERSIONING.md)。
