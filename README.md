# ORM-UIE

水下图像增强实验项目。当前版本为 **v3.0.0**，研究保真优先的轻量化 Multiband 修改。历史 **v2.0.0** 保留光学校正、统计恢复与下游检测实验。

| 版本 | 代码与说明 | 主要结果 |
|---|---|---|
| v2.0.0 | [版本 README](versions/v2.0/README.md) · [冻结分支](https://github.com/ZhichengZhang2006/ORM-UIE/tree/v2.0.0) | A1 五库同预算 PSNR 未取得稳定优势；DUO 检测重训后接近原图基线。 |
| v3.0.0 | [版本 README](versions/v3.0/README.md) · [实验报告](reports/fidelity_v3/REPORT.md) | P4 精简损失在 UIEB/LSUI 三种子测试平均 +0.074/+0.035 dB，UFO/EUVP-s 无变化，EUVP-d +0.001 dB；未达到 +0.3 dB 目标。 |

## v3.0 的研究改动

`fidelity_model.py` 在原 `original_model.py` 上提供子像素残差、显式 RGB 增益及可折叠的训练期深度卷积分支。`fidelity_objective.py` 提供保真优先损失。开发集验证选择保留了原 P0 结构，因此最终 P4 的质量变化来自损失配方。开发运行中自适应 SSIM 权重始终达到上限 1，**不能据此宣称自适应控制有效**。

## 复现入口

本机使用 `D:/Anaconda/envs/mmcv/python.exe`，数据位于 `D:/DataSet/UnderWaterDataset`。先按 [固定实验协议](versions/v3.0/PROTOCOL.md) 准备 v2.0 的已审计数据清单、缓存和 A0 检查点，再从项目根目录运行。

```powershell
& 'D:/Anaconda/envs/mmcv/python.exe' tools/check_fidelity_v3.py
powershell -ExecutionPolicy Bypass -File .\Run-Fidelity-V3.ps1
powershell -ExecutionPolicy Bypass -File .\Finalize-Fidelity-V3.ps1
& 'D:/Anaconda/envs/mmcv/python.exe' tools/verify_fidelity_v3.py
& 'D:/Anaconda/envs/mmcv/python.exe' tools/report_fidelity_v3.py
```

训练从同数据集、同种子的 A0 权重配对继续 8,000 步，验证 PSNR 选模型，独立测试使用固定清单。暂停后可从每 500 步保存的完整训练状态继续。公开仓库包含源码、协议、汇总结果和逐图配对差值；数据、缓存、检查点、增强图像和检测权重留在本机。完整文件边界见 [版本说明](VERSIONING.md)。

