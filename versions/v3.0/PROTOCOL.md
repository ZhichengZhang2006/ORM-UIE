# v3.0 固定实验协议

## 代码来源与环境

- 原模型 `original_model.py` 与用户提供原型 ZIP 内的 `model.py` 字节一致。`fidelity_model.py` 基于该 ZIP 的 `compact_revision.py`，仅将模型 import 改为本项目的 `original_model`。
- 原型 ZIP 的 SHA256 为 `e45e1c6ee1ca2088ab4f0448615f785e887113190336fd99f1b1f8cccad7d8d2`。
- 本机环境 `D:/Anaconda/envs/mmcv/python.exe`，Python 3.9.25，PyTorch 2.7.0+cu128，NumPy 2.0.2，Pillow 11.3.0，SciPy 1.13.1，scikit-image 0.24.0，PyIQA 0.1.16，RTX 5070 Laptop GPU。

## 数据与初始权重

沿用 v2.0 在 `D:/DataSet/UnderWaterDataset` 上生成并审计的 manifest 和 256×256 uint8 缓存。训练/验证/测试分别为 UIEB 711/89/89、LSUI 3390/425/428、UFO 1196/298/120、EUVP-s 1744/218/219、EUVP-d 4415/550/555。U45 45 张、C60 60 张。

P0 与同一数据集、同一种子的候选从同一 v2.0 A0 检查点初始化。旧检查点的训练和验证划分与本轮一致，所以这些是配对继续训练实验。EUVP-d 测试中 555 条记录有 554 张唯一输入。场景与近重复帧未完全核验。

附件原包的五份权重缺少可核对的训练/验证划分清单。为避免潜在的测试泄漏，正式继续训练从本项目已审计的 v2.0 A0 权重开始。`tools/audit_fidelity_lineage.py` 已核对 15 份起点权重内记录的训练/验证清单 SHA256，全部一致。

## 开发与测试顺序

1. UIEB、LSUI、EUVP-d 各运行 P0、P1、P2、P3，种子 42，每组 8,000 更新步。结构由 UIEB/LSUI 的平均相对 P0 验证 PSNR 选出。只有该平均差值达到 0.01 dB 才选择新结构，否则保留 P0，避免将零初始化时的微小舍入差异视为收益。
2. 在选出的结构上运行 P4，仍只用三套开发数据和相同 8,000 更新步。最终候选由三套开发集的平均相对 P0 验证 PSNR 选择。若所有新候选差值均低于 0.01 dB，则使用 P4 作为诊断性的最终对照，不声称胜出。全部选择在本轮测试前锁定。
3. P0 与锁定候选在五个有参考集上运行 42、123、2026 三种子。每组使用相同的原始 A0 种子检查点及更新预算，选择验证最佳部署权重作测试。
4. U45/C60 使用 UIEB 种子 42 的 P0 和候选部署权重评估。部署效率在 UIEB 的 P0–P4 权重上比较。

每步 batch 8，AdamW，weight decay 0.001，500 步线性热身，学习率峰值 0.0002，随后余弦降至 0.000001，梯度裁剪 5。每 500 步验证 PSNR 与 Gaussian11 SSIM 并保存最后、验证最佳以及折叠后的最佳权重。随机顺序、同步翻转、90° 旋转与反射填充的 0–3 像素平移由种子与全局步数决定，配对组一致。训练采用 BF16 主干和 FP32 输出/损失。P0–P3 使用原始损失，P4 使用逐图 log-MSE 和共享梯度 EMA 控制的局部 SSIM。评价在 float RGB 预测裁剪至 [0,1] 后进行，PSNR/SSIM/ΔE00 逐图平均。Gaussian11 SSIM 与旧报告相同。

程序会校验源码、清单、初始权重 SHA256，恢复时保留优化器状态。`runs_smoke` 仅用于软件自检，不能进入正式测试。

## 本机命令

```powershell
& 'D:/Anaconda/envs/mmcv/python.exe' tools/check_fidelity_v3.py
powershell -ExecutionPolicy Bypass -File .\Run-Fidelity-V3.ps1
powershell -ExecutionPolicy Bypass -File .\Finalize-Fidelity-V3.ps1
& 'D:/Anaconda/envs/mmcv/python.exe' tools/profile_fidelity_v3.py
& 'D:/Anaconda/envs/mmcv/python.exe' tools/report_fidelity_v3.py
```

训练与测试可重新执行，已完成的同配置阶段会校验并复用。`reports/fidelity_v3` 保存汇总，逐图结果和检查点分别在 `tests_fidelity_v3`、`runs_fidelity_v3`。公开仓库不含数据、权重和图像缓存。

