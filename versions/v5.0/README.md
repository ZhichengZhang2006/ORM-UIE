# ORM-UIE v5.0（`v5_base` / `v5_plus` / `v5_gold`）

本分支（`v5.0.0`）围绕**超轻量级多频段光学残差水下增强**，完成了从 `v5_base`（`0.289M`）→ `v5_plus`（`0.372M`）→ `v5_gold`（`0.379M`，物理主导 + 完整消融开关 + 修正 CIE Lab / UFO 单次缩放 / 标准 VIFp）的架构演进，并落地了覆盖 **43 项指标**（12 FR + 13 NR + 15 下游视觉任务含 `SQUID` 与 `DUO` + 3 项效率）的统一评测流水线。

## 1. 核心代码入口

- **模型定义**：[v5/model.py](../../v5/model.py)（`ORMv5Enhancer`、`ORMv5PlusEnhancer`、`FastMSBlock`、`ORMv5GoldEnhancer`、`SpectralContextBlock`、`GlobalToneHead`）
- **损失函数**：[v5/losses.py](../../v5/losses.py)（精确 CIE D65 `LabColorLoss`、`SpectralAngleLoss`、2 尺度 `GradientLoss`、2D DCT-II `DCTFreqLoss`、`ORMv5Loss`）
- **数据加载**：[v5/data.py](../../v5/data.py)（统一 `256×256` 单次缩放 + `native` 模式切换 + `CH60`/`U45`/`SQUID`/`DUO` 自动路径解析）
- **训练脚本**：[v5/train.py](../../v5/train.py)（Warmup + Cosine、EMA、配对 CutMix、Clean Fine-Tuning Tail、非有限梯度保护、消融开关持久化）
- **评测与指标库**：[v5/metrics_full.py](../../v5/metrics_full.py)、[v5/evaluate.py](../../v5/evaluate.py)、[v5/check.py](../../v5/check.py)
- **一键运行脚本**：
  - `v5_plus` 高轮数流水线：[scripts/run_v5_plus_all.sh](../../scripts/run_v5_plus_all.sh)
  - `v5_gold` 统一超参主训练 + 原生分辨率解耦 + DUO Raw 对照 + 能量分解：[scripts/run_v5_gold_full.sh](../../scripts/run_v5_gold_full.sh)
  - `v5_gold` 控制变量消融与 3 种子显著性：[scripts/run_v5_gold_ablations.sh](../../scripts/run_v5_gold_ablations.sh)

## 2. 已完成实测结果归档（`v5_plus`）

原始 JSON / MD 与训练曲线全部归档在 [reports/v5/](../../reports/v5/)：

- **效率（1×3×256×256 FP32，A100 30 次同步平均，全部 #1/11）**：
  - `Params = 0.3717M`（`371,653`；thop `0.3677M`）
  - `FLOPs (thop 2×MACs) = 1.1307G`（MACs `0.5653G`）
  - `Runtime = 0.0104s/img`（`96.3 FPS`）
- **5 大配对测试集（统一 `256×256`，15 项 PSNR/SSIM/MSE 全进 Top-3，6 项第 1）**：
  - `UIEB`: PSNR `24.4166` (#1/11), SSIM `0.9207` (#2/11), MSE `454.70` (#3/11), LPIPS(v0.1) `0.1056`
  - `LSUI`: PSNR `31.5648` (#1/11), SSIM `0.9310` (#3/11), MSE `106.40` (#3/11), LPIPS(v0.1) `0.1153`
  - `UFO-120`: PSNR `29.7876` (#1/11), SSIM `0.9105` (#1/11), MSE `96.74` (#1/11), LPIPS(v0.1) `0.1419`
  - `EUVP-s`: PSNR `29.6235` (#2/11), SSIM `0.9058` (#2/11), MSE `87.35` (#2/10), LPIPS(v0.1) `0.1617`
  - `EUVP-d`: PSNR `22.9246` (#1/11), SSIM `0.9136` (#2/11), MSE `512.07` (#2/9), LPIPS(v0.1) `0.2400`
- **无参考与下游任务**：
  - `U45`（5/5 全进 Top-3，3 项 #1）：UCIQE `0.3974` (#1), NIQE `4.1411` (#1), Entropy `7.5826` (#1), URanker `1.9504` (#2), UIQM `3.4655` (#3)
  - `SQUID`（57 真实水下场景）：UIQM `3.3149`, UCIQE `0.3820`, NIQE `6.2269`, Entropy `7.1854`（见 [v5_plus_squid57.md](../../reports/v5/results/v5_plus_squid57.md)）
  - `DUO`（1,111 张冻结 YOLO11 检测）：`mAP@0.50 = 0.6507`, `mAP@0.50:0.95 = 0.4294`, `F1(@0.25) = 0.7595`
- **完整报告索引**：
  - 主评测（无 TTA）：[reports/v5/results/final_v5_plus_43metrics.md](../../reports/v5/results/final_v5_plus_43metrics.md)
  - 8× TTA 对照：[reports/v5/results/final_v5_plus_43metrics_tta.md](../../reports/v5/results/final_v5_plus_43metrics_tta.md)
  - CH60/U45 `short_side=256` 对照：[reports/v5/results/v5_plus_nr_shortside.md](../../reports/v5/results/v5_plus_nr_shortside.md)
  - `v5_base` 基线成绩：[reports/v5/results/final_v5_base_scorecard.md](../../reports/v5/results/final_v5_base_scorecard.md)

## 3. ARIS 审稿审计与 `v5_gold` 待跑实验

针对 `v5_plus` 的对抗性审稿与发表分数评估见 [RESEARCH_REVIEW_REPORT.md](../../RESEARCH_REVIEW_REPORT.md)。审稿捕获的代码/协议问题已在 `v5_gold` 源码中全部修复，待 `school-gpu` 网关恢复后直接执行：

```bash
python -u -m v5.check --variants v5_gold
nohup bash scripts/run_v5_gold_full.sh > logs/v5_gold_full.log 2>&1 < /dev/null &
nohup bash scripts/run_v5_gold_ablations.sh > logs/v5_gold_ablations.log 2>&1 < /dev/null &
```
