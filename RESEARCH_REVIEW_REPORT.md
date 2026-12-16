# ORM-UIE v5_plus ARIS 发表分数与对抗性审稿报告

> **审稿后端声明（ARIS 透明性协议）**：当前会话未接入外部跨模型 MCP（`codex` / `claude-review` / `grok` 均不可用，外部跨模型路由状态为 `REVIEW_UNAVAILABLE`）。本报告由**全新无记忆上下文（fresh-context）的对抗性审稿子代理**直接核验 `ORM_next/v5/*.py` 与 `ORM_next/reports/v5/` 全部原始实验产物后独立生成；如需跨模型二审，可直接将同目录 [RESEARCH_REVIEW_REQUEST.md](RESEARCH_REVIEW_REQUEST.md) 投喂给外部 GPT/Codex/Claude 审稿器。

---

## 一、综合发表分数与分档录用预估

- **当前综合发表分（As-Is）：`4.2 / 10`（底子强，但当前不可直接投稿）**
- **完成 P0–P2 最小高 ROI 补丁后预估分：`7.2–7.6 / 10`（可稳冲 IEEE TCSVT / TMM / PR / TIP）**

| 目标期刊 / 会议档位 | 当前状态（As-Is）预估分 / 判定 / 录用率 | 完成 P0–P2 补丁后预估分 / 判定 / 录用率 |
|---|---|---|
| **顶会（CVPR / ICCV / ECCV / ACM MM / AAAI）** | **3.5 / 10 — Reject**（<5%）<br>协议漏洞 + 零消融 + 伪 SIFT 匹配 + Lab Bug 直接致命 | CVPR/ICCV/ECCV：**5.5 / 10 — Borderline / Weak Reject**（15–25%，组合式架构创新深度受限）<br>AAAI / ACM MM：**6.5 / 10 — Borderline+ / Weak Accept**（45–60%） |
| **顶刊（IEEE TIP / TCSVT / TMM / PR）** | **4.2 / 10 — Reject**（直接录用 <5%，给大修 15–25%） | **7.2–7.6 / 10 — Weak Accept / Minor-Moderate Revision**<br>TCSVT / TMM / PR：**65–80%**；IEEE TIP：**50–65%**（**最推荐主攻目标**） |
| **中科院一/二区应用与信号处理期刊（IEEE SPL / Ocean Eng. / ESWA / KBS / JVCIR）** | **5.0 / 10 — Major Revision / Weak Reject**（25–35%） | **8.2–8.5 / 10 — Strong Accept**（85–95%） |

---

## 二、六大审稿维度评分（1–10 分）

| 评估维度 | 当前分 | 核心判定 |
|---|---:|---|
| **技术创新性（Novelty）** | **5.5 / 10** | 4 频段 3×3 光学残差分解有辨识度，但主干属轻量模块组合（SwiGLU+DWConv+SE+DCT+GlobalTone），且 3 条无约束像素残差旁路稀释了“物理引导”论点。 |
| **实验性能说服力（Empirical Strength）** | **6.0 / 10** | 0.37M / 1.13G 下 LSUI (`31.56 dB`)、U45（5/5 Top-3）非常亮眼；但 UIEB/EUVP-d 仅领先 `0.04–0.06 dB` 且平均 MSE 反落后 `24%`（存在尾部坏图），UFO/EUVP-s 大涨高度混杂分辨率红利。 |
| **评测公平性与协议严谨度（Protocol Rigor）** | **3.0 / 10** | UFO/EUVP-s 改 `256×256`（且 UFO GT 双重双线性缩放）直接对比原生 `320×240` peers；A100 延迟对比异构硬件 Excel 表格；单种子、跨库 4 套不同超参；peer 表含脏数据。 |
| **消融与机理解释完备度（Ablation & Analysis）** | **2.5 / 10** | 零架构单因素消融、零 9 项损失消融、零“光学分支 vs 像素残差”能量占比拆解、零定性可视化与失败案例分析。 |
| **下游任务与泛化验证（Downstream & Generalization）** | **2.0 / 10** | 几乎全是无基线裸数：`DUO mAP50=0.6507` 缺原图基线（高度疑似冻结检测大幅掉点）；`SIFT-Match/Inlier` 为同图自仿射匹配；`SQUID-57` 未用真实左右目立体匹配与色卡真值；`CH60` 泛化偏弱。 |
| **工程与可复现性（Code Quality）** | **6.5 / 10** | 元数据、SHA256 与日志体系规范，但源码核查中发现 `LabColorLoss` 通道写错、`compute_ccf` 魔改、描述与实现不一致等真实硬伤。 |

---

## 三、源码与数据硬核审计发现（已逐行核验）

1. **[致命代码 Bug] `v5/losses.py` (`LabColorLoss.rgb_to_lab`)**：计算亮度通道 $L^*$ 时写成了 `f_xyz[:, 0:1]`（XYZ 的 **X 通道**而非亮度 **Y 通道** `1:2`），且省略了 sRGB 逆伽马线性化与 CIE Lab 分段阈值。
2. **[致命协议漏洞] `v5/data.py` (`PairedUnderwaterDataset`)**：对 `UFO`（输入 320×240，GT 640×480）先将 GT 双线性缩放到 320×240，再二次双线性缩放到 256×256（**双重低通平滑**），并与原生 320×240 peers 直接排榜。
3. **[致命评测缺陷] `v5/metrics_full.py` (`compute_nr_downstream_single`)**：`SIFT-Match` / `SIFT-Inlier` 是对**同一张增强图**做无噪 15° 旋转 + 0.9× 缩放后与自身匹配，导致内点率虚高至 `98.7%–99.6%`，无法证明几何鲁棒性。
4. **[指标失真] `v5/metrics_full.py` (`compute_ccf`)**：用暗通道倒数 `1 / (mean(dark_eroded) + 0.1)` 替代 Wang et al. TCSVT 2018 原论文的 FADE 雾密度模型，却照搬针对 FADE 标定的线性权重 `0.23772`。
5. **[源码与描述不一致] `v5/model.py`**：`MSORMBlock` 实际采用 **SwiGLU (`u * F.silu(v)`) + Gated FFN**（而非 SimpleGate）；重建端除 `HalfResRefine + FullResPolish` 外还有第三条无约束像素残差分支 `r_sub`（`PixelShuffle(4)`）。
6. **[基准表脏数据与口径混用] `v5/evaluate.py`**：`BENCHMARK_TABLE` 中 `FDCE-Net` 的 `EUVP-s/d_UCIQE` 为 `27.62/27.97`（100× 标度错误）；`Phaseformer` 的 `C60_UIQM` 与 `U45_UIQM` 逐位雷同（`2.628398`）；8× TTA 报告未将 `FLOPs/Runtime` 乘以 8；`v5_base` 与 `v5_plus` 分别用 1×MACs 和 2×MACs 记入 `FLOPs_G`；验证用 BF16、FR/NR 用 FP32、DUO 用 BF16。
7. **[尾部失真与过拟合] `reports/v5/runs/v5_plus/*/history.csv`**：UIEB PSNR 仅微胜 MambaCue `0.038 dB`（单种子噪声内），但平均 MSE 反差 `24.1%`（`454.70` vs `366.43`）；UIEB ep 88/400 后验证集跌 `-0.88 dB`，EUVP-d ep 96/240 后跌 `-0.40 dB`。

---

## 四、Result-to-Claim 核查矩阵

| 拟定宣称 | 判定 | 结论摘要 |
|---|---|---|
| **Claim 1**：帕累托最优效率-质量前沿（0.37M / 1.13G，4/5 FR PSNR #1，15 项 FR 全 Top-3） | **`partial`** | 参数/FLOPs 优势与 LSUI/UIEB/EUVP-d 高 PSNR 属实；但 UFO/EUVP-s 含分辨率红利、Runtime 异构对比无效、UIEB/LSUI 平均 MSE 落后需解释。 |
| **Claim 2**：物理引导多频段光学分解 + 紧凑频域/多尺度主干 | **`no`** | 缺全部模块消融、缺“光学 vs 残差”能量分解、描述与代码不符、`LabColorLoss` 有硬 Bug。 |
| **Claim 3**：强跨域泛化与下游 AUV/ROV 视觉效用（43 指标 + SQUID + DUO） | **`no`** | 仅 U45 NR 指标充分成立；CH60 弱、DUO 缺 Raw/Peer 对照、SIFT 为自仿射匹配、SQUID 未用真实双目与色卡真值。 |

---

## 五、最小高 ROI 补丁计划（从 4.2 分冲刺 7.5+ 分）

### P0：零训练/极低算力止血修复（< 2 GPU-hours，预计 +1.5 分）
1. **修代码硬 Bug**：修复 `LabColorLoss`（sRGB 逆伽马 + Y 通道 `1:2` + 分段阈值）、修复 `data.py` UFO GT 双重缩放、移除/修正 `compute_ccf`、清理 `BENCHMARK_TABLE` 脏数据、对齐模型架构文档描述。
2. **补齐同卡/同协议基线（Raw + 3–4 个核心开源 Peer）**：
   - 同张 A100 复测 MambaCue / WWE-UIE / Phaseformer / WaterNet 的 `Params / FLOPs / Latency`；
   - 立即跑 `DUO` 的 **Raw 原图基线 (`enhancer=None`)** + 核心 peers 对照（并评估“冻结 vs 增强后微调”）；
   - 在 **UFO / EUVP-s 原生 `320×240`** 下复测 `v5_plus`（或同在 `256×256` 下复测 peers），彻底剥离分辨率红利。
3. **升级下游评测真实性**：用 `SQUID.tar.gz` 中的**真实左右双目图像对（`LFT_*` vs `RGT_*`）**做真实跨视角 SIFT+RANSAC 匹配与 Macbeth 色卡还原角误差，替代自仿射匹配。
4. **运行光学 vs 残差能量拆解与 UIEB Top-5 高 MSE 失败图可视化**。

### P1：控制变量核心消融矩阵（~6–10 GPU-hours，UIEB + LSUI，预计 +1.2 分）
- **架构消融（7 组）**：关闭光学算子仅留 U-Net 残差（最关键防御实验）、完整 `v5_plus`、w/o `GlobalToneHead`、w/o `SpectralContextBlock`、单尺度 `ORMBlock`、w/o `r_sub`（同时测提速收益）、w/o `HalfResRefine`/`FullResPolish`。
- **损失精简消融（5 组）**：重点验证移除 `box5_ssim` 后性能是否保持，彻底消除针对 MambaCue 5×5 SSIM 刷分的质疑。

### P2：严谨度与统计显著性（~8–12 GPU-hours，预计 +0.6 分）
- 统一超参 + 3 随机种子（`mean ± std`）+ 逐图配对显著性检验（paired t-test / Wilcoxon）；
- 收敛防过拟合调整（如 UIEB/EUVP-d 合理 epoch + 验证 Clean Tail 有效性）；
- 补齐论文级定性对比图、光学分支分解图与帕累托效率散点图。

### P3：冲刺 IEEE TIP / 顶会加分项（~6 GPU-hours，预计 +0.4 分）
- 边缘设备或 TensorRT FP16 720p/1080p 真实吞吐测算；补入 1–2 个 2024–2025 强轻量/Mamba/频域基线同协议对照。
