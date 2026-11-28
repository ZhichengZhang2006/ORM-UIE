# ORM-UIE V2：实验方案与关键模块实现

版本：2026-11-26 | 基础：Multiband-UIE-portable（115,230 参数）

**目标：优先提高增强性能，保留轻量化主干与显式多频带重建，最终同时评价无参考泛化、检测和局部关键点匹配。** 本文包含可运行的核心 PyTorch 实现，不含项目原始数据、数据划分清单及检测器具体框架适配。已有 CPU 数值和训练步检查，尚无真实数据集训练结果。

## 1. 三项改进及架构

| 改进 | 实现 | 研发目的 |
|---|---|---|
| M1 光学启发颜色补偿 | `Z=G*I+O`，有界乘性增益＋偏置 | 改善颜色、亮度与基础对比度 |
| M2 增益—噪声耦合跨通道子带恢复（核心） | 原池化差分或 Haar；结构化信号协方差、输入噪声方差及低秩 Wiener 型算子 | 补偿弱信号、减少噪声放大，保留有用结构 |
| M3 介质—噪声双轴训练 | 固定介质改变噪声；固定参考改变介质；独立重复观测监督输入域子带噪声方差 | 提高统计估计质量和真实场景泛化 |

```mermaid
flowchart TD
    I[原始 RGB 图像] --> P[原 PixelUnshuffle 4 与轻量卷积主干]
    P --> C[预测 G/O 及各子带统计]
    I --> Z[增益与偏置校正 Z]
    C --> Z
    Z --> W[池化差分 / Haar DWT]
    W --> L[低频]
    W --> D[方向 / 尺度细节子带]
    C --> S[预测 H、s、u、n]
    D --> R[结构化 Wiener 型恢复]
    S --> R
    C --> N[传播噪声 Nbar = H² G² n]
    N --> R
    L --> Y[完整重建 / IDWT]
    R --> Y
    Y --> OUT[增强图像]
    T[训练期：同场景介质与独立噪声扰动] -. 噪声统计监督 .-> S
    T -. 共享参考监督 .-> OUT
```

设计区别：不复制 HVI 颜色空间、扩散桥或大型生成/任务网络；重点是把**颜色补偿与噪声传播同时写入跨通道重建算子**，并直接监督输入子带噪声统计。Haar、仿射变换、Wiener 估计本身不是新理论，三项改进的论文贡献需要实验与近邻方法对照支持。参考前期文献：HVI（CVPR 2025，https://doi.org/10.1109/CVPR52734.2025.00533）、UHD-processer（CVPR 2025，https://doi.org/10.1109/CVPR52734.2025.02153）、WaterGen（ECCV 2026，https://arxiv.org/abs/2606.31147）、DTI-UIE（TIP 2026，https://doi.org/10.1109/TIP.2026.3671595）。MCL-UIE（https://arxiv.org/abs/2610.39183，前期核对为预印本）是应特别对照的近邻。本文不重新开展文献检索。

### 1.1 M1：颜色恢复

\[
Z=G\odot I+O,\qquad G=\exp(\log(g_{\max})\tanh(g)).
\]

初始 `gmax=4`，零初始化输出层，`G=1`、`O=0`。G/O 表示有效校正参数，不声称可识别的真实透射率与背景光。训练域仍为 RGB 编码值（0–1）。若增益饱和比例很高或颜色偏差增大，再探索 `gmax=2`、`gmax=8`，不先做完整网格搜索。

### 1.2 M2：子带恢复

默认 Haar 二级：一个低频、六个细节子带（x、y、xy 每级三个）；保留原三层池化差分作为替代。分解对象为校正图 `Z`，输出不额外叠加原图。对于每个子带 `d`：

\[
x=H\odot d,\quad S=\mathrm{Diag}(s)+uu^\top,\quad N=\mathrm{Diag}(n),
\qquad \bar N=\mathrm{Diag}((H\odot G_j)^2\odot n).
\]

\[
\hat d=\mu+S(S+\bar N+\epsilon I)^{-1}(x-\mu).
\]

`G_j` 是颜色增益在子带网格上的面积平均，`H` 为正对角增益，默认范围 [0.5,2]，`mu` 为局部均值。S 和 N 分别通过正值对角元素及低秩项参数化；采用 Sherman–Morrison 公式，不逐像素调用通用矩阵求逆。统计运算 FP32，秩一向量用小非零初值，避免零梯度。Haar 直接在原生子带尺寸计算。

该式只近似描述局部、冻结系数下的噪声传播：忽略增益空间变化、预测参数对输入噪声的依赖、子带耦合及非对角噪声。S 是学习到的有效目标统计，不是独立测得的真实信号协方差；N 也只在合成重复观测条件下有明确监督。若不做统计监督，A3/A4 的 S/N 只能称为潜在统计参数。B6 备选修正收益门控不是必须模块。

### 1.3 M3：数据与统计监督

固定场景与介质，独立采样噪声：`I1=D(theta,T,eta1)`、`I2=D(theta,T,eta2)`；使用独立于训练输入的额外重复观测 `a,b` 得到每个输入域子带的方差估计：

\[
n_j^*=\tfrac12\operatorname{Avg}_{5\times5}\big[(\mathcal W_j(a-b))^2\big].
\]

固定参考、改变介质时使用同一个目标 T，分别构造噪声标签。介质近似模型独立采样直接衰减和后向散射参数，加入空间缓变照明、轻度模糊与编码值域异方差噪声。人工参考并非无水辐射真值；合成参数范围为研发起点，非真实标定结果。重复差分仅提供局部有效方差样本估计，不能直接宣称完成真实噪声校准。

第一版不增加跨介质一致性损失；两个观测使用同一参考即可。**若同场景分组仅改变批次组织而没有新增监督，不能独立宣称产生了新学习机制。** M3 的核心实证对照为相同合成训练样本、有无独立统计标签。

## 2. 实验顺序与参数预算

优先进行 A1–A6 的实际性能探索，不必在每个数据集上训练所有中间版本。A0 使用原代码，所有第一轮结构对照保持原目标函数与相同更新数。

| ID | 配置 | 参数量（已核算） | 损失/训练数据 |
|---|---|---:|---|
| A0 | 原 Multiband | 115,230 | 原损失、真实成对 |
| A1_raw（诊断） | 仿射颜色，保留原输入频带 | 115,425 | 同 A0；只检验仿射头 |
| A1 | 仿射颜色，分解 Z，池化＋自由 RGB 矩阵 | 115,425 | 同 A0 |
| A2 | 仿射颜色，分解 Z，二级 Haar＋自由 RGB 矩阵 | 117,180 | 同 A0 |
| A3 | A1 的频带，结构化统计算子 | 116,010 | 同 A0 |
| A4 | A2 的频带，结构化统计算子 | 118,350 | 同 A0 |
| A5 | A3/A4 胜者＋双轴数据＋统计监督 | 同胜者 | 原目标锚点＋自适应统计监督 |
| A6 | A5＋简化自适应损失 | 同 A5 | MSE＋自适应 SSIM＋统计监督 |
| B6（可选） | A4＋修正收益门控 | 118,740 | 仅候选恢复有效时探索 |

A1 与 A0 除仿射头外，频带输入也发生了变化（I→Z）；所以需要归因时使用 A1_raw。A1–A4 统一分解 Z，比较 A1/A3 与 A2/A4 时只换恢复算子。A1_raw 可精确继承旧权重至浮点舍入误差，但 A1/A2/A3/A4 不保证旧模型输出一致。统计头初始化是近似恒等，而非严格恒等。

**阶段一（最高优先级）**：UIEB 先完成 A1–A4；同步或随后用 LSUI 验证胜出版本，以 EUVP-d 检验困难退化。若 A3 优于 A4，保留池化，不强行保留 Haar。随后执行 A5、A6，比较相同合成数据、关闭统计标签的对照。若实际吞吐明显变差，先尝试 `rank1=False` 或原生小波网格再判断是否值得保留。

**阶段二（只对胜者）**：Haar 层数 1/2/3；宽度 48/64/96（优先 64）；`rank1=False/True`；`couple=False/True`；合成数据有无及有无统计监督；最后才测试 B6 门控和固定缩略图预测、原尺寸重建（B7）。不做全因子搜索。宽度 96 需重新计算参数与时延，不能自动认定满足预算。

**阶段三（泛化）**：数据集专用训练与混合训练分开；从 UIEB/LSUI/混合训练得到固定权重，直接评价 C60、U45 等未参与训练的数据。UIQM、UCIQE、NIQE 与盲评、失败图共同报告，不按单一无参考指标选择最终权重。

**阶段四（下游）**：先评估原图、A0、A6 最佳增强模型；若任务收益不足，分别进行冻结检测器/局部特征教师监督，再决定是否联合。固定增强器权重，分别报告固定检测器直接接入与配套检测器重新训练两种协议；另一检测器家族完全不参与训练与选模。局部特征统一 K，评价重复率、正确匹配率、几何验证内点率及可用真值下的重投影误差。原尺寸增强优先于先压缩后放大。

## 3. 训练目标与自适应权重

A0–A4 完全保留 `original_loss.py`。A5：`L_original + lambda_stat * L_stat`。A6 简化为：

\[
\mathcal L=\mathcal L_{\mathrm{MSE}}+\lambda_{\mathrm{SSIM}}\mathcal L_{\mathrm{SSIM}}+\lambda_{\mathrm{stat}}\mathcal L_{\mathrm{stat}}.
\]

MSE 直接监督未裁剪输出，SSIM 使用裁剪后的输出，统计损失仅监督具有方差标签的合成样本（对数方差 Smooth L1）。不再叠加颜色、边缘、感知、频域、对抗损失。

对共享投影 `head[0]` 参数计算各项梯度范数，使用 EMA 估计：

\[
g_k=\|\nabla_{\theta_s}\mathcal L_k\|_2,\quad \bar g_k\leftarrow0.9\bar g_k+0.1g_k,
\quad \lambda_k=\mathrm{clip}(\bar g_0/(\bar g_k+\epsilon),0.05,20).
\]

锚点权重恒为 1；仅活动项参与。比值停止梯度，正权重不作为可训练参数；无标签、无梯度或无效梯度的辅助项在该步跳过。零输出层初始化时，共享投影首步梯度为零，先由锚点损失完成一步启动，随后辅助项参与；切换 A5/A6 时重置 EMA。记录每项损失、权重和梯度范数。0.9 与截断范围是数值稳定起点而非理论最优；该方法是共享梯度量级平衡，非完整 GradNorm，也不能保证消除梯度方向冲突。若持续触发上限、梯度相互抵消或验证质量下降，优先减少损失项，不增加固定经验权重集合。

## 4. 初始训练配置与执行要求

| 配置 | 初值 |
|---|---|
| 输入/目标 | 对齐 RGB 256×256，值域 [0,1]，同步几何增强 |
| 主干宽度 | 64 |
| AdamW | lr=1e-3，weight decay=1e-3 |
| Scheduler | 64 epoch cosine，eta_min=4e-5 |
| Batch | 有效 batch=8；A5/A6：6 真实＋2 合成 |
| 数据比例 | 真实:合成=3:1 起点；固定噪声/固定场景轴轮换 |
| 精度 | CUDA BF16 主干，FP32 重建与损失 |
| Grad clip | 5.0 |
| 种子 | 探索 42；最终胜者 42、123、2026 |
| 最佳模型 | 验证集逐图平均 PSNR，兼查 SSIM/ΔE00；独立测试不选模 |

训练数据缺失：原包只有最佳权重、模型、损失和记录，没有原始数据/划分清单/优化器状态。需先接入你们的数据加载器和独立划分；不能把旧验证指标冒充独立测试。阶段一尽量从相同 seed 随机初始化；若利用旧权重微调，必须让 A0 同样微调等量更新，不与随机训练表直接混排。A5 与无统计监督对照应传入相同预生成 synthetic tuple 或使用专用、可复现的合成数据 RNG。正式训练保存 model/optimizer/scheduler/balancer 状态、epoch、配置、种子与划分哈希。

示例 `train_core.py` 是完整 batch 更新接口，不包含数据加载器、微批累积或分布式训练。显存允许时直接 batch=8；若使用原 microbatch=2×4 训练协议，需在外层实现一致的累积及辅助损失的合成样本归一化（不同微批不能简单平均其统计损失），对所有实验使用同一规则。先使用统一 full-batch 协议重新评估 A0。任务微调可将真实检测/几何批次与成对增强批次分别前向，在同一更新中用 `objective(..., extra_tasks=...)` 组合，教师参数冻结但增强图分支必须可微；根据实际检测框架提供 loss adapter，而非使用经过 NMS 的推理输出计算损失。

## 5. 实验评价与阶段门槛

| 数据集（旧验证基线，非独立测试） | PSNR | SSIM | ΔE00 |
|---|---:|---:|---:|
| UIEB | 23.7824 | 0.9051 | 8.9281 |
| LSUI | 29.4882 | 0.9251 | 4.8803 |
| UFO | 28.2494 | 0.8728 | 4.3152 |
| EUVP-s | 29.0965 | 0.8960 | 3.8997 |
| EUVP-d | 22.6701 | 0.9094 | 11.2017 |

来源：原 `Multiband-UIE-portable.zip/records/`。UFO 与旧 Excel 中 UFO-120 未确认同协议。复现实验必须固定图像分辨率、配对关系、划分、指标实现及选择规则。旧 UIEB 为 711 训练/89 验证，按验证 PSNR 选权重。原 EUVP-d 150 轮最佳仍为 53 轮，不优先盲目延长训练。

| 评价维度 | 研发目标（不是承诺） |
|---|---|
| 成对增强 | 争取同协议 PSNR +0.5–1.5 dB；SSIM 保持或提升，ΔE00 降低；首先关注 UIEB、LSUI、EUVP-d |
| 无参考 | 色偏、过饱和与噪声失败案例减少，UIQM/UCIQE/NIQE 共同报告 |
| 检测 | mAP50:95、小目标 AP 提升；未参与训练的教师家族上争取 +1 个百分点 |
| 关键点 | 同 K 下重复率、正确匹配率提升；加入 1 像素平移稳定性测试 |
| 部署 | 参数 ≤0.25M；256 时延尽量 ≤A0 的 1.25 倍；同时测试 512 和实际原分辨率 |

最终提交五个有参考数据集、外部无参考、效率、检测、关键点、消融与跨域表。效率报告完整推理延迟、P95、峰值显存，包含变换和逐元素操作；不能只用卷积 FLOPs 代表总计算。若 A3/A4 无明显真实数据收益，直接保留 A1/A2 最佳版并探索颜色头/训练数据；若 Haar 破坏平移稳定性，回退池化。优先性能探索，待确定最终有效配置再补充多种子及正式论文消融。

## 6. 代码组织与快速启动

```text
orm_uie_v2/
  original_model.py       # 原始模型，未修改
  original_loss.py        # 原始损失，未修改
  orm_model.py            # M1/M2，A1–A4，原尺寸与可选门控
  optical_data.py         # M3 退化渲染、噪声样本及统计标签
  objectives.py           # 统计损失、自适应平衡、可选门控目标
  train_core.py           # 单步训练、PSNR 聚合及任务监督接口
  smoke_test.py           # 数值与训练步检查
  smoke_test_results.json # 本次实际 CPU 检查结果
```

依赖：Python 3.10+、PyTorch（建议沿用已有 CUDA 环境；本次使用 PyTorch 2.10 CPU 检查）。代码无需 PyWavelets、第三方小波库、扩散模型或深度网络。

```bash
cd orm_uie_v2
python smoke_test.py
```

调用示例（`real_x/real_t` 为数据加载器提供的已对齐张量；本片段是项目接入模板）：

```python
import torch
from orm_model import build_model
from objectives import GradientBalance
from train_core import build_optimizer, train_step, psnr_sum_count

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)
model = build_model('A4').to(device)  # A0/A1/A1_raw/A2/A3/A4 可切换
opt, scheduler = build_optimizer(model, epochs=64)
balancer = GradientBalance().to(device)
# A4，真实配对训练：
# log = train_step(model, opt, real_x, real_t)
# A5，选择 A3/A4 胜者，6 个真实样本 + 1 个合成参考：
# log = train_step(model, opt, real_x, real_t, balancer,
#                  syn_target=syn_ref, axis='noise', use_stat=True)
# 下一批 axis='medium'；A6 同样调用 simplified=True，并新建 balancer。
# 每 epoch 调 scheduler.step()；逐批累计 psnr_sum_count 的 sum/count。
# 原尺寸实验：y = model(native_rgb, predictor_side=256).clamp(0, 1)
```

`build_model('A3', couple=False)` 关闭补偿噪声传播；`build_model('A4', rank1=False)` 关闭秩一项；`build_model('A4', levels=1)` 测试一级 Haar；`build_model('A4', width=48)` 进行宽度消融。`gate=True` 启用 B6，可用 `load_stat_candidate(source)` 迁移同配置无门控候选，建议先稳定候选，再低学习率训练门控。`predictor_side=256` 保留原图宽高、补齐网格后计算子带，仅缩放系数预测输入；当前为实验原型，尚未进行原尺寸质量、GPU 速度或平移稳定性验证。

### 6.1 本次代码检查结果

- 原池化分解与 Haar 1–3 级正逆变换通过，最大重建误差约 2.38e-7。
- 结构化 Wiener 公式与显式 3×3 矩阵求解最大绝对误差 3.58e-7。
- A0–A4 前向、A3/A4 的 A5/A6 训练步、B6 门控训练步均产生有限结果；秩一和噪声预测通道有非零梯度。A4 256×256 随机输入执行过前向/反向更新。
- 五个原始 checkpoint 均通过 A1_raw 仿射迁移，最大输出误差约 2.38e-7；另测试 63×91 输入的原尺寸输出形状。
- 未运行真实数据集训练、GPU BF16、端到端时延、检测或关键点实验；CPU 随机张量检查不能代表增强效果。完整记录见配套源码包中的 JSON。

## 7. 关键模块完整代码

以下代码与配套源码包相同。两个原始文件保留原包内容，仅重命名为 `original_model.py`、`original_loss.py`；可直接使用源码包，或从原 ZIP 拷贝并按下面各代码块创建文件。

### 7.1 `orm_model.py` — 核心模型：池化/Haar、多频带统计算子、权重迁移

```python
"""ORM-UIE research prototype; input/output RGB code values (float, [0,1])."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from original_model import ConvBlock, MultibandEnhancer


def resize(x, size):
    if x.shape[-2:] == tuple(size):
        return x
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def pad_grid(x, levels=2):
    m = max(8, 2 ** levels)
    h, w = x.shape[-2:]
    return F.pad(x, (0, (-w) % m, 0, (-h) % m), mode='replicate')


def haar_dwt(x):
    """Orthonormal 2D Haar; detail order: x, y, xy; even H,W."""
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a+b+c+d)*0.5, ((a-b+c-d)*0.5,
                            (a+b-c-d)*0.5, (a-b-c+d)*0.5)


def haar_idwt(low, details):
    x, y, xy = details
    a = (low+x+y+xy)*0.5
    b = (low-x+y-xy)*0.5
    c = (low+x-y-xy)*0.5
    d = (low-x-y+xy)*0.5
    # Channel-major packing matches pixel_shuffle's 2x2 layout.
    return F.pixel_shuffle(torch.stack((a,b,c,d), dim=2).flatten(1,2), 2)


def decompose(x, kind, levels=2):
    if kind == 'pool':
        prev, bands = x, []
        for stride in (2,4,8):
            low = resize(F.avg_pool2d(x, stride), x.shape[-2:])
            bands.append(prev-low)
            prev = low
        return prev, bands
    if kind != 'haar':
        raise ValueError(kind)
    low, bands = x, []
    for _ in range(levels):
        low, details = haar_dwt(low)
        bands.extend(details)
    return low, bands


def reconstruct(low, bands, kind, levels=2):
    if kind == 'pool':
        return low + sum(bands)
    for j in reversed(range(levels)):
        low = haar_idwt(low, bands[3*j:3*j+3])
    return low


def structured_wiener(x, s, u, noise, eps=1e-7):
    """S=diag(s)+uu^T; noise=diag(noise). All tensors Bx3xhxw, FP32.
    Computes S(S+diag(noise)+eps*I)^-1 (x-mu)+mu without matrix inverse.
    """
    mu = F.avg_pool2d(F.pad(x, (1,1,1,1), mode='replicate'), 3, stride=1)
    z = x - mu
    a = s + noise + eps
    z_a = z/a
    u_a = u/a
    w = z_a - u_a * ((u*z_a).sum(1,keepdim=True) /
                     (1+(u*u_a).sum(1,keepdim=True)))
    # S*w = z - (diag(noise)+eps*I)*w.
    return x - (noise+eps)*w


class ORMUIE(nn.Module):
    """A1/A2: free cross-channel matrices; A3/A4: structured statistics.
    A1_raw is an optional exact affine-only bridge to the archived model.
    """
    def __init__(self, kind='pool', operator='free', width=64, levels=2,
                 gmax=4., hmax=2., couple=True, rank1=True, raw_bands=False,
                 gate=False):
        super().__init__()
        if kind not in ('pool','haar') or operator not in ('free','stat'):
            raise ValueError('unknown configuration')
        if width % 4 or levels not in (1,2,3) or min(gmax,hmax)<1:
            raise ValueError('invalid width/levels/gain range')
        if raw_bands and (kind!='pool' or operator!='free'):
            raise ValueError('raw_bands is only the affine-only pool control')
        if gate and operator!='stat':
            raise ValueError('gate needs statistical operator')
        self.kind, self.operator, self.levels = kind, operator, levels
        self.gmax, self.hmax = gmax,hmax
        self.couple, self.rank1 = couple,rank1
        self.raw_bands, self.gate = raw_bands,gate
        self.n_bands = 3 if kind=='pool' else 3*levels
        self.block = 9 if operator=='free' else 12+int(gate)
        # Same module names and initialization order as archived backbone.
        self.stem = nn.Conv2d(51,width,3,padding=1)
        self.local = nn.Sequential(ConvBlock(width),ConvBlock(width,2),ConvBlock(width))
        self.down = nn.Conv2d(width,width,3,stride=2,padding=1)
        self.context = nn.Sequential(ConvBlock(width),ConvBlock(width,2),
                                     ConvBlock(width,4),ConvBlock(width))
        self.summary = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(width,width,1),nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(2*width,width,1),nn.SiLU(),nn.Conv2d(width,51,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1] = nn.Conv2d(width,6+self.n_bands*self.block,1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def predict(self, image):
        packed = F.pixel_unshuffle(image,4)
        scene = packed.unflatten(1,(3,16)).mean(2).mean((-2,-1),keepdim=True)
        scene = scene.expand(-1,-1,*packed.shape[-2:])
        local = self.local(self.stem(torch.cat((2*packed-1,2*scene-1),dim=1)))
        context = self.context(self.down(local))
        context = context+self.summary(context)
        return self.head(torch.cat((local,resize(context,local.shape[-2:])),dim=1))

    def forward(self, image, return_aux=False, predictor_side=None):
        """predictor_side=None: archived-scale protocol; 256: native-resolution experiment.
        Do NOT assume native-resolution mode matches the training distribution.
        """
        h,w = image.shape[-2:]
        raw = pad_grid(image.float(),self.levels)
        if predictor_side is None:
            thumb = raw
        else:
            if predictor_side < 8 or predictor_side % 8:
                raise ValueError('predictor_side must be >=8 and divisible by 8')
            # Preserve aspect ratio, then pad to multiples of 8.
            scale = min(1.,predictor_side/max(h,w))
            th,tw = max(1,round(h*scale)),max(1,round(w*scale))
            thumb = resize(image.float(),(th,tw))
            thumb = pad_grid(thumb,self.levels)
        coarse = self.predict(thumb)
        # Explicitly leave AMP for gain, statistics, reconstruction.
        with torch.autocast(device_type=image.device.type,enabled=False):
            coarse = coarse.float()
            grids = {}
            def up(p, size):
                if predictor_side is None:
                    return resize(p,size)
                # Sample one coefficient block at a time. Map unpadded native
                # pixel centers to the valid portion of the padded thumbnail.
                size = tuple(size)
                if size not in grids:
                    dh,dw = size
                    rh,rw = raw.shape[-2:]
                    ph,pw = thumb.shape[-2:]
                    yy = ((torch.arange(dh,device=p.device,dtype=p.dtype)+.5)
                          *rh/dh/h).clamp(max=1.-.5/th)*th/ph
                    xx = ((torch.arange(dw,device=p.device,dtype=p.dtype)+.5)
                          *rw/dw/w).clamp(max=1.-.5/tw)*tw/pw
                    gy,gx = torch.meshgrid(2*yy-1,2*xx-1,indexing='ij')
                    grids[size] = torch.stack((gx,gy),dim=-1)[None].expand(p.shape[0],-1,-1,-1)
                return F.grid_sample(p,grids[size],mode='bilinear',padding_mode='border',align_corners=False)
            g,o = up(coarse[:,:6],raw.shape[-2:]).chunk(2,dim=1)
            G = torch.exp(math.log(self.gmax)*g.tanh())
            Z = G*raw+o
            low,bands = decompose(raw if self.raw_bands else Z,self.kind,self.levels)
            blocks = coarse[:,6:].split(self.block,dim=1)
            out_bands, ns, aux_bands = [],[],[]
            for d,p in zip(bands,blocks):
                p = up(p,d.shape[-2:])
                if self.operator=='free':
                    a = 0.75*p.tanh().unflatten(1,(3,3))
                    v = d+(a*d[:,None]).sum(2)
                else:
                    ph,ps,pu,pn = p[:,:12].chunk(4,dim=1)
                    H = torch.exp(math.log(self.hmax)*ph.tanh())
                    # Effective variance in input-code-value wavelet units.
                    # Positive, bounded through log-space; initial s=1e-2, n=1e-5.
                    s = torch.exp((math.log(1e-2)+ps).clamp(-16.,2.))
                    n = torch.exp((math.log(1e-5)+pn).clamp(-16.,0.))
                    # Nonzero initial u prevents zero derivative of uu^T.
                    u = (0.005+0.1*pu.tanh()) if self.rank1 else torch.zeros_like(pu)
                    Gj = F.adaptive_avg_pool2d(G,d.shape[-2:])
                    noise = (H*Gj).square()*n if self.couple else n
                    v = structured_wiener(H*d,s,u,noise)
                    q = None
                    if self.gate:
                        q = p[:,12:13].sigmoid()
                        v0 = v
                        v = d+q*(v-d)
                    ns.append(n)
                    if return_aux and self.gate:
                        aux_bands.append((d,v0,q))
                out_bands.append(v)
            y = reconstruct(low,out_bands,self.kind,self.levels)
            if self.raw_bands:
                y = y+(Z-raw)
            y = y[...,:h,:w]
        if return_aux:
            return y, {'n':ns,'G':G,'gate':aux_bands}
        return y

    @torch.no_grad()
    def load_archived(self, state):
        """Optional warm start. Copies backbone; A1 pool/free also copies matrices.
        Only raw_bands=True guarantees matching archived output (up to rounding).
        Haar/stat heads are new. state is checkpoint['model'] or bare state_dict.
        """
        own = self.state_dict()
        for k,v in state.items():
            if k not in ('head.2.weight','head.2.bias'):
                if k not in own or own[k].shape!=v.shape:
                    raise ValueError(f'incompatible archived tensor: {k}')
                own[k].copy_(v)
        for name in ('weight','bias'):
            k='head.2.'+name
            own[k].zero_()
            own[k][3:6].copy_(state[k][:3]) # G starts at 1; O is old color residual.
            if self.kind=='pool' and self.operator=='free':
                own[k][6:].copy_(state[k][3:])
        self.load_state_dict(own,strict=True)

    @torch.no_grad()
    def load_stat_candidate(self, source):
        """Optional B6: initialize a gated model from an ungated stat model.
        Requires identical width/kind/levels/couple/rank1 and gain ranges.
        q starts close to 1, not exactly 1; retrain and validate gate separately.
        """
        if not self.gate or source.gate or source.operator!='stat':
            raise ValueError('requires gated target and ungated statistical source')
        for name in ('kind','levels','couple','rank1','gmax','hmax','n_bands'):
            if getattr(self,name)!=getattr(source,name):
                raise ValueError(f'configuration mismatch: {name}')
        src,own=source.state_dict(),self.state_dict()
        for k,v in src.items():
            if k not in ('head.2.weight','head.2.bias'):
                own[k].copy_(v)
        for name in ('weight','bias'):
            k='head.2.'+name
            own[k].zero_()
            own[k][:6].copy_(src[k][:6])
            for j in range(self.n_bands):
                a,b=6+13*j,6+12*j
                own[k][a:a+12].copy_(src[k][b:b+12])
                if name=='bias':
                    own[k][a+12]=4.
        self.load_state_dict(own,strict=True)


def build_model(variant, **kw):
    if variant=='A0':
        if kw:
            raise ValueError('A0 uses archived fixed settings')
        return MultibandEnhancer()
    configs = {'A1':('pool','free'), 'A1_raw':('pool','free'),
               'A2':('haar','free'), 'A3':('pool','stat'), 'A4':('haar','stat')}
    kind,op = configs[variant]
    return ORMUIE(kind=kind,operator=op,raw_bands=(variant=='A1_raw'),**kw)
```

### 7.2 `optical_data.py` — 介质—噪声双轴训练及统计监督

```python
"""Controlled, approximate underwater degradation; not a calibrated renderer."""
import torch
from torch.nn import functional as F
from orm_model import decompose, pad_grid


def srgb_to_linear(x):
    return torch.where(x<=0.04045,x/12.92,((x+0.055)/1.055).pow(2.4))


def linear_to_srgb(x):
    x=x.clamp(0,1)
    return torch.where(x<=0.0031308,12.92*x,1.055*x.clamp_min(1e-8).pow(1/2.4)-0.055)


def uniform(x, shape, lo, hi):
    return lo+(hi-lo)*torch.rand(shape,device=x.device,dtype=x.dtype)


@torch.no_grad()
def render_medium(target):
    """Independent effective direct/backscatter coefficients, smooth fields,
    mild blur, nonuniform lighting. Ranges are uncalibrated starting values.
    Noise is applied later in RGB code-value space, not sensor RAW.
    """
    t=target.float().clamp(0,1)
    b,_,h,w=t.shape
    shape=(b,3,1,1)
    depth=F.interpolate(uniform(t,(b,1,4,4),0.1,1.3),size=(h,w),mode='bilinear',align_corners=False)
    beta_d=torch.cat([uniform(t,(b,1,1,1),a,z) for a,z in ((.15,2.2),(.1,1.35),(.1,1.5))],dim=1)
    beta_b=uniform(t,shape,.1,1.8)
    td,tb=(-beta_d*depth).exp(),(-beta_b*depth).exp()
    bg=uniform(t,shape,.03,.5)
    illumination=F.interpolate(uniform(t,(b,1,3,3),.65,1.2),size=(h,w),mode='bilinear',align_corners=False)
    j=srgb_to_linear(t)*illumination
    direct=j*td
    smooth=F.avg_pool2d(F.pad(direct,(1,1,1,1),mode='reflect'),3,stride=1)
    blur=uniform(t,(b,1,1,1),0.,.5)
    return linear_to_srgb((1-blur)*direct+blur*smooth+bg*(1-tb))


@torch.no_grad()
def noise_law(clean):
    b=clean.shape[0]
    read=uniform(clean,(b,3,1,1),.002,.012)
    shot=uniform(clean,(b,3,1,1),.00002,.001)
    return read.square()+shot*clean.clamp(0,1)


@torch.no_grad()
def observe(clean,var):
    return (clean+torch.randn_like(clean)*var.sqrt()).clamp(0,1)


@torch.no_grad()
def noise_targets(a,b,kind,levels=2):
    """Independent paired observations, 1/2 E[(W(a)-W(b))^2].
    Smooth local sample estimator; same decomposition as model, before gain.
    Clipping means targets are effective observed variance, not RAW variance.
    """
    _, ds=decompose(pad_grid(a.float()-b.float(),levels),kind,levels)
    return [F.avg_pool2d(F.pad(.5*d.square(),(2,2,2,2),mode='replicate'),5,stride=1)
            for d in ds]


@torch.no_grad()
def synthetic_group(target, kind, levels=2, axis='noise'):
    """Returns 2B inputs, their common targets, and 2B variance labels per band.
    Labels use independent replicate noise, not the actual training realization.
    """
    c1=render_medium(target)
    v1=noise_law(c1)
    i1=observe(c1,v1)
    n1=noise_targets(observe(c1,v1),observe(c1,v1),kind,levels)
    if axis=='noise':
        i2=observe(c1,v1)
        n2=n1
    elif axis=='medium':
        c2=render_medium(target)
        v2=noise_law(c2)
        i2=observe(c2,v2)
        n2=noise_targets(observe(c2,v2),observe(c2,v2),kind,levels)
    else:
        raise ValueError(axis)
    return torch.cat((i1,i2)),torch.cat((target,target)),[torch.cat((a,b)) for a,b in zip(n1,n2)]
```

### 7.3 `objectives.py` — 精简损失与共享梯度自适应平衡

```python
"""Minimal objectives and adaptive weighting on shared predictor gradients."""
import torch
from torch import nn
from torch.nn import functional as F
from original_loss import training_loss, local_ssim
from orm_model import decompose, pad_grid


def noise_stat_loss(pred_n, target_n, idx, floor=1e-7):
    if len(pred_n)!=len(target_n) or not pred_n:
        raise ValueError('noise-label layout must match the model')
    terms=[]
    for p,t in zip(pred_n,target_n):
        p=p[idx].float()
        t=t.detach().float()
        if p.shape!=t.shape:
            raise ValueError(f'noise shape {p.shape} != {t.shape}')
        # Robust relative error in variance, not in standard deviation.
        terms.append(F.smooth_l1_loss((p+floor).log(),(t+floor).log()))
    return torch.stack(terms).mean()


class GradientBalance(nn.Module):
    """Anchor reconstruction weight at 1; match EMA shared-gradient norms.
    Not GradNorm proper: no relative task-training-rate objective.
    Update only active losses; zero/unused gradients are skipped for that step.
    Clamps are stability safeguards, not optimal hyperparameter claims.
    """
    def __init__(self, names=('ssim','stat','det','key','gate'), beta=.9,
                 lower=.05, upper=20., eps=1e-12):
        super().__init__()
        self.names=tuple(names)
        self.beta,self.lower,self.upper,self.eps=beta,lower,upper,eps
        self.register_buffer('ema',torch.zeros(1+len(names)))
        self.register_buffer('seen',torch.zeros(1+len(names),dtype=torch.bool))

    def _norm(self, loss, shared):
        if not loss.requires_grad:
            return None
        g=torch.autograd.grad(loss,shared,retain_graph=True,allow_unused=True)
        q=[v.detach().float().square().sum() for v in g if v is not None]
        if not q:
            return None
        return torch.stack(q).sum().sqrt()

    @torch.no_grad()
    def _update(self,k,v):
        v=v.to(self.ema)
        if self.seen[k]:
            self.ema[k].lerp_(v,1-self.beta)
        else:
            self.ema[k].copy_(v)
            self.seen[k]=True

    def forward(self, anchor, extras, shared):
        shared=tuple(p for p in shared if p.requires_grad)
        if not shared:
            raise ValueError('no shared trainable parameters')
        norm0=self._norm(anchor,shared)
        # Do not update relative weights when the reference gradient is invalid.
        if norm0 is None or not bool(torch.isfinite(norm0) & (norm0>self.eps)):
            return anchor, {k:0. for k in extras}
        self._update(0,norm0)
        total=anchor
        weights={}
        for name,value in extras.items():
            k=1+self.names.index(name)
            norm=self._norm(value,shared)
            if norm is None or not bool(torch.isfinite(norm) & (norm>self.eps)):
                weights[name]=0.
                continue
            self._update(k,norm)
            weight=(self.ema[0]/self.ema[k].clamp_min(self.eps)).clamp(self.lower,self.upper).detach().clone()
            total=total+weight*value
            weights[name]=float(weight)
        return total,weights


def objective(model, prediction, target, raw, aux=None, labels=None,
              syn_idx=None, balancer=None, simplified=False, extra_tasks=None):
    """A0-A4: original loss. A5: original anchor+stat; A6: MSE+SSIM+stat."""
    pred,tgt,raw=prediction.float(),target.float(),raw.float()
    extras={}
    if simplified:
        anchor=F.mse_loss(pred,tgt) # no output clamp: penalize out-of-range values
        extras['ssim']=1-local_ssim(pred.clamp(0,1),tgt)
    else:
        anchor=training_loss(pred,tgt,raw)
    if labels is not None:
        if aux is None or syn_idx is None:
            raise ValueError('missing statistical supervision inputs')
        extras['stat']=noise_stat_loss(aux['n'],labels,syn_idx)
    if extra_tasks:
        extras.update(extra_tasks)
    if not extras:
        return anchor,{}
    if balancer is None:
        raise ValueError('adaptive balancer required for auxiliary losses')
    # The final shared projection *before* split output channels.
    return balancer(anchor,extras,model.head[0].parameters())


def gate_loss(model, target, aux, floor=1e-8):
    """Optional B6: detached squared-error line-segment interpolation target."""
    _, bands=decompose(pad_grid(target.float(),model.levels),model.kind,model.levels)
    terms=[]
    for (d,v,q),t in zip(aux['gate'],bands):
        with torch.no_grad():
            r=v.detach()-d.detach()
            denom=r.square().sum(1,keepdim=True)
            q_star=((r*(t-d.detach())).sum(1,keepdim=True)/(denom+floor)).clamp(0,1)
            valid=(denom>10*floor).float()
        terms.append(((q-q_star).abs()*valid).sum()/valid.sum().clamp_min(1))
    return torch.stack(terms).mean()
```

### 7.4 `train_core.py` — 训练入口、评估及任务监督接口

```python
"""Reference full-batch step; dataset loading and task adapters are project-specific."""
import torch
from torch.nn import functional as F
from orm_model import ORMUIE,build_model
from optical_data import synthetic_group
from objectives import GradientBalance,objective,gate_loss


def build_optimizer(model, epochs=64):
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=4e-5)
    return opt,sched


def train_step(model, optimizer, raw, target, balancer=None,
               syn_target=None, axis='noise', use_stat=False,
               simplified=False, amp=True, use_gate_loss=False, synthetic=None):
    """For A5/A6 use 6 real pairs + 1 reference -> 2 synthetic pairs.
    Pass the same pre-generated synthetic tuple to the no-stat control.
    raw/target must be aligned, RGB [0,1]; tensors already on device.
    A0 expects archived 256x256/divisible input. Scheduler steps once per epoch.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    labels=None
    syn_idx=None
    if syn_target is not None and synthetic is not None:
        raise ValueError('choose syn_target or pre-generated synthetic, not both')
    if syn_target is not None or synthetic is not None:
        if not isinstance(model,ORMUIE):
            raise ValueError('synthetic helper expects a configurable ORMUIE model')
        a,b,n=(synthetic if synthetic is not None else
               synthetic_group(syn_target,model.kind,model.levels,axis))
        first=raw.shape[0]
        raw,target=torch.cat((raw,a)),torch.cat((target,b))
        syn_idx=slice(first,raw.shape[0])
        if use_stat:
            if model.operator!='stat':
                raise ValueError('stat requires structured model')
            labels=n
    elif use_stat:
        raise ValueError('stat supervision requires synthetic samples')
    dev=raw.device.type
    with torch.autocast(device_type=dev,dtype=torch.bfloat16,enabled=(amp and dev=='cuda')):
        if isinstance(model,ORMUIE):
            pred,aux=model(raw,return_aux=True)
        else:
            pred,aux=model(raw),None
    extras={}
    if use_gate_loss:
        if not isinstance(model,ORMUIE) or not model.gate:
            raise ValueError('gate must be enabled')
        extras['gate']=gate_loss(model,target,aux)
    loss,weights=objective(model,pred,target,raw,aux,labels,syn_idx,
                           balancer,simplified,extras)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('non-finite loss')
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    optimizer.step()
    return {'loss':float(loss.detach()),'grad_norm':float(grad),'weights':weights}


@torch.no_grad()
def psnr_sum_count(model,raw,target):
    model.eval()
    y=model(raw).float().clamp(0,1)
    mse=(y-target.float()).square().mean((1,2,3)).clamp_min(1e-12)
    return float((-10*mse.log10()).sum()),int(raw.shape[0])


def freeze_teacher(teacher):
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def task_feature_loss(teacher,enhanced,reference):
    """Teacher adapter must return aligned differentiable tensor feature maps.
    Apply identical normalization before each teacher call in the adapter.
    No no_grad around enhanced! This is feature supervision, not detector loss.
    """
    with torch.no_grad():
        t=teacher(reference)
    y=teacher(enhanced.clamp(0,1))
    return F.l1_loss(y,t)


def detection_loss(detector, loss_adapter, enhanced, annotations):
    """loss_adapter(detector, image, annotations) returns scalar training loss.
    Must bypass NMS/inference-only code, keep detector params frozen and BN fixed.
    For frameworks requiring a training-mode head, implement that in adapter.
    """
    return loss_adapter(detector,enhanced.clamp(0,1),annotations)


def keypoint_score_loss(teacher, enhanced_a, enhanced_b, grid_a_to_b, valid):
    """Teacher returns pre-NMS dense score maps [B,1,h,w] (same convention).
    grid_a_to_b [B,h,w,2]: for each A score-map cell, sample location in B,
    normalized for align_corners=False. valid [B,1,h,w] excludes occlusion/outside.
    Teacher output on B is stop-gradient; paired reference supervision remains.
    """
    score_a=teacher(enhanced_a.clamp(0,1))
    with torch.no_grad():
        score_b=teacher(enhanced_b.clamp(0,1))
        score_warp=F.grid_sample(score_b,grid_a_to_b,mode='bilinear',
                                 padding_mode='zeros',align_corners=False)
    valid=valid.to(score_a)
    return ((score_a-score_warp).abs()*valid).sum()/valid.sum().clamp_min(1)
```

### 7.5 `smoke_test.py` — 可执行数值和训练步检查

```python
import json, pathlib, zipfile, io
import torch
from torch.nn import functional as F
from orm_model import (build_model, decompose, reconstruct, structured_wiener)
from objectives import GradientBalance
from train_core import build_optimizer,train_step
from optical_data import synthetic_group

torch.set_num_threads(2)
torch.manual_seed(42)
report={}
x=torch.rand(1,3,64,72)
for kind in ('pool','haar'):
    for levels in (1,2,3):
        l,b=decompose(x,kind,levels)
        err=(reconstruct(l,b,kind,levels)-x).abs().max().item()
        assert err<1e-6
        report[f'roundtrip_{kind}_{levels}']=err
# Verify closed-form operator against dense matrix solve, with same local mean.
z=torch.randn(2,3,8,8)
s=torch.rand_like(z)*.1+.001
u=torch.randn_like(z)*.1
n=torch.rand_like(z)*.01+1e-6
mu=F.avg_pool2d(F.pad(z,(1,1,1,1),mode='replicate'),3,stride=1)
vec=lambda a:a.permute(0,2,3,1)
S=torch.diag_embed(vec(s))+vec(u)[...,None]*vec(u)[...,None,:]
N=torch.diag_embed(vec(n)+1e-7)
dense=vec(mu)+(S@torch.linalg.solve(S+N,vec(z-mu)[...,None])).squeeze(-1)
err=(vec(structured_wiener(z,s,u,n))-dense).abs().max().item()
assert err<1e-5
report['wiener_dense_max_error']=err
for v in ('A0','A1','A1_raw','A2','A3','A4'):
    m=build_model(v)
    y=m(x)
    assert y.shape==x.shape and torch.isfinite(y).all()
    report[v]={'params':sum(p.numel() for p in m.parameters()),
               'initial_max_error':(y-x).abs().max().item()}
    if v in ('A3','A4'):
        optimizer,_=build_optimizer(m)
        bal=GradientBalance()
        # A5 then A6 optimizer-step checks; random data, not a quality evaluation.
        report[v]['A5_step']=train_step(m,optimizer,x,torch.rand_like(x),bal,x,
                                         axis='noise',use_stat=True,amp=False)
        grad=m.head[-1].weight.grad[6:].reshape(m.n_bands,m.block,*m.head[-1].weight.shape[1:])
        report[v]['u_gradient_norm']=float(grad[:,6:9].norm())
        report[v]['n_gradient_norm']=float(grad[:,9:12].norm())
        assert grad[:,6:9].norm()>0 and grad[:,9:12].norm()>0
        report[v]['A5_active_step']=train_step(m,optimizer,x,torch.rand_like(x),bal,x,
                                                axis='noise',use_stat=True,amp=False)
        assert report[v]['A5_active_step']['weights']['stat']>0
        bal=GradientBalance() # reset EMA when changing the anchor definition
        report[v]['A6_step']=train_step(m,optimizer,x,torch.rand_like(x),bal,x,
                                         axis='medium',use_stat=True,simplified=True,amp=False)
        assert report[v]['A6_step']['weights']['stat']>0 and report[v]['A6_step']['weights']['ssim']>0
        assert torch.isfinite(m(x)).all()
    if v!='A0':
        with torch.no_grad():
            odd=torch.rand(1,3,63,91)
            native=m(odd,predictor_side=64)
            assert native.shape==odd.shape and torch.isfinite(native).all()
            report[v]['native_shape']=list(native.shape)
# Check parameter and forward on actual archived checkpoint, if present beside package.
archive=pathlib.Path(__file__).resolve().parent.parent/'Multiband-UIE-portable.zip'
if archive.exists():
    report['archived_A1_raw_max_errors']={}
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if not name.endswith('.pt'):
                continue
            ckpt=torch.load(io.BytesIO(zf.read(name)),map_location='cpu',weights_only=True)
            state=ckpt['model']
            base=build_model('A0');base.load_state_dict(state)
            m=build_model('A1_raw');m.load_archived(state)
            with torch.no_grad():
                err=(base(x)-m(x)).abs().max().item()
            assert err<1e-5
            report['archived_A1_raw_max_errors'][pathlib.Path(name).name]=err
source=build_model('A4')
source_opt,_=build_optimizer(source)
train_step(source,source_opt,x,torch.rand_like(x),amp=False)
m=build_model('A4',gate=True)
m.load_stat_candidate(source)
opt,_=build_optimizer(m)
bal=GradientBalance()
report['B6_gate_warmup']=train_step(m,opt,x,torch.rand_like(x),bal,
                                  simplified=True,amp=False,use_gate_loss=True)
report['B6_gate_active_step']=train_step(m,opt,x,torch.rand_like(x),bal,
                                  simplified=True,amp=False,use_gate_loss=True)
assert report['B6_gate_active_step']['weights']['gate']>0
# At actual archived resolution (one random sample), forward+backward.
x256=torch.rand(1,3,256,256)
m=build_model('A4')
opt,_=build_optimizer(m)
report['A4_256_step']=train_step(m,opt,x256,torch.rand_like(x256),amp=False)
assert torch.isfinite(m(x256)).all()
print(json.dumps(report,indent=2,ensure_ascii=False))
```

### 7.6 CPU 检查原始结果

```json
{
  "roundtrip_pool_1": 5.960464477539063e-08,
  "roundtrip_pool_2": 5.960464477539063e-08,
  "roundtrip_pool_3": 5.960464477539063e-08,
  "roundtrip_haar_1": 1.7881393432617188e-07,
  "roundtrip_haar_2": 1.7881393432617188e-07,
  "roundtrip_haar_3": 2.384185791015625e-07,
  "wiener_dense_max_error": 3.5762786865234375e-07,
  "A0": {
    "params": 115230,
    "initial_max_error": 0.0
  },
  "A1": {
    "params": 115425,
    "initial_max_error": 5.960464477539063e-08,
    "native_shape": [
      1,
      3,
      63,
      91
    ]
  },
  "A1_raw": {
    "params": 115425,
    "initial_max_error": 5.960464477539063e-08,
    "native_shape": [
      1,
      3,
      63,
      91
    ]
  },
  "A2": {
    "params": 117180,
    "initial_max_error": 1.7881393432617188e-07,
    "native_shape": [
      1,
      3,
      63,
      91
    ]
  },
  "A3": {
    "params": 116010,
    "initial_max_error": 0.0006772875785827637,
    "A5_step": {
      "loss": -1.7414501905441284,
      "grad_norm": 4.265584945678711,
      "weights": {
        "stat": 0.0
      }
    },
    "u_gradient_norm": 0.00012832785432692617,
    "n_gradient_norm": 0.0010328690987080336,
    "A5_active_step": {
      "loss": 5.358651638031006,
      "grad_norm": 5.635261058807373,
      "weights": {
        "stat": 5.352625846862793
      }
    },
    "A6_step": {
      "loss": 0.9489587545394897,
      "grad_norm": 0.277506560087204,
      "weights": {
        "ssim": 0.47435200214385986,
        "stat": 0.4461866021156311
      }
    },
    "native_shape": [
      1,
      3,
      63,
      91
    ]
  },
  "A4": {
    "params": 118350,
    "initial_max_error": 0.0007364749908447266,
    "A5_step": {
      "loss": -1.2442580461502075,
      "grad_norm": 6.5715508460998535,
      "weights": {
        "stat": 0.0
      }
    },
    "u_gradient_norm": 4.245178934070282e-05,
    "n_gradient_norm": 0.00034288529423065484,
    "A5_active_step": {
      "loss": 0.09998536109924316,
      "grad_norm": 4.282159805297852,
      "weights": {
        "stat": 0.6331056356430054
      }
    },
    "A6_step": {
      "loss": 0.3706589937210083,
      "grad_norm": 0.061568696051836014,
      "weights": {
        "ssim": 0.14593283832073212,
        "stat": 0.07524623721837997
      }
    },
    "native_shape": [
      1,
      3,
      63,
      91
    ]
  },
  "archived_A1_raw_max_errors": {
    "EUVP-d-150ep.pt": 1.1920928955078125e-07,
    "EUVP-s-64ep.pt": 2.384185791015625e-07,
    "LSUI-64ep.pt": 1.1920928955078125e-07,
    "UFO-64ep.pt": 2.384185791015625e-07,
    "UIEB-64ep.pt": 2.384185791015625e-07
  },
  "B6_gate_warmup": {
    "loss": 14.64344596862793,
    "grad_norm": 0.4655907452106476,
    "weights": {
      "ssim": 14.45016860961914,
      "gate": 0.0
    }
  },
  "B6_gate_active_step": {
    "loss": 17.612834930419922,
    "grad_norm": 0.7576099634170532,
    "weights": {
      "ssim": 14.814004898071289,
      "gate": 20.0
    }
  },
  "A4_256_step": {
    "loss": -0.33355727791786194,
    "grad_norm": 1.692704200744629,
    "weights": {}
  }
}
```

