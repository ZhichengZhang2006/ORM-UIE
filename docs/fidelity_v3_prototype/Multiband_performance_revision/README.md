# Multiband：保真性能优先的最小改动原型

这是**未训练研究原型**。它不依赖、更不包含上一版 ORM 的统计协方差/小波网络；直接在用户原始 Multiband 上增加仿射增益和可选子像素残差，并提供可折叠的训练分支。它用于检验输出表达能力，不声称已改善 PSNR/SSIM。

## 文件

- `model.py`：用户上传的原模型，未修改。
- `compact_revision.py`：仿射头、子像素残差头、训练分支及精确折叠。
- `audit.py`：参数、卷积 MAC、前向、梯度、旧权重兼容和折叠数值检查。
- `audit.json`：本次 CPU FP32 的实际检查结果。

## 运行

环境：Python 3.10+、PyTorch。本次在 PyTorch 2.10 CPU 上检查，未测试 CUDA/BF16。

```bash
python audit.py
# 同时检查原包五份权重，传入真实目录：
python audit.py --checkpoint-dir /your/Multiband-UIE-portable/checkpoints
```

```python
import torch
from compact_revision import CompactFidelityEnhancer, add_training_reparam, fuse_for_deployment

model = CompactFidelityEnhancer(affine=True, residual=True, gmax=4.)
# 可选旧权重迁移；新头初始化保证原输出保持不变。
# old = torch.load('UIEB-64ep.pt', map_location='cpu', weights_only=True)
# model.load_archived(old['model'])

# 可选训练期分支；应在创建 optimizer 之前调用。
model = add_training_reparam(model)
model.train()
x, target = torch.rand(1, 3, 256, 256), torch.rand(1, 3, 256, 256)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
optimizer.zero_grad(set_to_none=True)
loss = (model(x) - target).square().mean()
loss.backward()
optimizer.step()

# 正式训练完成后才折叠；保存部署版，不能在折叠后继续使用旧 optimizer。
deployed = fuse_for_deployment(model)
torch.save({'model': deployed.state_dict(),
            'config': {'affine': True, 'residual': True, 'gmax': 4.}}, 'deployed.pt')
ckpt = torch.load('deployed.pt', map_location='cpu', weights_only=True)
restored = CompactFidelityEnhancer(**ckpt['config'])
restored.load_state_dict(ckpt['model'], strict=True)
restored.eval()
with torch.no_grad():
    output = restored(x).clamp(0, 1)
```

`load_archived` 仅用于原始30通道头；部署版使用常规 `load_state_dict`。训练期分支 checkpoint 要先构造同配置的 `add_training_reparam` 模型再载入，不能把两种状态字典混用。

输入与原模型相同：NCHW、RGB float、[0,1]、H/W不小于8且为4的倍数。未改变原图频带定义；残差不作硬高通或硬收缩，以检验其自由补偿能力。部署时仅最后投影从30通道变为81通道，PixelShuffle将48个低分辨率通道重排为3通道原尺寸残差。

实测检查：118545部署参数，256输入的卷积 MAC为289411072；不包括插值、归一化、tanh、exp等操作。没有实际 GPU 时延/显存或质量实验，因此不能把这些数值称为完整模型 FLOPs 或端侧加速结果。
