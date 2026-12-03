# ORM v4.0 联合训练

本轮按2026-12-03方案，研究来源均衡联合训练及输出/颜色/细节平移一致性，保留原三频带全RGB矩阵和115230参数架构。J0–J3的变化只在训练损失。当前尚无新轮正式效果结论。

运行环境通过 `ORM_DATA_PROJECT` 指向已核验的历史数据缓存。本轮实际清单和跨库审核位于 manifests，原始方案位于 docs，固定配置位于 configs/protocol.json，执行决策见 decisions.md。

```bash
export ORM_DATA_PROJECT=/home/user/orm_uie_v31_20261203
export PYTHONPATH=.
/home/user/Conda/CDF_FFT/bin/python -u -m joint.train --variant J0
```

`joint.run` 负责完整首轮队列、测试、验证门槛和条件后续运行。SIGTERM/SIGINT 会在当前优化器更新后保存 last.pt，恢复时核对源代码与清单哈希并恢复优化器、梯度预算EMA和随机数状态。日志记录步数、数据暴露、各域验证指标、梯度预算和余弦、颜色/细节RMS。
