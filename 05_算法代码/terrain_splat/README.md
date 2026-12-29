# 视差与高斯面元算子

这个目录是独立的 Python 包。它只处理显式传入的数值，不依赖论文、实验档案、扫描数据、账号或 GPU 二进制。**开发原型**，尚未证明能提高几何精度。完整研究用的 CUDA 渲染器由实验端单独管理，不打包分发。

在含 NumPy 的 Python 环境下，从本目录把 src 加入 PYTHONPATH 后运行 `python examples/minimal.py` 与 `python -m unittest discover -s tests`。也可使用本地构建工具离线打包。核心接口接受 NumPy，已有 PyTorch 时可处理同设备张量。

```python
from terrain_splat import common_gradient, update
import numpy as np
g = np.array([0.005, -0.04, 0.02])
h = np.array([0.010, -0.01, -0.05])
delta_disparity_px = update(common_gradient(g, h))
```

示例为手写向量。g 和 h 是同一参数快照的两个标量视差梯度。线段跨零时不动，否则用离零近的一端决定方向和幅度。两目标在当前光滑片上有一阶共同下降方向，不保证有限步、跨离散排序更新或独立几何误差下降。实验对照可调用 consensus.match_movement，匹配每步绝对视差位移之和，无需真值。此对照需要 PyTorch。

`terrain_splat.protection.safe_depth(b, l, h, tau, max_error)` 返回在深度区间 [l,h] 的全部假想真值下，同时满足绝对误差上界及相对初值 b 的平方误差增加不超过 tau² 的非负深度范围和可行标志。输入长度以米计。转视差前再与正的深度设计范围相交。它只处理用户给出的区间，不负责估计真值或校准概率。参见 [实拍覆盖检验](../../06_实验与结果/records/E052/)。

`terrain_splat.surfel.lift` 输入校正相机、左图像素坐标、视差、两方向导数和正定的投影精度矩阵，输出三维均值、切向、秩二协方差和法向。对应的 `intersect` 在目标射线与面元交点返回视差及面内高斯权。约定、推导及核验见 [E054](../../06_实验与结果/protocols/E054_数值.md)。两者都不处理可见性和透明度遮挡。局部光度拟合器和评价器与这个包分开。
