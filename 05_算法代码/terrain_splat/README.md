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

## 从两盏灯下的双目照片生成面元

`terrain_splat.dual` 只在做立体匹配时需要 OpenCV（可选依赖 stereo）。四个输入数组的形状均为 (2, 高, 宽)。第一维是同一站位两次照明。左右相机均已校正，名义上共用同一左图网格、内参及水平正基线。输入图为 12 位灰度的 uint16，有效区为 bool。未知的对应保持 NaN。视差起点和搜索数默认用于地面 POLAR T11。其他相机需按测距范围设置。

```python
from terrain_splat.dual import Camera, reconstruct, readout
field = reconstruct(left, right, valid_left, valid_right, minimum=64, count=304)
uv, surface = field.surface(Camera(fx, fy, cx, cy, baseline_m))
disparity_px = readout(field)
```

内参用像素，基线用米。uv 为列、行，surface.xyz 为左相机系坐标（米），surface.covariance 为切平面内核的协方差（平方米）。法向指向视线的前进方向。读出图在当前光线汇合多个面元，可能与单个面元中心深度不同。核描述覆盖，不是误差条。两灯可能错位，倾向近处可能错选前景，依赖局部近似平面，不能分辨两灯共同的错误。没有颜色、透明度、训练或任意视角合成。

大图先对两灯分别调用 `stereo` 做整图匹配，再按条带调用 `fit(a,b)`。每侧额外保留 4 加读出半径的上下文（图边截断）。用 `field.surface(camera,row=条带首行,select=中心区布尔掩膜)` 恢复原图坐标。不得独立裁剪后运行 SGBM 代替整图匹配。实验设定见 [E061](../../06_实验与结果/protocols/E061_两灯面元.md)。
