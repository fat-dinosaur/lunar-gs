# R331　体高斯几何初始化接口

[ellipsoid.py](ellipsoid.py) 只依赖 NumPy。输入同一个核在各眼的两维中心与二阶矩，使用针孔中心处一阶模型。需要原始像素到这些输入的独立测量过程。输出供后续椭球场初始化，透明度和辐射须由调用方提供。各核独立，不需要其他核共享方向或尺度。下面是可在本目录运行的人工例。

```python
import numpy as np
from ellipsoid import initialize, fit, project, Reject

f, b = 2073.60649, .30156027
K = np.diag([f, f, 1.])                 # 此处屏幕坐标已减主点
C = np.array([[-b/2,0,0], [b/2,0,0], [0,0,0]])
R = np.eye(3)
xy, J = project([0, 0, 5], C, R, K)
F = np.array([np.diag([16., 4.]), np.diag([16., 4.]), np.diag([14.4, 4.])])
seed = initialize(xy[:2], F[:2], C[:2], R, K, psf=0.)
pair = seed.fit
lo, hi = pair.sigma_bounds([0, 0, 1])
rho = pair.lateral_prior(J[0], F[0], psf=0., rho_limit=1-1e-6)
initial_geometry = seed.parameters(rho)  # 双眼下的先验选择，另保留解族
left, right, gain = pair.extra_view(J[2], F[2], psf=0., budget_px2=.01)
params = seed.parameters((left+right)/2)
triple = fit(J, F, psf=0.)
assert lo < triple.sigma_bounds([0,0,1])[0] < hi
```

- `project(mean, centres, rotations, K)` 返回 `xy[V,2]` 和 `J[V,2,3]`。`centres[V,3]` 是世界相机中心，`rotations` 为世界到相机的旋转，`K` 为末行 (0,0,1) 的上三角内参。两矩阵均可为单个或逐眼提供。长度 m，图像 (u,v) 向右、向下，镜头前方为正 Z。须先处理畸变。
- `initialize(xy, screen, centres, rotations, K, *, psf, max_center_px=0., budget_px2=0., rcond=1e-11)` 先按点到各视线垂距平方和三角化，再调用 `fit`。距离单位 m，未按像素噪声加权。记录 `mean, max_center_error_px, ray_condition, fit`。若三维中心已知，直接 `project` 后调用 `fit(J, screen, *, psf, budget_px2=0., rcond=1e-11)`。
- `screen[V,2,2]` 为含滤波项的正定协方差，单位 px²。`psf` 必填，传 0 表示已去卷积或不含滤波。可传共同标量方差、共同矩阵或逐眼矩阵。`"shared"` 只尝试分离一项共同未知非负各向同性方差，分不开则拒绝。`budget_px2` 约束所有景合并的 Frobenius 残差，`max_center_px` 约束单眼最大欧氏中心残差。默认只留浮点余量，实测预算需独立给出。
- `fit` 结果有 `rank, covariance, delta, singular_values, condition_observed, residual_px2, psf_px2, shared_separation`。秩五时 `at(rho)` 在 $-1<\rho<1$ 返回对应正定矩阵，零点为最大行列式，**可能严重偏厚**。秩六只允许零。`endpoints()` 给闭包两端，秩五两端均不可用于训练。`sigma_bounds(n)` 给固定单位方向的边缘标准差界，自动归一化 n。`match_prior(prior, rho_limit=h)` 给定外部正定先验及 $0\le h<1$，返回 $[-h,h]$ 内离先验最近的参数。`lateral_prior(J1, screen1, psf=..., rho_limit=h)` 用单眼横向平均方差作为球形参考，返回相同约定的参数。该选择偏向近球形，接近端点时须检查最小半轴。若输入不完全相容，这些范围基于已经拟合的投影值，未对原始噪声球取并。
- `extra_view(J3, screen3, psf=..., budget_px2=...)` 固定前两眼的拟合，给单幅追加观测的 `(rho_lo, rho_hi, gain)`。结果与开区间 $(-1,1)$ 相交，边界仍不可用。`gain` 是每单位参数的足迹变化量 px²。重复方向或数值不可分会拒绝。零预算按浮点舍入模型返回内点单解，贴近奇异端点时拒绝。正预算按名义残差检验，分界和病态输入仍需另行审查。
- `seed.parameters(rho=0.)` 给可直接序列化的 `mean_m, sigma_m, rotation, covariance_m2, rho`。旋转列为世界主轴，右手、标准差降序。重根和列符号不唯一，回读比较协方差。多核使用相同的相机与坐标逐核调用，保留每个失败的标签和原因。处理 `Reject`、非法形状 `ValueError` 和线代失败 `np.linalg.LinAlgError`。不把失败核悄悄当作球。参数 `rho` 使用当前求解基，跨相机重排时应比较实际矩阵。
