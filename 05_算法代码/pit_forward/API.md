# E029 原生双期模拟接口 v1

对应[开发登记](../../06_实验与结果/protocols/E029_开发.md)与 [repeat_projection](../../04_月球数据/repeat_projection/README.md)。只用 primary 中心。单线程，从工作树根目录启动，导入已批准的 SpiceyPy 和工作树两个包目录。无需外网。调用前保持本进程 SPICE 池为空，不要嵌套核上下文。

```python
import sys
sys.path.insert(0, "04_月球数据")
sys.path.insert(0, "05_算法代码")
from pit_forward import simulate_a, simulate_b, profile, reflectance, truth

a = simulate_a(0, "P", law="lambert", rotate=False, noise=0.0, sub=2)
# 反演器只接收 a，不传组号、世界、真值，也不传 B。
w, cx, cy = a.shape.w, a.shape.cx, a.shape.cy
v = a.views[0]
z, zx, zy = profile(0., 0., 1.0, a.shape)  # 候选深度 1 m
light = reflectance(zx, zy, v.sun, v.view, a.law)
u, line, margin, ok = v.project(0., 0., z)  # 零基原生列、行
col, row = u - v.sample0, line - v.line0
# A 结果固定后，由外层单独调用
b = simulate_b(0, "P", law="lambert", rotate=True, noise=0.0, sub=2)
depth_m = truth(0, "P").depth
```

## 调用契约

- `simulate_a(group, world, *, law="lambert", rotate=False, noise=0.0, sub=2) -> Pair`。`simulate_b` 签名完全相同。group 是非负 32 位整数。本轮正演开发核验仅取 0–3。world 严格为 `"P"`、`"M"`、`"F"`，law 为 `"lambert"` 或 `"ls"`。noise 是加性高斯读出标准差，单位与输出一致，零为无噪。sub 取 2 或 3，每轴等分子格中点等权，默认 2×2。
- Pair 有 `.epoch`（`"A"` 或 `"B"`）、`.shape`（Shape 的三个浮点字段 `w,cx,cy`，均为 m）、`.law`、`.sub`、`.noise`、`.views`（按公开 PID 顺序长度 2 的元组）及 `.images`（float64[2,96,96]）。不含世界、组号、种子、坑深、纹理、射线交点或拟合参数。
- 每个 View 有 `.image`（float64[96,96]，行、列）、`.pid`、`.sample0`、`.line0`（左上原生整数偏移）、`.sun` 和 `.view`（中心 ENU 三维单位向量，从地面指向太阳或相机）、`.rotation_deg`（几何旋角，A 恒 0）、`.camera`（原始未旋转相机，仅供核验）。中心投影四舍五入后的像点固定在 `[48,48]`。无窗口填充。亮度无量纲，未归一、未裁剪。视数组视作只读。
- `v.project(x,y,z=0.)` 在物理坐标上广播，返回原生 `Projection(sample,line,margin,valid)`。margin、valid 只指原生科学范围，另须判断 crop 支持。`v.local(x,y,z=0.)` 返回三元组 `(col,row,valid)`，偏移已扣，valid 另要求在闭区间 [0,95] 内。必须用这两个方法之一投影。不能直接用 `v.camera.project(x,y,z)` 替代。
- `profile(x,y,depth,shape)` 返回广播后的 `(z,zx,zy)`，$z=-d\exp(-((x-c_x)^2+(y-c_y)^2)/(2w^2))$，深度正向下。`reflectance(zx,zy,sun,view,law)` 返回单位反照率亮度。$n=(-z_x,-z_y,1)/\sqrt{1+z_x^2+z_y^2}$，$i=n\cdot s,e=n\cdot v$。Lambert 取 i，LS 取 $i/(i+e)$，无系数 2。背光或背面返回 0。正演另检验光照和可见性。
- `truth(group,world)` 仅供外层核对，含 `.depth`（P 取实际 d，M/F 为 0）及 `.shape`。只在生成器内部和独立核验用潜在材质，模拟结果与候选函数都不返回纹理。

这些接口隔离的是估计器的输入。开发组公开，已知中心与宽度足以识别组号，无法据此宣称盲化。反演不得枚举种子、反查组别、读生成器缓存、调用真值函数、比较其他世界或借用配对噪声。每次只送入单一世界的一次观测及候选函数。`.images` 是按需堆叠的只读副本，`.camera` 共享不可写表，调用者勿改镜头、表或缓存。

## 坐标、干预及配对

令 R=1737400 m。x 东、y 北，等于**参考半径球面点**在 primary 中心东、北基上的正交投影，z 是月心径向增量。即中心 ENU 基下从月心量起的三维坐标为 $(1+z/R)(x,y,\sqrt{R^2-x^2-y^2})$。投影内部先转成公开相机使用的等距圆柱坐标，避免把标准纬线与中心纬线混同。光度使用上述局部平面法向与中心常矢量。几何射线使用球面和逐行位姿。

正角从东向北，按 ENU 绕 Up 右手旋转。A 的 rotate=True 只让 A2 太阳转 +85°，A1 完全固定。B 的 rotate=True 把两相机和射线一起转 +42°，投影时把地面点先转 −42° 映回名义机，B 太阳固定。B 两轨从不用于生成 A。M 使用同组同反射律的**名义 A1** 在同一水平位置的 P 与平面反射之比乘原纹理，生成后对所有视角、光照保持不变。P/F 共用原纹理。M 只保证同坐标 A1 地表同亮，不保证相同原生像素。

开发数据由分流 PCG64 确定。d 在 [0.8,2.4]，w 在 [4,7]，两中心坐标在 [−1,1]。基础纹理由 24 个波长 3–24 m 的随机方向正弦叠加，均值项 1，绝对振幅和 0.20。P/F 反照率取基础纹理的 0.4 倍，使 M 无须截断也小于 1。每个 group、epoch、相机共用同一底噪，独立于 world、rotate、law、sub，积分后再加。按组配对属于模拟控制，不能把同一组各变体当作独立样本。

核验只查正演，不作反演或 B 评分。固定核查中心与跨窗的投影闭合、球面高度残差、解析坡度、反照率正性、A1 同坐标同亮和像素差异、共享噪声、谱、2×2 与 3×3 积分差、常矢量近似成本、时间与内存。展示案例预取组 0、Lambert、无噪、2×2。图只用模拟值。
