# E030 路线 B · 单例数值接口 v1

[开发协议](../../06_实验与结果/protocols/E030_开发.md)。仅 E029 primary A 期几何。离线几何准备与单例估计完全分开。包目录的父目录 `05_算法代码` 放入模块路径即可导入预测器；只有构建射线时才需 `04_月球数据`、SpiceyPy 和本树已批准的几何辅件。

```python
from native_profile import make_geometry, predict

geometry = make_geometry()  # 每进程 A 期一次。只生成数值，不接收图像
result = predict(images, sun, view, width_m, center_m, geometry)
depth_m, score = result["depth_m"], result["score"]
```

- `make_geometry(cameras=None)` 在仓根以空 SPICE 池调用 `repeat_projection.build("primary","A")`。也接受已建好的该期两台脱离式相机组成的有序字典或二元序列。`seal_frames(frames)` 是可选适配器，只调用已有两帧的 `at_height(h)` 拷贝数值。不要向估计器传入 Frame、Pair、回调、标识或包含像元的对象。
- `geometry` 为独立连续内存的 `float64[2,6400,3,2]`。轴依次为 A1/A2、像元及子点、半径增量 −3/0/+3 m、物理东/北 m。96 窗中 `[28:68,28:68]` 的 40² 像元行优先，每像元四子点顺序为列行偏移 (−.25,−.25)、(+.25,−.25)、(−.25,+.25)、(+.25,+.25)。与 [E029](../pit_forward/API.md) 相同，射线落点先径向缩回参考半径再取中心东、北基投影。可在隔离估计前传普通数值副本。
- `predict(images, sun, view, width_m, center_m, geometry)` 一次只接收一个观测。`images` 严格为正且有限的 `float64[2,96,96]` 原生亮度，A1、A2 各自单位任意。`sun` 和 `view` 是 `[2,3]` 数值，ENU 从地面指向太阳与相机。`width_m` 是给定高斯宽度，`center_m=(cx,cy)` 为东、北米。不得传真实深度、组号、标签、反射律、增益、读出噪声或其他样本。输入光照与几何由调用方配对。求解不读文件，不使用 SPICE 或任何跨图拟合状态。
- 返回字典必含有限 `depth_m`（向下为正，允许负值，范围 [−3,3] m）、`score`（非负，越大越支持非零深度）、`converged`、`status` 和额外诊断。`score` 为两图分别归一化后，平地相对返回解的数据平方和下降和带罚代价下降中较小者，截零后除以 3200 再开方。精度平局优先 0。此量无概率解释，未作门限选择。所有样本保留，非收敛也返回已计算的最优有限候选。无效输入、投影域或数值线性求解失败显式报错，禁止静默删除。
- 连续律为 $i/(i+e)^k$，$k\in[0,1]$。每图以该图平面响应为基准，残余对数增益在 [−2,2] 拟合。`exponent` 在平面为 `None`，不得将其当作可辨识的材料属性。`log_gain` 是归一化图像中第二图相对第一图的**平面有效**对数增益，不能直接解释成真实相机增益。估计器只返回连续原始结果，决策层另行独立校准。
- `status` 标明胜者为 `flat`、`stationary`、`limit` 或 `stall`。`flat_status` 记录平面增益终止，`branches` 依次为正向与负向搜索终止，精确平局捷径为空列表。`winner_converged` 要求平地增益与胜者局部收敛，`converged` 还要求每条执行的分支均达到局部步长或模型下降量标准。`roundoff` 表示平地小步无法再降低目标。不能据此宣称全局最优。无论状态都保留原始分数，不按开发样本筛选。
