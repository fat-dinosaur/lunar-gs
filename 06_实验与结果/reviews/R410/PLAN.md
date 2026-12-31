# R410 · 极长轴的旋转会把重启微差放大到屏幕吗

基线 `a30699a9`。已披露的 R408 现象只有同初态 photo 的右眼共同固定格均差 866.171 mm、52 颗初始深于 30 m 的细长核及其离线置同姿态时的放大减弱。尚不知初始分化原因。这里只做新独立重复，不读取旧末态、既有轨迹、评分或参考，不重开其他开发图。只接本次获准的 R403 photo 初态和锁、R384 原生照片与标定，以及既有核验后端。

## 近邻和定位

[StopThePop](https://arxiv.org/abs/2402.00525) 处理按像素深度排列及重排剔除。[3DGS 源码](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/gaussian_model.py#L409-L414) 有按屏幕半径和世界尺度筛大核的逻辑，[相关讨论](https://github.com/graphdeco-inria/gaussian-splatting/issues/544) 还涉及重置时机。[Mip-Splatting](https://arxiv.org/abs/2311.16493) 以采样频率约束三维平滑并改用二维滤波。[MeshGS](https://openaccess.thecvf.com/content/ACCV2024/papers/Choi_MeshGS_Adaptive_Mesh-Aligned_Gaussian_Splatting_for_High-Quality_Rendering_ACCV_2024_paper.pdf) 有依赖表面法向和三轴的朝向、尺度约束。这里只检验固定拓扑下，以双眼初始投影半径限制相对初始姿态的累计角度。没有证明首创。

## 先验判断

原生 Adam、全冻旋转、双眼限角各两次冷重启，60 步，种子 78。对当前中心和轴长，用两眼雅可比范数乘最长轴与旋转弦长，限制相对初始方向的投影放大量。明确不约束同期中心、轴长、层序、支撑跳变或真透视。若只限单步，60 次小角仍会累积。用视线长轴、等轴与换序反例区分这些量。

预期限角能大幅降低右眼深度重复差，保留有效旋转但可能妨碍光度拟合。如果冻结同样有效，应撤回限角不可替代的解释。若靠失答或牺牲覆盖才稳，不算通过。两次重复只查执行稳定性，不能证明几何质量，也不能把放大路径说成原始分叉原因。只用单 GPU 进程，单线程数值库，先人工公式和首步，另签配置后再取实物。
