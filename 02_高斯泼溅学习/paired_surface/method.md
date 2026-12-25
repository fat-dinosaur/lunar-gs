# 双视图配对与表面高斯的等初值消融

[预先方案](plan.md) · [冻结清单](freeze.json) · [估计器](../../05_算法代码/src/lunargs/paired_surface.py) · [测试](../../05_算法代码/tests/test_pyramid_paired_surface.py) · [驱动与评分](study.py)

## 接口

```python
from lunargs import paired_surface

fits = {
    mode: paired_surface.fit_scene(
        images, angles_deg, gsd_m, mode=mode, steps=60, seed=11,
        device="cpu", noise_sd=0.015, detector_sigma_px=0.65, chunk_rows=32,
    )
    for mode in paired_surface.MODES
}
surfaces_m = {mode: fit["centers_m"] for mode, fit in fits.items()}
surfaces_m["init"] = fits["geometry"]["init_m"]
```

每次只传一个世界的相机和两幅归一化灰度影像 `[2,H,W]`。角度以度计，局部 $x$ 向右、$y$ 向下、$z$ 向上，米制格距为 $d$。内部坐标以格距为单位。适用已校正的局部正交双视图，水平投影 $u_i=c_x+x\cos a_i-z\sin a_i$，$c_x=(W-1)/2$，垂向不变。高度以模拟共同零面为基准，未对齐真值。未提供行时变姿态、遮挡建模或反照率反演。

输出 `centers_m` 是共同主读数。`mean_m`、`opacity`、`fitted` 是末态渲染诊断，`fitted` 使用增益校正后的尺度，纯几何这一项用静止初始灰度计算。`init_m`、`init_mean_m`、`init_gray`、`init_weights`、`sensor_mask`、`pair_mask` 用于起点核验，`gray` 为末态灰度。不同世界分别调用，不共享跨世界估计。

## 隔离两项信息

复用冻结的 `pyramid._sweep` 及 `_structure` 得到同一起点和正则空间权重。扫描先于三组优化，因而“纯高斯”指**细化期间**只有渲染数据项，也共享了双目初始化。单独保存未细化结果判断优化本身有无价值。把第二幅影像乘以公共探测器区域的第一幅与第二幅灰度中位数之比，增益限制在 [0.5, 2]，过暗时回退到 1，结果裁至 [0, 1]。三组都使用此变换。它只能部分抵消全局变光。

**固定支持范围。** 设允许高度绝对值上限为 $Z=3/d$，高斯及探测器的保护带为 $b=2+\lceil3\sigma_\mathrm{det}\rceil$ 像素。渲染比较在探测器上取 $|u-c_x|\le\min_i(c_x\cos a_i-Z|\sin a_i|-b)$ 且上下各去 $b$ 行。配对比较在地面格网上取对两视角均满足 $|x|\cos a_i+Z|\sin a_i|\le c_x-2$ 的点，保证横向插值不出界。两个坐标系下的固定范围对应不同像元集合。角度与格网给定后，不因高度、影像残差或地形类型改变。边界外仍有初值和正则传播，高程有限不能证明被影像充分约束。

**直接几何项。** 以 $s_i$ 记当前投影处的四点 Catmull–Rom 插值，权重为 $w_{ik}$。若两帧像素白噪声独立，固定投影及增益后，其插值噪声方差为 $\sigma_i^2\sum_k w_{ik}^2$。采用

$$
G=\tfrac14\,\operatorname{mean}\left[(s_1-s_2)^2-
   \sum_{i=1}^2 \sigma_i^2\sum_k w_{ik}^2\right].
$$

四分之一来自 $\min_c[(s_1-c)^2+(s_2-c)^2]/2=(s_1-s_2)^2/4$。校正用名义噪声标准差，第二幅随增益缩放。扣除项允许目标为负，随高度求导。实际投影和增益都从观测估计，还存在裁剪、表面纹理模糊和插值误差，不能声称精确无偏。直接项沿投影给出高度导数，外观变量不能直接修改此残差。同一像素观测被复用，联合目标没有新增观测量。

**高斯项。** 调用 `pyramid._Splat`，按投影覆盖将薄盘的光学厚度与辐射量分配到相邻高度层，依次透射合成，再施加探测器模糊。数据拟合共享灰度格网 $c$，不单独学习每视角颜色或不透明度。记公共范围内影像 MSE 加原灰度差分正则为 $A$，共同高度正则 $R$ 采用原 `_regularizer` 的加权一阶和二阶差分，系数 0.00040。三组目标是

$$
J_{\rm geometry}=G+R,\qquad J_{\rm gaussian}=A+R,\qquad
J_{\rm joint}=(G+A)/2+R .
$$

三组都从同一数值状态独立创建 Adam，每个尺度重新初始化优化器，使用双三次上采样的高度增量和余弦学习率衰减。直接组优化时不执行渲染或更新灰度，高斯组不调用配对项。联合组在同一状态的高度梯度应等于两单组的平均值，后续 Adam 路径可以分离。单测同时检验了分支隔离、解析灰度坡道的物理符号、固定支持、插值方差、逐项同初值、重复性和异常输入。

## 数据与核验

地形、传感器和评分采用 `terrain.Terrain.make / observe / ground / regions / measure`。输入生成遵循主仓 `challenge.generate` 的零位移约定，`score_challenge.support` 的内窗与缘底比例用于核验。额外将所有方法及世界取交集。没有读取正式成绩。主仓依赖只从提交 `6fffc374b68b29f8571da5c3d0073651d1ac1aa6` 用 `git show` 取出两份源码，不将它们复制进提交。

在当前工作树根目录，使用 PowerShell 7 和已激活的 conda `py312`。`--deps` 指向包含 `lunargs/terrain.py`、`lunargs/pyramid.py` 的依赖目录。合并后若 `05_算法代码/src` 已包含相同版本，可省略该参数。默认单线程，不需 GPU。校验已有结果只需

```powershell
$driver = '02_高斯泼溅学习/paired_surface/study.py'
$deps = 'local/paired_dependencies'
python -B $driver check --deps $deps
```

如需重建独立依赖，可在 PowerShell 7.4 及以上用以下命令向一个新的忽略目录写入固定 Git 对象。工作树须与主仓共享该提交，或在含该提交的合并仓库内执行。

```powershell
$rev = '6fffc374b68b29f8571da5c3d0073651d1ac1aa6'
New-Item -ItemType Directory -Path "$deps/lunargs" -ErrorAction Stop | Out-Null
foreach ($name in 'terrain.py','pyramid.py') {
    git show "$($rev):05_算法代码/src/lunargs/$name" > "$deps/lunargs/$name"
}
```

驱动程序避免覆盖既有证据。完整复算可在独立副本保留相同目录结构、代码、单测、方案和依赖，输出目录初始只放 `study.py` 与 `plan.md`，按 `test → develop → freeze → evaluate → check` 顺序运行。`freeze` 固定方案、开发表、驱动、估计器、测试的 LF 规范化 SHA-256 和软件版本。`evaluate` 前后复核这些值。`check` 只跑解析单测、检查摘要、逐行重算绝对误差和 L、核对完整条件网格及分层汇总。它不重训，也不从摘要还原逐像素 MAE。原始图像和中间场不入库。

[开发表](dev3.csv)和[留出表](held9.csv)每行对应一个条件与方法。`truth_*`、`pred_*`、`abs_*`、`mae_*` 依次为真实缘底差、预测缘底差、两者绝对误差及中心高程 MAE，单位米。`own_*` 为各方法各世界内窗有限覆盖。`coverage`、`rim_coverage`、`floor_coverage` 是全部方法和三个世界共同有效比例。`sensor_fraction` 与 `pair_fraction` 是两种数据项各自在全格网上的支持比例。`input_*`、`initial_*`、`heights` 为原输入、六项起点和三个世界输出的摘要。[留出汇总](summary9.csv)按条件等权，单位同上。
