# E016　双景下同时保护单格高度和固定高差

一幅 33×33 高度图有 1,089 个格点。这里另保护每行中列到左右 4、8、12 m 处的 **198 项有符号高差**。对合规真值，每一个指定读数的绝对误差都不能比初值大，输出还须满足沿行坡限 1/4 和幅值 ±4 m。左右平均的 99 项和真实坑丘中心读数另行评价。未知中心不进入预测器。

交付的是有条件的更新。即使全部保护通过，也可能不存在与当前动作相符的完整成像解释。方法面向受控合成问题，没有据此取得真实月面精度结论。

[事前预案](plan.md) · [平局反例与修订](tie.md) · [证明](proof.md) · [入口](__init__.py) · [求解](solver.py) · [读数核验](operators.py) · [最优性复核](check.py) · [自造测试](test_relief.py)

## 调用与核查

从项目根进入本项目的算法目录。使用 NumPy、SciPy 和 E011 所需的 CPU PyTorch。测试只用程序内自造的剖面、码阵和小图。

~~~powershell
Push-Location -LiteralPath '05_算法代码'
try {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m unittest -v guarded_relief.test_relief
    if ($LASTEXITCODE -ne 0) { throw 'E016 tests failed' }
} finally {
    Pop-Location
}
~~~

预测输入和顺序固定。codes 为 int32 的 [2,33,33] 码阵，initial_m 为 float64 的 [33,33] 米制初值，授权位必须为 Python 布尔量。初值范围 ±4 m，沿行相邻差不超过 1/4 m，E016 平面落在 1/64 m 网格，接口可接受任何对齐 2⁻⁴⁰ m 的初值。正式调用方应先设置 CPU 单线程和确定性运算，另行核验同组初值完全一致且不含形貌标注。

~~~python
import numpy as np
from guarded_relief import OUTPUTS, contrasts, predict, symmetric, verify_optimum

# established 必须来自独立的合规见证。仅图像反演非空不够。
out = predict(codes, initial_m, verified_nonempty=established)
if established and np.isfinite(out["lower"]).all() and np.isfinite(out["upper"]).all():
    for name in OUTPUTS[6:]:
        verify_optimum(out[name], initial_m, out["lower"], out["upper"],
                       name=name, gs=out["gs"])
    protected = contrasts(out["proposed"])   # [33,3,2] 行、半径、左右
    extra = symmetric(out["proposed"])        # [33,3] 两侧平均
~~~

未传授权、授权为假或 E011 检测到矛盾时，guard、boundary 和六个联合动作都保持原位。矛盾另将端点标为 NaN，不能作为正常预测继续计分。gs 是未保护诊断。授权为真时仍须由评分方独立核验真实过程和外包。输入不合规、证书不通过或数值异常均抛异常，不用另一解代替。

全部 12 个通道都是 [33,33] float64，以米为单位，依 OUTPUTS 顺序为

|通道|含义|
|---|---|
|initial、lower、upper|初值、E011 多尺度最外下端点和上端点|
|gs、guard|原 GS 提议、原一倍多尺度逐格截步|
|boundary|无 GS 的逐格最近端点投影|
|proposed1、direct1|一倍联合，最近 GS、最大总位移|
|projected、risk|二倍联合，最近 boundary、最小整盒最坏 MAE|
|proposed、direct|二倍联合，最近 GS、最大总位移|

一倍条件要求每项读数停在初值与最近许可读数之间。二倍条件只要求误差不增加，允许越过最近端点。两组目标都使用同一组按列顺序偏向初值的平局规则。离 GS 最近指离按 2⁻⁴⁰ m 取整的原 GS 高度最近，可与该格的 GS 方向不同。无 GS 对照在同次预测中计算，数值只由初值和外包决定。

- 单独复查可调用 verify_action(x, initial_m, lower, upper, q=1) 或 q=2。逐格和高差用盒端点精确复核，不需要损伤容差。verify_optimum 另核所选目标和平局，只有两项 proposed 需要传 gs。读数与两种复核只依赖 NumPy，均可对二进制回读值使用。
- 一倍规则下 direct1 对任意合规地形逐格支配 proposed1。二倍的 direct 本身证明了最大可动总量。若它为零，只能说在当前真值盒、读数字典与限制下强制停更。二倍的最大移动不等于最大精度改善。
- 人工测试含一个台阶例。每行真高 1 m，初值 0 m，黑白材质在列 16 处切换，无投影偏差和码噪声。按合同生成的逐格 boundary 会破坏高差保护，联合解必须保持中列。direct 在每行仍能动 6 格。另一个等亮输入覆盖斜率正好 1/4 的倾斜初值，所有保护动作均不动。这些用于机检，不能估计正式组的通过率。
