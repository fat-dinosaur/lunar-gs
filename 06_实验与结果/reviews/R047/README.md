# R047　五阶投影矩的反方复核

**建议大修。** [QS01](../../../05_算法代码/quintic_splat/README.md) 在实数等式、单可见光滑片和一致稳定条件下的六阶值、五阶响应论证成立。原熵版未通过全表严格正性门槛。见到失败后的 reserve5 能修复该开发例的浮点表示，却把一部分本来有严格内点的斜面变成数学上无解。有限像元的更新方向也可能反转。

[运行前预言](PREDICTIONS.md)提交于 0de81a0，起点 ae4a200。只读作者开发代码与人工例。测试中没有使用正式样本、实景、测高或外部数据。斜面整数族的完整分类和调用者下溢设置对照是首次试验后的补充。

| 待审问题 | 证据和结论 |
|---|---|
| 理论条件是否闭合 | [推导审查](audit.md)重构模板和变分余项。推广至修订算法族时，应要求移位后的凸包余量有一致正下界。单格的严格可行性不足。 |
| 原失败是否真有下溢 | [74 位独立复算](decimal_check.txt)中，第一个失败曲面中心最小原权约 2.88e−434，五项低于半个最小次正规数。修订合成最小权约 6.00e−29，乘 h 的逐权变分与独立中心差分最大差约 2.22e−15。调用者把 NumPy 下溢改为抛错会使修订拒绝同一输入。 |
| 固定预留会不会排除严格内点 | [有理证书与解析界](boundary.md)给出 $P_t=(u/N-0.8t,v)$、零相位、正整数 N 的精确分界。原问题每个 N 都有满秩全正解，修订版当且仅当 $N\le27$ 有严格内点。$N=24$ 有内点却因条件数被拒。另一个投影条件数小于 1.5 的剪切例，预留量超过一个节点所允许质量的 $10^{11}$ 倍。 |
| 同节点负权和正权有何差别 | [频率与方向检查](spectrum.md)使用同先验、同节点、同约束的带符号对照。压缩率 1/2 时它的最坏单频响应误差较大。对同核两余弦图块，原熵、修订熵和带符号法的八个面积响应却都反号。真实 +10 mm，修订一步 −6.390 mm，检查中心点会漏掉这个失败。 |

建议把四种诊断分别保存。第一，原和移位问题是否有独立可行性证书。第二，数值求解的条件、未缩放残差和尾部分量。第三，跨相位与带宽的频率响应和物理更新方向。第四，真实相机、已知核与可见性的适用条件。在这些证据齐备前，不能把人工平滑误差的阶次提升写成真实高度重建的可靠性提升。

## 离线重放

从工作树根目录执行。单进程逐项复演，不写实验输出。使用 py312 的 NumPy 1.26.4 和标准库。文件中的程序性断言需启用。

~~~powershell
$p = '06_实验与结果/reviews/R047'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
& $conda run --no-capture-output -n py312 python -B "$p/verify.py"
if ($LASTEXITCODE -ne 0) { throw 'R047 failed' }
& $conda run --no-capture-output -n py312 python -B -W error 05_算法代码/quintic_splat/verify.py
if ($LASTEXITCODE -ne 0) { throw 'QS01 core failed' }
~~~

[verify.py](verify.py)核对 [feasibility.py](feasibility.py)、[transition.py](transition.py)、[decimal_check.py](decimal_check.py)、[rejections.py](rejections.py)、[spectrum.py](spectrum.py) 的同名文本输出。整数判定在脚本内完成。打印数采用十进制相对容差 1e−7，只有对称消去的偏差投影允许绝对值小于 1e−10 mm。极小正权不转双精度后再比较。第二条命令重演作者的核心核验，包括 70 个原始失败几何的证书。没有重算作者全表。
