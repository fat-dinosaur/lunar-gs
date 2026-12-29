# 双目方窗与分母独立复算

从工作树根目录调用，输入为原来封存的 T11 开发缓存，不另取样。脚本校验 A_30 双目、原视差、A 参考与 E062 四组左右训练所得的左视图散列。四个初值文件散列相同，核后只解一次。只复用 R278 的语义区域接口，不调用 R333 评分实现。只核对本目录已有计数表，不覆盖。`$env:CONDA_EXE` 未设置时改用本机 conda.exe 绝对路径。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& $env:CONDA_EXE run --no-capture-output -n py312 python -B -I '06_实验与结果/reviews/R338/check_count/count.py' '../dec29-polar/local/polar' '../dec29-lab/local/e62/run'
```

- geometry.csv 的 in_metre 表示本层中有效回答且轴深绝对误差 ≤1 m 的数量，包含恰好等于 1 m。原细层另需原视差差 ≤1 px。
- photo.csv 仅在原粗层上统计。rescued 是本法回界全集，in_init 和 new 分属其中初始已回界、初始未回界两部分。lost 为初始回界而本法丢失，unrescued 为本法全部未回界。all_four 固定为四个末帧都回界的交集，含初始行用于同址参照。各子集可重叠。
- n 含窗口无解，comparable 为本法与对照都能算 ZNCC 的数。passed 为本法相关 ≥0.70 且对照净增严格 >0.15 的数，no_gain 为可算时净增 ≤0 的数。sqrt 在插值前逐像元变换。整窗用同一个中心视差，不以预测遮挡改变样本。遮挡状态另由上层审计。
- 这项复核只检验固定窗口对应与米级回界的共现。成片遮挡、表面倾斜、渲染混合深度及非朗伯反射均可使二者不同步，不能从低通过率单独推断因果。
