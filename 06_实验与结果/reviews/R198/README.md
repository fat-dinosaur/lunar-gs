# R198　位置可变反射配比下的补灯数

[主体裁决与证明](PROOF.md) · [曝光临界值证明](THRESHOLD.md) · [首次登记](PLAN.md) · [补充登记](CALIBRATION.md)

固定首灯、每读数最坏对数误差 .01、增益比自由、$t_U\ge.35$。已知三个候选面时，一幅新增图无法保证区分，两幅新增图可以。读完首图再选第二灯也无法保证。该结论需要材料可以随地变、跨灯固定、跨世界独立。每灯必有同视向，正向证书需要每一位置的两灯测度相同。主反例允许不同位置和不同灯使用不同的正核。

额外核验给出两个可直接复查的边界。

* 改用 $t_E<0$ 且 $.038\le t_U\le.096$，单灯可解，弧的截断条件不能任意删掉。
* 仍取原弧，若对数曝光比已知到 $\pm\delta$，指定两条理想射线上单灯必胜的临界半径约 .0018120688994564，**等号不通过**。原半米足迹给出 $\delta\le.001627$ 的充分条件，未求其最优临界值。

这些是解析人工例，不是已获得的观测能力、真实卫星排程或高程精度。未作外部文献优先权判断。依据限于题面、[R193 原文](../R193/PROOF.md)和该文公开的合成几何常量。两项独立只读检查分别提出了固定首读、同场约束和低角反例的论证，全部端点由本目录程序另算。审查期间未读被审预判的后续实现。

## 复算

在项目根用 PowerShell 7 执行。脚本仅用 Python 3.12 标准库，无随机源，无网络。测试同时重新计算并比对两个 JSON。若只复查一份，可将末行的 `test_r198.py` 改为 `certify.py` 或 `calibration.py` 并在路径后加 `--check`。不带参数只打印，`--write` 才会覆盖相应 JSON。

```powershell
$env:OMP_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS=$env:BLIS_NUM_THREADS=$env:VECLIB_MAXIMUM_THREADS='1'
$env:PYTHONUTF8='1'
$t='06_实验与结果/reviews/R198'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -X utf8 "$t/test_r198.py"
```

| 程序 | 输出和核对内容 |
|---|---|
| [certify.py](certify.py) | [bounds.json](bounds.json) 的 `geometry` 为交点与坡度，`arc` 为整弧和随机化，`paired` 为新增灯对，`mirror` 为误差量级，`calibrated` 与 `grazing` 为已知曝光与低角反例，`common` 为共享比例 |
| [calibration.py](calibration.py) | [calibration.json](calibration.json) 的 `upper` 为全域独立二次型上界，`point` 为截短灯向，`footprint` 为原两处面积核，`sharp` 为接触角和严格临界值 |
| [test_r198.py](test_r198.py) | 5 项回归覆盖区间算术、离散消元、独立渲染的有限正核首图构造、临界接触和完整端点复算。浮点抽查不参与证明 |

## 数值证据

`I` 以 40 位十进制有效数字表示闭区间，加减乘除分别向下和向上取整，除数须严格正。平方识别过零。`Decimal` 的 `ln`、`exp` 与 `sqrt` 用最近舍入再各向外移一个可表示数，末端显示再向外量化。二分覆盖保留左右双端，弧细分未过会直接报错。极值根以严格异号端点夹住。JSON 内小数以字符串保存，单位为自然对数或正文注明的量，单侧端点按键名和正文使用。直接比较数值时应先作十进制解析。证书依赖标准库正确实现这些运算，未用形式化证明器验证。

本次归档 SHA-256，UTF-8、LF，末尾一个换行。

* `bounds.json`　`77098bb851553042e1ba0ebc9958e7b738294aed4c621301bd48669964844d44`
* `calibration.json`　`2e129f44731a80cbc125aabb9dfcf048622fccb189d879d5cd45c29e71e63c87`
