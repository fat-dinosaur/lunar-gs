# R050 先报　可行真值被自动删除，伪证书也能通过

版本 `916b878`。本机 py312 3.12.13、NumPy 1.26.4、SciPy 1.17.1。只用自造输入。以下均走公开 API，证书经过 JSON 往返。复现见 [blocker.py](blocker.py)，保留 [完整输入对应的证书与对照](blocker.json)。从本工作树根执行

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '06_实验与结果/reviews/R050/blocker.py'
```

默认核对冻结行为。`--enforce` 单独测试保真要求，旧版本预期失败。若改为拒收含机器整数的分数，需相应改成断言明确拒收。禁止忽略发生溢出的证据或仅重试到无警告。

## 自动搜索确实删真

```python
from fractions import Fraction
import numpy as np
from psf_displacement import certify, interval, verify

y = [.375, .5, .625]
e = Fraction(np.int64(17), np.int64(283))
proof = certify(y, y, e)
print(proof["status"], verify(y, y, e, proof), interval(y, y, e))
```

得到 `bounded`，两种调用都返回 `[-1023/2048, 1023/2048]`。正确外包只能是全先验。同值 `Fraction(17, 283)` 和近似 `float(e)` 都保留全域，前者重放原证书直接拒绝。

令 $\omega=\pi/2$，$T=e^{-9\pi^2/128}\sin(\pi/4)/(\pi/4)>1/4$。该因子由高斯和宽一中心箱各自对正弦的衰减相乘得到。对每个指定的真实 d，取

$$
f_d(u)=1/2+\sin(\omega(u-d/2))/(8T).
$$

它落在 [0,1]，同一 d 的两景共用同一个函数。成像振幅恰为 1/8。给定两列是未偏移的整数位置正弦，两个实际采样相位分别偏移 $\mp\omega d/2$。逐项偏差不超过 $\pi/64<17/283$，所以连被删两端的小段内部都可行。第二个自动例取同一 y、`z=[.4116,.4116,.5884]`、`eps=Fraction(np.int64(1),np.int64(10000))`。用 $f_0$ 和真实位移 −1/2，第二列应为 $1/2+(-1,-1,1)\sqrt2/16$，逐项误差小于 0.000012。实际无警告返回 `conflict`，虽退回全域，冲突判定错误。原生整数分数对照给出 `[-0.5, -0.4384765625]`。

## 无噪声一像素伪证书

```python
cert = dict(version="E018.displacement.1", status="bounded", interval=[1/2048, .5],
            cuts=[dict(column=[-129, 0], ticks=[-1024, 1])])
verify([Fraction(np.int64(1))], [1.], 0, cert)
```

全轴 f=1。列内积 −129，正部支撑为零，严格分离无从发生。实际无警告接受伪造的正方向。`Column.allowance` 应为 `-9295469678375731329/262144`，实际为 `9151274395333820287/262144`，分子正好差 $2^{64}$。仅一项有特殊类型。另有 f=0、两列均为普通 0、`eps=Fraction(np.int64(1),np.int64(1000))`、列 `[-1023,0]` 的相同错误。

## 原因、限界与最小改动

[proof.py 第 25–33 行](../../../05_算法代码/psf_displacement/proof.py) 接收 `Real`，只在最外层是整数时转 `int`。`Fraction(*x.as_integer_ratio())` 对标准库含 NumPy 整数的分数仍保存 `np.int64`。随后第 110–115 行和 129 行的分数运算、搜索步长与比较均可能混入定宽运算。核表的 int64 节点求和界保护不了这里。单改验证器或调大积分余量都不足以修复。

在统一入口把所有比值分子、分母先验证为整数并要求分母正，再 `Fraction(int(n), int(d))`。更窄的接口也可明确只收白名单标量并在进入搜索与验证前同样拒收域外输入。禁止将原分数静默转为近似双精度。四例应全部通过修复验收，或同一入口明确拒收。若此轮实验已经锁为原生 int、binary64 或普通 JSON 数组，应另核数据流和每个标量的真实类型。本反例推翻当前宽接口下的保证，未指向该窄域的连续不等式本身。
