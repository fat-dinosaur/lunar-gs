# 接口与复核

在 05_算法代码 作为导入路径时使用。扫描只依赖 NumPy 和标准库。设置单线程后调用冻结的成对 GS 生成器。本例中 low, high 是已校准的整数界，不是拟合残差估出来的误差条。

```python
import numpy as np
from certified_patch import Q, T, scan, shorten
from relief_update import refine

def update(codes, low, high, initial_m, *, verified_nonempty=False):
    images = codes.astype(np.float32) / Q
    slopes = np.array([[-.5, 0.], [.5, 0.]])
    gs = refine(images, initial_m, slopes, gsd_m=1., steps=40, device="cpu")
    outer = scan(low, high, slopes=("-1/2", "1/2"), slope="1/4",
                 gsd_m=1, shift_m=(0, 0), cap_m=4)
    proposal = gs["residual_m"]
    result = shorten(outer, initial_m, proposal, verified_nonempty=verified_nonempty)
    return result, proposal, outer
```

* codes、low、high 均为 [2,行数,列数]，分母 Q=4096，端点含 0、4096。low 与 high 应分别向下、向上外扩，不能把码值假设为无限精度。scan 只需后两者。若某箱完全未知，可传 [0,Q] 近似放弃灰度约束，仍要求其物理投影存在。禁止把未成像、遮挡或漏视区当成正常已覆盖箱。场景调用者需保证码值和界来自同一对影像。
* 投影 U_i=x+s_i h+d_i。第 j 列地面与像面箱中心为 j×gsd_m，正高程沿 s_i 移动，d_i 为每景常平移，模不超过 shift_m[i]。斜率 s_i 按 slopes 的顺序，slope 为地面 Lipschitz 上界，两者均无量纲。cap_m 为相对同一基准面高程的绝对上限，不是相对初值。相机及上界使用整数、有理数字符串或 Fraction。真高必须处于先验内，坡限必须有独立依据。示例中冻结拟合器没有校正未知常平移，扫描可单独为其留出区间。
* 扫描支持 1–512 列、等宽矩形行、1/256 m 倍数且不超过 128 m 的高度上限。原 GS 另要求 8–256 的方形块，初值为 m 制浮点数组。扫描拒绝输入无效、范围超限和会溢出的系数。不能把异常当成排空证据。原拟合器内部的曝光和二维高斯响应只影响提议。
* outer.rows[row][col] 是完整闭区间并集，端点整数除以 T=256 为 m。outer.envelope_m() 给出最外端点两张数组，不能还原中间空隙。outer.empty 表示至少一个查询无解。可用 linked=False 后调用 propagate，坡限和格距须与输入一致，不得擅自缩小上界。
* initial_m 和 proposal 传同基准面下的完整高程。shorten 默认返回初值。只有独立确认整幅模型非空且物理界适用时才可传 verified_nonempty=True。未知时可查阅外包，不能靠外包非空给自己授权。若任一格空集，整幅回退。非有限提议在对应格回退。输出 float64，逐点直接选择初值、提议或精确二进制端点，避免相减相加造成越界。不得原地修改后继续引用旧的误差结论。

## 成本和复核

每行有 n 列，G 个连续群，P 对通过长度筛选，B=cap_m×T。每个方向先用前缀和计算群总量，再生成 G² 的整数矩阵。两个方向的常数部分每行只算一次。每个查询只做 P 个区间端点的平移和差分并集。最坏每行时间量级为 G²+n(P+B)，另有保存区间的成本。G 约为 n 乘尺度数，非线性扩展到长行会很贵。临时空间主要是 O(G²+B)，另存全图的区间输出。512 列是接口检查上限，不能据此推断整幅运行代价可接受。单次调用只需要主规则，实验另外计时各消融。

在工作树顶层用 PowerShell 7 执行。复算用 py312，Python 3.12.13、NumPy 1.26.4、PyTorch 2.2.2 CPU。线程限制作用于本次 PowerShell 进程及其子进程。只读统计可单跑 summarize.py。预测或评分表已存在时比较内容，不覆盖首次耗时。score 重跑所有预测后与先提交的摘要逐字比较，通过后才调用 scoring。不同 CPU、库版本及数值实现不保证字节一致。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$dir = '05_算法代码/certified_patch'
& $conda run -n py312 python -B "$dir/test_scan.py" -v
if ($LASTEXITCODE) { throw 'tests failed' }
foreach ($task in 'predict','score') {
    & $conda run -n py312 python -B "$dir/study.py" $task
    if ($LASTEXITCODE) { throw "$task failed" }
}
foreach ($name in 'summarize','kernel_example') {
    & $conda run -n py312 python -B "$dir/$name.py"
    if ($LASTEXITCODE) { throw "$name failed" }
}
```

test_scan.py 独立按原不等式做 Fraction 消元，核对两组相机各五个查询的全部端点与半刻度槽，共 40,970 次。包括同向斜视、非零平移外界、孤立单点、空集传播、解析积分和数值范围。首次自测发现超大格距被拒绝时异常类型与约定不一致，已在冻结前明确溢出异常。kernel_example.py 是评分后另加的解析反例，未改变登记实验。
