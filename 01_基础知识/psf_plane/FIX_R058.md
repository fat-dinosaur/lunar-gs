# R058 复修　定长整数分数可能误排可行世界

范围仅为 [filters.py](filters.py) 的输入转换。保留 2306e53 的表、数学证明、[复算程序](verify.py)和[原始记录](verified.txt)。修订不追溯改变先前的输出。如曾使用含定长整数的分数或 NumPy 标量，应重新运行对应筛查。

## 复现和影响

半窗 4，两帧相同，只有一行九列。取 $a=2^{20}-1,b=2^{20}+1$。所有位置为 $u=a/(2a+1)$，仅零基第 5 列为 $v=b/(2b+1)$。两者与半亮的绝对偏差分别为 $1/(4a+2)$ 与 $1/(4b+2)$，均小于给定误差 $10^{-5}$。常数场 $f=1/2$ 对任意位移均可行。

当这两个分数用 numpy.int64 的分子分母创建时，原程序在 py312 中错误报告单行正号分支、零基行 0 列 4 违反。观测量恰为 $1/4398050705405$，上界为 $352235483/50000000000$。观测量远小于上界。问题发生在有理数比较时，Fraction 可以保留定长整数分子分母，交叉乘积即使远超 64 位范围也没有自动提升为任意精度。原版还可能让 eps 的定长整数进入限值计算，或在 m 为无符号整数时把窗口长度提升为浮点。

## 修订和核验

[修订代码](filters.py)先解析读数和 eps 的分数，再对分子与分母分别应用 operator.index，取得 Python 内置 int 后重建分数。m 也在查表、范围运算和索引前按整数协议转换。无法无损转为整数的半宽会被拒绝。比较仍为严格大于，输入浮点数仍表示其实际存储值。若调用者已在传入前发生溢出，程序不能恢复丢失的信息。

[三项回归](test_filters.py)覆盖上述反例、带定长分母的 eps 在限值两侧和相等处、定长有符号与无符号整数参与三种纵向组合。py312 单线程全部通过，数值溢出警告视为错误。再执行原 verify.py，76 行输出与原记录按行完全相同。新回归测试需要已有的 NumPy，原有证书复算仍只用标准库及本项目有理核函数。

~~~powershell
$p = '01_基础知识/psf_plane'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
& $conda run --no-capture-output -n py312 python -B "$p/test_filters.py"
if ($LASTEXITCODE -ne 0) { throw 'regression failed' }
$old = Get-Content -LiteralPath "$p/verified.txt"
$fresh = & $conda run --no-capture-output -n py312 python -B "$p/verify.py"
if ($LASTEXITCODE -ne 0 -or ($old -join [char]10) -cne ($fresh -join [char]10)) { throw 'replay failed' }
~~~
