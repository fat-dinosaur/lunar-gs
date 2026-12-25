# E011　从箱后模糊到有条件的地形保护

[正式预案](../../protocols/E011_实施.md) · [预测器与成像约束](../../../05_算法代码/guarded_gs/README.md) · [输入生成](generate11.py) · [只读匿名输入的预测](predict11.py) · [验签后评分](score11.py) · [程序清单](freeze.json)

程序只用合成的、横向视差单调的两景。给定原箱平均 x，图像满足 8yⱼ=xⱼ₋₁+6xⱼ+xⱼ₊₁+误差。每行一并处理，利用已知卷积响应给出原箱亮度区间。然后比较不同候选高度下两视图必有的重合区域。如果这个区域能容纳的明暗总量不够，就排除候选。仅当所有尚可能的真高都在初值同侧，且提议也朝向这一侧，才允许向最近边界截步。它对观测模型的正确性、完整性和非空性有要求。

## 可复核的顺序

- 先提交协议和程序清单。运行开发专用 8 景，种子固定为字节 0 到 31。独立交区间长度积分、外箱极端值、坡限、双世界与文件完整性自检见 [test11.py](test11.py)。开发扫描及完整解码通过，没有以开发集成绩修改假设。
- 正式抽取由总控使用一次性本地目录。抽取、按该种子生成和读取种子评分分别要求远端已有对应前置版本。输入按独立匿名 ID 排列。每份输入仅含两张小端 int32 量化图和一张 float64 初始地形，不含名称、真值、真实平移、中心或噪声。处理前按 SHA-256 和尺寸核对，预测只读匿名包及锁定的源码。标签由生成端保留。隔离为可审查的工作顺序，操作者本身有机器访问权。
- 输出固定为七张小端 float64 表，依次为高斯提议、半步、宽预算截步、单箱截步、多尺度截步及其高程外包下上界。每份 60,984 字节。保留零更新，不按成功筛选。不在 Git 发布逐格数组，可由种子重生。
- 正式评分先认证全包，再按种子重生全部输入，逐字节比对后才能计算任何有标签的成绩。事后另对每一种保护算法逐格重建整个区间并集并核验真值。公开种子只能重放旧实验，不能用来声明新检验。
- 运行时设置 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 和 `NUMEXPR_NUM_THREADS` 为 1，`MKL_THREADING_LAYER` 为 SEQUENTIAL。在项目根的 py312 CPU 环境运行。代码锁中的文本按 LF 计。输出摘要为原始字节 SHA-256，不同浮点库可能产生末位差异，任何差异须说明，不改写原始承诺。

## 开发小例

开发命令不会打开正式目录。使用 PowerShell 7 和一个新的输出位置。首次调用约需数十秒。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$d = '06_实验与结果/replication/E011'
$b = 'local/replay_E011_dev'
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
& $conda run -n py312 python -B "$d/test11.py"
if ($LASTEXITCODE) { throw 'tests' }
& $conda run -n py312 python -B "$d/generate11.py" dev $b
if ($LASTEXITCODE) { throw 'inputs' }
$h = (Get-FileHash "$b/public/input.json").Hash.ToLowerInvariant()
foreach ($step in 'predict','seal') {
    & $conda run --no-capture-output -n py312 python -B "$d/predict11.py" $step $h "$b/public" "$b/package" --dev
    if ($LASTEXITCODE) { throw $step }
}
$s = (Get-FileHash "$b/package/prediction.json").Hash.ToLowerInvariant()
& $conda run -n py312 python -B "$d/score11.py" $b $h $s --dev
if ($LASTEXITCODE) { throw 'score' }
```
