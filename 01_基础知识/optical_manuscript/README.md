# 一维光学信号的单帧微分与双帧歧义

从 [main.tex](main.tex) 编译英文数学工作稿。模型只含单位采样间距、固定 $0<B<\pi$、实轴上物面限幅 $[0,1]$、共同光滑 Hermitian 传递与无噪整数窗 $[-R,R]$。正负位移各用一张固定物面解释两帧，两种符号的物面可以不同，每个窗也可重新选取。结果不涉及实景测量、噪声预算、有限窗改善率或高程精度。

在同一物面限幅下，单帧最小最大微分误差 $S_R$ 与双帧同像条件下可保留的最大光学导数 $M_R(t)$ 有不同的首常数。仅当加权 $\log|H|$ 可积时，稿中才断言 $M_R(t)/S_R=Q(B,t)+o(1)$。正步长 $0<t\le1/2$ 可以任意快地趋零，恰为零的观测另论。若改用单位球上的单帧误差作分母，比值变为 $Q/2+o(1)$。

## 证明索引

| 源文件 | 核查重点 |
|---|---|
| [problem.tex](problem.tex) | 两套观测约束、导数目标、Poisson 权与两条定理 |
| [related.tex](related.tex) · [references.tex](references.tex) | 公开原文、对应定理及观测模型差异 |
| [moments.tex](moments.tex) | 闭带分布谱、零读数半径、光学反射损失及差商矩 |
| [carriers.tex](carriers.tex) | 两侧联合弱极限、两行独立去除高谐波、排除端点残余分布 |
| [disk.tex](disk.tex) | 正测度分解、解析乘子、倒数严格凸及 $\lambda=1$ 处集中质量 |
| [construction.tex](construction.tex) | 零集阻尼、两物面分别逆滤波、逐窗等式及全实轴限幅 |
| [ratio.tex](ratio.tex) | 步长严格单调、半格极值、带宽两端及手算下界 |
| [limits.tex](limits.tex) | 跨假设同物面、同网格求导、光学相位与两个反例 |
| [certificate.tex](certificate.tex) | 求积余项方向、整数端点、全域下界与单带宽全参数上界 |
| [refinement.tex](refinement.tex) | 独立补充 R106 的路径证明、带宽唯一性与二十四位夹逼 |

## 依据与核查目标

本稿在已有推导上整理证明。[R096](../../06_实验与结果/reviews/R096/OPTICAL.md) 给出单帧传递函数推广，[R077](../../06_实验与结果/reviews/R077/FORMULA.md) 与 R080 的[转移](../../06_实验与结果/reviews/R080/TRANSFER.md)和[对偶](../../06_实验与结果/reviews/R080/DUAL.md)给出正核双帧极值，[R098 定理](../../06_实验与结果/reviews/R098/THEOREM.md)及[比值证书](../../06_实验与结果/reviews/R098/RATIO.md)给出一般 Hermitian 传递及比值界，[R101](../../06_实验与结果/reviews/R101/README.md) 给出反例。稿件可单独编译，不要求读者先接受 [E023 标量稿](../sampling_manuscript/baseline.tex) 的结论。

核查的失败条件包括丢掉闭带端点分布、以物面反射代替光学反射、用非一致的界除以趋零的步长、把两种恢复问题或两种限幅混同、将极限主项为零的两个量相除，以及使用浮点搜索决定证书的任一真值。原脚本和既有计算记录留在 R098 下。未进行外审或文献优先权核查。

## 公开原文与可比范围

2026-12-26 核对下列公开正文。预印本按所读版本定位。论文中链接置于文末各题名上，文内给出相应定理、公式或章节。查阅范围有限，不作首创判断。

| 原文及位置 | 与本稿的关系 |
|---|---|
| [DeVore 等，定理 3.1](https://foucart.github.io/publi/DFPW_recovery_final.pdf#page=11) | 线性泛函最优恢复的一般框架，取逼近子空间为零即可对应范数球。 |
| [Lin、Zhang，定理 2](https://arxiv.org/pdf/1601.01363v1#page=3) · [Huang、Zhang，定理 2.5](https://arxiv.org/pdf/2611.11461v2#page=14) | 前者为能量球上的指定求导法上界，后者给出同底指数的最优点值恢复阶。两者都须区分目标泛函和输入范数。 |
| [Butzer 等，第 4 节式 (16)](https://www.mdpi.com/1099-4300/14/11/2192) | 核对该文所列 Boas 一阶公式，未追溯 1937 原件。取带宽 π/2 后可直接截取相同整数窗中的奇数点。 |
| [Lee、Ferreira，定理 1](https://sweet.ua.pt/pjf/preprints/deriv-superosc.pdf#page=4) | 可在任意有限窗指定值及导数。把两种候选移位及原网格取并集，缩放后即有同物面、非零导数的存在性。第 7 节另证一般非零传递下的严格正性与更小量级上界。 |
| [Vandewalle 等，第 II 节](https://ftp.esat.kuleuven.be/pub/stadius/ida/reports/06-14.pdf#page=3) · [Aguerrebere 等，第 II 和 III 节](https://arxiv.org/pdf/1602.01541v1#page=2) | 前者共用周期有限谱，后者在统计配准中限制窗外能量。本稿允许窗外任意合规延拓，正负假设各自共用物面。 |
| [Zhang，定理 1.1](https://arxiv.org/pdf/1311.4294v2#page=3) · [Bhakta 等，第 2 节](https://www.researchgate.net/publication/250001229_Phase_Transfer_Function_of_Sampled_Imaging_Systems) | 前者由对称局部均值恢复物面，后者在作者公开稿中区分光学响应、探测器和采样相位。本稿限制采样前带宽，目标是滤波后的导数。 |

## 编译和复算

从项目根目录用 PowerShell 7 执行。TeX Live 2026 的 pdfLaTeX 已连续编译三遍，PDF 及辅助文件均放在本地 `local/optical/`。编译只依赖本目录的 TeX 源码和所列宏包。

```powershell
New-Item -ItemType Directory -Path 'local/optical' -Force | Out-Null
Push-Location -LiteralPath '01_基础知识/optical_manuscript'
try {
    foreach ($pass in 1..3) {
        & pdflatex -interaction=nonstopmode -halt-on-error -file-line-error '-output-directory=../../local/optical' main.tex
        if ($LASTEXITCODE -ne 0) { throw "pdfLaTeX failed on pass $pass" }
    }
} finally {
    Pop-Location
}
Select-String -LiteralPath 'local/optical/main.log' -Pattern 'Warning:|Undefined|Missing character|Overfull|Underfull'
```

使用既有[整数程序](../../06_实验与结果/reviews/R098/certify.py)复核附录，无需额外依赖。程序需要开启断言。以下命令已复算通过，可与[既有记录](../../06_实验与结果/reviews/R098/certificate.txt)比对。

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B -X utf8 -W error '06_实验与结果/reviews/R098/certify.py'
if ($LASTEXITCODE -ne 0) { throw 'Integer certificate failed' }
```

附录 A 下界覆盖 10,772 个叶区间，最大深度 24。上界固定 $h=0.318963$，用中心参数及两侧参数夹住倒数的最小点，再以割线控制中间的所有参数。所得 $0.88817795<\min Q<0.88817797$ 是两套无噪渐近首常数之比的界。这个证明单独使用时不提供极小带宽唯一性。

## 附录 B 的独立补充

R106 的输入是给定的标量比值公式。其路径法给出唯一极小带宽，严格夹逼为
$$
0.888177960291499366085479 < \min Q < 0.888177960291499366085480.
$$
它不重证光学场到比值的渐近推导。附录 B 使用本稿第 6 节已证的步长单调性，将问题降至半格后核验路径。主定理和附录 A 均不依赖该补充。

原件路径为 `06_实验与结果/reviews/R106/`。使用提交 `1a68bbf174180eda13c61ef926d0991bc4448647` 的 `PATH.md`、`verify.py` 和 `evidence.json`，后续分项审计说明见提交 `1db68e28c36022c9e0ad077d2545c1e442a8bb91` 的 `README.md`。本稿只存证明，原程序及输出在相应提交内。可用 `git show` 直接读取。若本地已集成该复核，从项目根目录执行下列只读命令即可逐字节检验记录。

```powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B -X utf8 -W error '06_实验与结果/reviews/R106/verify.py'
if ($LASTEXITCODE -ne 0) { throw 'Path certificate failed' }
```

本稿整理时从上述提交读取并在内存重算 `proof()`，按程序规范序列化后与原记录逐字节相同。左、中、右三段各验 200、1、275 个闭区间。较粗网格的四个未决区间仍保留在原记录中，不能用相邻端点同号替代整段核验。
