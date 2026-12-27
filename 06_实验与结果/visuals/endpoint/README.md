# R137 闭频带端点的两组全格样本

[英文矢量图](endpoint-en.svg) · [中文矢量图](endpoint-zh.svg) · [中文预览](endpoint-zh.png) · [生成器](endpoint.py) · [可核数值](values.json)

![N=4 时相同符号的两条插值曲线、负半轴翻号和调制后的半格取值](endpoint-zh.png)

## 建议图注

**闭频带端点上的全格插值，N = 4。** 本图取自 [R137 工作证明](../../reviews/R137/main.tex)的理论构造。以格距为 1，在整条实轴上取绝对值的上确界，频谱允许包含 ±5π/4。**a**，虚线 H₄ 与实线 g 穿过相同的全部整数样本。它们之差在整数处为零，含有新允许的第五谐波。点线 ±B 标示原印定理 5 对峰值提出的下界。五次构造给出最小峰值的上界。**b**，只在负半轴翻号。表中展示十个相邻样本，约束仍遍及所有整数。**c**，翻号数据的双 sinc 延拓 Ea 在半格点取值，乘以 (−1)ʲ 后两端趋向相反的极限。工作稿由此结合留数恒等式，得到这组样本的最小峰值及全格最坏值均为 C₄。

### English caption for the working manuscript

**Full-grid interpolation at the first spectral endpoint, $N=4$.** The construction in the working proof uses the closed band $[-5\pi/4,5\pi/4]$ and the supremum norm on $\mathbb R$. **a**, The reference $H_4$ and the degree-five trigonometric polynomial $g$ agree at every integer. Their difference contains the newly admitted fifth harmonic. The dotted levels mark the lower bound $B$ on the peak in Theorem 5 as printed. The peak of $g$ gives an upper bound on $M_4(\pi/4)$. **b**, Reversing the signs at negative integers gives $a_n$. Only ten sites are shown. **c**, The modulated half-grid values of the cardinal extension $Ea$ tend to opposite limits. The residue argument in the working proof shows why the least peak for $a_n$ remains the worst-case value $C_4$.

## 读图与证据边界

本图只取公开工作稿版本 `f93ba46` 的有限例。原印定理 5 和式 (24) 的归一化沿用[工作稿第 1 节](../../reviews/R137/main.tex)及[原刊定位记录](../../reviews/R137/README.md)。本次未另查原刊、后续更正或优先权。以下为内部数学核验，未作外审。

1. **两条曲线。** $d_n=(-1)^{n+\lfloor n/4\rfloor}$，$t=\pi(x+1/2)/4$。记 $\alpha=\cos(\pi/8)$，$\beta=\sin(\pi/8)$。使用余弦系数，$H_4(t)=(\alpha-\beta)\cos t+(\alpha+\beta)\cos(3t)$。五次构造为 $g(x)=H_4(t)-\cos(4t)\cos t$。整数处 $\cos(4t)=0$，平移四格两曲线均反号，周期均为 8。频率单位为弧度每格，最高频率分别为 $3\pi/4$ 和 $5\pi/4$。$h=\pi/4$ 是超出 $\pi$ 的带宽余量。幅值无量纲。
2. **峰值与下界。** $C_4=2\alpha$，$c_4=1/(4\beta)$，$B=C_4-c_4$。点线只用于比较全轴范数。$H_4$ 在 $x=-1/2$ 取 $C_4$，同处 $g=C_4-1$。把 $g$ 写成 $u=\cos t$ 的奇五次多项式，枚举区间端点及导数的两个正根，得 $\|g\|_\infty\approx1.0077472361$，例如 $x\approx1.037063553$ 处达到负峰。[有理证书](../../reviews/R137/check.py)给出严格的 $\|g\|_\infty<1.02<1.193<B$。本图没有求出 $M_4(\pi/4)$ 的精确值。[有限证明](../../reviews/R137/finite.tex)中的 Jensen 估计采用另一构造。[统一渐近式](../../reviews/R137/limit.tex)要求 $m=N/(2k-1)\to\infty$，未用于本图或全格最坏值。
3. **翻号与最坏值。** $a_n=\operatorname{sgn}(n+1/2)d_n$。若只看 $-4\le n\le3$，它恰好像 $(-1)^n$。图中多显示两端各一格，显出 $a_{-5}=a_{-4}=1$ 和 $a_3=a_4=-1$。着色区为负整数。b 的最小值取遍同一闭频带内、在所有整数插值的有界连续实函数。这里没有将十个样本外推为周期数据。
4. **两侧尾部。** [最坏值证明](../../reviews/R137/repair.tex)使用 $K(x)=\operatorname{sinc}(x)\operatorname{sinc}(x/4)$，其中 $\operatorname{sinc}(x)=\sin(\pi x)/(\pi x)$，原点取 1。令 $(Ea)(x)=\sum_n a_nK(x-n)$，$S_j=(-1)^j(Ea)(4j-1/2)$。绕半格点配对后，$S_0=0$，$S_{-j}=-S_j$，正整数 $j$ 有
   $$S_j=2\sum_{r=0}^{4j-1}|K(r+1/2)|.$$
   菱形是此有限和的实际值。例如 $S_4\approx1.81473<C_4$，点靠近虚线时仍有差别。若另一插值 $f$ 的峰值严格小于 $C_4$，则 $S_j-(-1)^jf(4j-1/2)$ 在两尾异号且隔离于零，导致留数和中的调和项发散，与工作证明的有界性矛盾。最坏值的证明依赖全格约束与双侧极限，图中的九个点只作说明。

## 复算与版面检查

在项目根目录用 PowerShell 7 运行。第一条 Python 命令只核对已有交付物，第二条按同一版本重新生成全部图件及数值文件。英文 `endpoint-en.pdf` 按仓库规则留作本地产物。首次检出时若尚无 PDF，核对会跳过它。

```powershell
$conda = $env:CONDA_EXE
if (-not $conda) { $conda = (Get-Command conda.exe -ErrorAction Stop).Source }
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$script = '06_实验与结果/visuals/endpoint/endpoint.py'
& $conda run --no-capture-output -n py312 python -B -I -X utf8 $script --check
& $conda run --no-capture-output -n py312 python -B -I -X utf8 $script
```

- 本次使用 Windows、Python 3.12.13、NumPy 1.26.4、Matplotlib 3.10.9、Pillow 12.2.0。排版使用 Arial、Microsoft YaHei 和 DejaVu Serif 数学字体。两份 SVG 保留可编辑文字，缺字体时可能替换。英文 PDF 内嵌字体，可按 `\includegraphics[width=150mm]{endpoint-en.pdf}` 插入已加载 `graphicx` 的稿件。
- 脚本先核对 `check.py` 的 SHA-256，校验值一并保存在 [values.json](values.json)。接着执行有理证书，交叉检查 256 个整数、129 个相位、五次多项式极值和 9 个半格点。随后检查每种语言的 80 个文字边界框。重演时逐字节比较各文件，SVG 先统一换行。换平台、字体或软件版本后，图件字节可能变化。
- 成图尺寸为 150 × 123 mm，中文 PNG 为 1771 × 1452 像素，300 dpi。独立从两份 SVG 反读两条曲线各 1,185 个顶点，与工作稿的有符号频率和及端点修正比较，纵坐标最大绝对误差均小于 $5.5\times10^{-8}$。PDF 实测蓝虚线、橙实线及下界点线依次为 1.15、1.25、0.85 pt，最细笔画为 0.50 pt。已在标定页面尺寸检查彩色和灰度渲染，未做纸样打印。
