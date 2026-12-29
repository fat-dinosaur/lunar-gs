# 跨站面片投射与光度核对

[E058 结果](../../06_实验与结果/records/E058/) · [完整规格](../../06_实验与结果/protocols/E058_面片转移.md) · [C++ 核](transfer58.cpp) · [回退规则](transfer58.py) · [直接三维单测](check58.py)

在给出候选的 O 站用像素坐标 (x,y)，局部位移为 (u,v)，视差 d = d₀ + gu + hv。三维点为 (fb/d) K⁻¹(x+u,y+v,1)ᵀ。S 站与 O 站共享内参 K 和基线 b，旋转平移为 R、t。除去公共因子 fb/d 后，S 齐次像点为

$$
p(u,v)=KRK^{-1}(x+u,y+v,1)^T + Kt\,d/(fb).
$$

三个分量都对 u、v 仿射。在 S 的整数像素 (i,j) 上解 p₁−ip₃=0 与 p₂−jp₃=0。要求 ρ²=u²+v²≤1，双向正深度，S 视差为 d/p₃。取最近者就是取最大 S 视差。边界计算约定见程序，含圆盘距离 10⁻¹² 的浮点余量和近奇异拒绝。遍历时先取外接方形的投影边界，避免检查无关射线。G 与 U 两者在距最近视差一像素内留下同一批交点，然后分别用 exp(−2ρ²) 或等权求视差平均。该核在 O 图面定义，不等价于声明实物服从高斯分布。点投影 P 仅取中心，Z 置零斜率，W 放宽来源选择。

`check58.py` 用显式三维射线逐一和所有平面相交，比较 8 种扰动位姿、6 种提案。最大差为 5.69×10⁻¹⁴ px 以内。另核双目与跨站插值、无效支持、近远更新条件。这些都是程序一致性测试。

在激活 py312、NumPy 和 SciPy 后，于项目根目录执行 `python tools/lunar.py reproduce E058 --out local/replay58` 可重算公开汇总，不读原片。稠密运行在本目录，需前序锁定工作区与新的输出路径，编译环境同 [E057](README.md)。

```powershell
pwsh -NoProfile -File ./build58.ps1 -Output $build
$lib = Join-Path $build 'transfer58.dll'
python check58.py $lib
python trial58.py $lib "$polar/run" $e57 $run
# 核验预测和封存记录一致，重编库指纹不同的另开版本
python score58.py $polar $photo $e49 $run $scores
python archive58.py archive $scores $public
```

`trials.csv` 的 area 为区域，layer 按原细层 fine、原超米 gross、可修 rescue、误伤风险 risk、六个投射对照都能给值 common、N 有值 same 及全部 all 分列。T 沿用 E057 的另一候选，不参与 common 的定义。pro_50 和 pro_one 直接数有提案时分别满足深度和视差门的格数，不要求与旧值的距离超过 2 px。rescue 额外要求原超米与足够距离。error 是轴深绝对差之和（m），提案平均以 has 为分母，回退规则以 n 为分母。角色 E、J、B、K、D、H、X、M、Y 见协议。
