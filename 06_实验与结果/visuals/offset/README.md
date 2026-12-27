# R176 · 其他窗口选出的偏移，能改善本窗复核吗？

**128 m 主分析的 15 个窗口均有改善，仍无一个窗口满足双向见证。** 用其他窗口选择偏移后，换网格复核分数的均值由 0.3376 升至 0.7067。增量高于七种固定错配各自的平均增量。结果支持继续检验共享横向偏移的预测作用。它没有识别指向偏差，也没有验证地形高程。

这是主选 A 期两轨真实 LROC NAC 的开发性分析。图只读取 [E034 登记](../../protocols/E034_跨窗偏移.md)、[公开扫描摘要](../../replication/E034/panels/)、[支持审查摘要](../../replication/E034/support/)及相关评分定义。留出只用于选择偏移。定下偏移后，仍在待检窗用本窗数据选择径向标签并交叉复核。

[主图中文 SVG](offset-128-zh.svg) · [Primary figure, English](offset-128-en.svg) · [诊断图中文 SVG](offset-64-zh.svg) · [Diagnostic figure, English](offset-64-en.svg) · [逐窗数表](folds.csv) · [汇总](summary.json)

## 主图 · 128 m

![北向排列的 15 窗联合峰响应。跨窗偏移集中在负六米和负五米，15 窗换网格复核均改善，双向见证为零。](offset-128-zh.png)

**a　偏移如何选择。** 每行是一扇窗，北在上。中心北坐标 $256k$ m，东坐标 0 m。横轴是加到第二轨地面查询的横向偏移 $\tau$，正向近北。投影坐标中的东、北增量约为 $(0.048132,0.998834)\tau$。每格对应一个实际搜索位置，−48 至 +48 m 每 1 m 一格。白虚线为零偏移。没有在格点之间补峰。

令 $r_7(h)$、$r_6(h)$ 是固定偏移下 7×7 和 6×6 网格各自的两轨相关。$h$ 是径向候选标签。每个网格均要求两轨的去均值亮度 RMS 至少为 0.003。颜色为联合峰

$$
J(\tau)=\max_{h\text{ 双网格有效}}\min\{r_7(h),r_6(h)\}.
$$

- **圆点**是跨窗选择。对每个目标窗 $k$，排除自身及满足 $|j-k|\le 1$ 的相邻窗。其余 12 个窗（端窗为 13 个）逐偏移取 $J$ 的中位数，选择中位数最大的偏移。整列中某窗无有效峰时该窗取 −1。两套尺度和八种对应分别选择。
- **菱形**是用本窗最大 $J$ 选择的偏移，只作偏乐观的对照。标记在行内上下错开以显示重合，右侧两列给出精确米数。并列时先取绝对值较小的偏移，再取有符号值较小者。128 m 时，11 窗跨窗选择 −6 m，4 窗选择 −5 m，与本窗择优相同的有 5 窗。

**b　固定偏移后如何评分。** 7×7 网格单独选出最大相关的标签 $h_7$，用 6×6 网格在 $h_7$ 复核。再交换两组角色得到 $h_6$ 和另一次复核。标签并列取较小者。两次复核中的较小值和配对变化为

$$
S(\tau)=\min\{r_6(h_7),r_7(h_6)\},\qquad
\Delta S=S(\tau_{\mathrm{跨窗}})-S(0).
$$

空心点为零偏移，实心点为跨窗偏移。若任一方向无分，图中记 NA，全分母均值计 −1。成对结果只保留两端均有分的窗口。汇总行括号是成对改善数除以成对有效数。**两个分数可反向变化。** 例如 128 m 的 $k=-3$，本窗择优 −30 m，跨窗选择 −6 m。后者相对零偏移使 $J$ 从 0.6372 降至 0.6264，$S$ 从 0.4046 升至 0.5402。此时两个选峰标签仍相差 2,002.5 m。

**c　七种错配。** 原对应为 I。R 为第二轨地面点绕窗心逆时针旋转，数字为角度。M 为东西反射，组合时先反射后旋转。圆点对应全 15 窗，菱形对应各映射自身的成对有效窗，连线只连接同一映射。触边列分别为跨窗和本窗择优选到 ±48 m 的窗数。128 m 的 R180 全窗均值增加 0.2189，其中跨窗选择有 11 次触边。它在 12 个共同可计分窗上平均变化为 −0.0065。错配不具可交换性，不能推算显著性。

**d　为什么仍未过线。** 两图事后选用同一个 $k=+2$ 作解剖例。这里是两个尺度各自在原对应全扫描中 $J$ 最高的窗口。上方箭头从单网格选峰相关指向另一网格在该标签的复核相关。双向见证要求四个相关均至少 0.96，且 $|h_7-h_6|\le4$ m。128 m 跨窗选择 −6 m，标签分别为 514 和 517 m。6×6 选峰相关虽达 0.9677，在 7×7 上复核只有 0.9481。整个 128 m 扫描的最高 $J$ 为 0.949979。

## 诊断图 · 64 m

![64 米诊断沿用主图坐标与色标。第正二窗仅在本窗择优负六米时过线，跨窗选择负五米时未过线。第负五窗零偏移缺失。](offset-64-zh.png)

**唯一过线的组合没有被跨窗预测选中。** 在 $k=+2$，本窗选 −6 m 时两相位都选 515 m，$J=S=0.967014$。其他窗口给出 −5 m，此时 $J=0.954502$、$S=0.954030$，换网格复核未达标。不能把本窗择优的成功计入跨窗见证。原对应全部 15 窗中，3 窗选 −6 m，12 窗选 −5 m，与本窗择优相同的有 3 窗。

| 原对应 | 128 m 主分析 | 64 m 诊断 |
|---|---:|---:|
| 零偏移 → 跨窗平均 S | 0.337623 → 0.706725 | 0.303832 → 0.797438 |
| 全 15 窗平均 ΔS | +0.369102 | +0.493606 |
| 全 15 窗中位 ΔS | +0.319927 | +0.364481 |
| 增 / 减 / 平 | 15 / 0 / 0 | 14 / 1 / 0 |
| 零偏移 / 跨窗缺失 | 0 / 0 | 1 / 0 |
| 成对平均 ΔS（改善窗数 / 有效窗数） | +0.369102（15/15） | +0.406283（13/14） |
| 七种固定错配的最大全窗平均 ΔS | +0.218878 | +0.047483 |
| 跨窗 / 本窗择优触边 | 0 / 0 | 0 / 0 |
| 跨窗双向见证 | 0/15 | 0/15 |

64 m 的 $k=-5$ 在零偏移时有一向复核缺失。全窗计算把 −1 与 0.7161 配对得到 +1.7161，星号提醒这次变化包含缺失惩罚。$k=-3$ 的 $J$ 从 0.7579 升到 0.7588，$S$ 从 0.7503 微降至 0.7491。

**先取最大再平均会改变问题。** 若每窗分别取跨窗端、零偏移端的最强错配分数再相减，两宽平均差分别为 +0.025623 和 −0.044351。若每窗事后挑增量最大的错配，再平均则为 +0.559330 和 +0.749150，高于原对应。两者都允许在窗口之间换映射。图 c 按登记规则比较固定映射在全部窗口上的平均变化，保留七项及每项分母。


## 英文图注

**Primary analysis, 128 m.** Each row shows the peak of the lower grid correlation, J, for one of 15 windows in LROC NAC pair A. Circles mark the offset selected after excluding the target and its neighbours. Diamonds mark the local maximum. At a fixed offset, each grid selects a radial label for the other grid to check. The lower check correlation S increased in all 15 windows. Its mean increase exceeded that of each of seven fixed mismatch controls. No selected offset produced a two-way pass. The holdout tests the choice of offset within this pair. Elevation has no independent validation.

**Diagnostic analysis, 64 m.** The same axes and colour limits apply. One missing baseline check contributes −1 to the full mean. Among the 14 complete pairs, 13 improved. At window +2, a local choice of −6 m gave the only two-way pass in the entire scan. The other windows selected −5 m and the pass did not transfer. The controls are descriptive and the windows share observations.

## 数据口径和重绘

[读取与核验](read34.py) · [排版及导出](plot176.py) · [登记评分实现](../../../04_月球数据/cross_track/score34.py) · [偏移与单格计算](../../../04_月球数据/cross_track/scan34.py)

1. 按 `panels`、`support` 顺序各读 30 份 JSON，组内按文件名排序。SHA-256 输入为每份相对 E034 的路径（正斜线、UTF-8）、零字节、LF 归一化内容的 SHA-256 二进制摘要依次串接。固定摘要、协议与评分版本见 `read34.py`。每宽有 15 窗 × 97 偏移，每个偏移保留八种映射。全部 23,280 个组合均检查联合峰、单向复核有效性和见证。每个尺度的径向标签与偏移组合数为 18,314,861。
2. 只执行评分文件中五个纯函数 `enough`、`result`、`split`、`fold`、`select`。另用 NumPy 独立计算各折的中位数、最大值、并列和选择。两种宽度共核对 240 次跨窗选择。没有调用原始读片、相机、扫描或再采样程序，未重新验证摘要之前的像元和掩膜。
3. 根据两轨全域行包络，训练窗与目标窗之间最少空行数分别为 610、431（128 m）和 722、537（64 m）。核对零偏移与八种映射选中偏移的并集，共 129 和 132 个窗与偏移组合。两轨、两方向的全扫及同标签复用记录均为零。支持核查不覆盖其他任意偏移。各轮仍共享训练窗、地貌和两轨系统误差，不能当作独立观测。
4. `folds.csv` 每行对应一种尺度、目标窗和映射。`zero`、`held`、`local` 分别指零偏移、跨窗选择、本窗最大 J。`joint` 为 J，`label` 为其径向标签。`a`、`b` 分别为 7→6、6→7，`train` 为网格选峰相关，`test` 为另一网格复核相关。`tested` 区分完整复核与缺失，`score` 为含缺失计分的 S。`gap` 为两向径向标签差的绝对值（m），`gap_A1`、`gap_A2` 为折间空行数。汇总和全域达到联合阈值的组合见 `summary.json`。

在仓库根目录运行下列 PowerShell 7 命令。第一条重绘全部图件和派生表，第二条在内存中重演，比对所有提交的图件和数表。仅文本换行归一化。两张 PNG 的 2,910 个单元逐格核对方位和色值，避开标记和零线。

```powershell
$script = '06_实验与结果/visuals/offset/plot176.py'
conda run --no-capture-output -n py312 python -B -I -X utf8 $script
conda run --no-capture-output -n py312 python -B -I -X utf8 $script --check
```

验证环境为 Windows、Python 3.12、NumPy 1.26.4、Matplotlib 3.10.9、Pillow 12.2.0、psutil 7.2.2。使用 Arial 与 Microsoft YaHei。跨环境可能因字体和编码库出现文件字节差异。矢量版保留文字，中文预览为 2305 × 2393、320 dpi。英文 PDF 另在忽略目录 `build/` 生成。两份纸面均为 183 × 190 mm，已核文字边界、字体嵌入、矢量路径，并以屏幕检查缩印、灰度和绿色觉缺陷模拟，未做实体打样。
