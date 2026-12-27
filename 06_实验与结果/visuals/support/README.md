# R170 · 复核用的像元，选峰时查过吗？

**只比较最终选中的标签，会漏掉搜索过程中的复用。** 在 32 m 中心窗的第一轨，选峰点与复核点在选中标签上没有共用像元。把筛选这个标签时访问过的像元全部计入，144 个复核像元中就有 20 个与选峰共用，涉及 36 个复核点中的 10 个。

[中文矢量图](support-zh.svg) · [English SVG](support-en.svg) · [几何数据](geometry.json) · [核验程序](evidence.py) · [绘图程序](plot170.py)

![两套地面网格在 808 m 标签投影到不同的原生像元，但选峰扫描会横跨复核区。放大图给出同一行上重合的两个实际像元地址。末表比较两轨、两个选峰方向和四种窗宽。](support-zh.png)

## 这两个像元怎样进入了两次计算

图为 [E033](../../records/E033/) 和 [R163](../../reviews/R163/) 的事后几何解释。只取物理原对应 I。A1 为 M188670665RC，A2 为 M188684964RC。选中标签来自已公开的双轨相关记录，本图单独显示 A1 的投影，未读取影像亮度。$h$ 是相对半径 1,737,400 m 参考球的径向候选偏移，单位为米。

**a**　按 R163 已报告的例子选固定中心 $k=0$、窗宽 32 m、7→6。蓝色圆点是用来选峰的 49 个地面位置，橙色菱形是用来复核的另 36 个位置。东向右、北向上。地面点位置固定，随 $h$ 改变的是它们在探测器上的投影。

**b、c**　两图的橙色复核区完全相同，都取 [E033 面板](../../replication/E033/panels/k07_w032.json)给出的选中标签 $h^*=808$ m（从零起索引 6906）。b 只画此时的选峰支持，c 画 12,588 个搜索标签访问的选峰支持并集。黑色为两种用途的交集。图中原生坐标从零起，列向右、行向下，按 1∶1 绘制。显示范围只截取原生列 2828–2887、行 15907–15966，覆盖两个网格在选中标签的全部正权邻点。全扫先在完整搜索域计算，再裁图。

**d、e**　在 10 个涉及复用的复核点中，按离窗中心最近、再按网格索引最小选 Q。对所有选峰点与标签，先取与 Q 共用像元最多的组合，并列时取标签最小、再取选峰点索引最小者。得到 Q 的地面坐标为 (8, 2.5) m，P 为 (−16, 5) m。d 只画 P 从标签 744.5 到 808 m 的 128 个离散投影位置的连线，两端显示四邻。箭头表示标签增大。e 放大 d 的左端。方格中心是整数像元坐标，圆点和菱形表示插值位置。

| 点与标签 | 原生列 u | 原生行 v | 正权列 | 正权行 |
|---|---:|---:|---|---|
| P，744.5 m | 2845.118499 | 15943.863479 | 2845、2846 | 15943、15944 |
| Q，808 m | 2845.763372 | 15942.108795 | 2845、2846 | 15942、15943 |
| P，808 m | 2883.696999 | 15943.804921 | 2883、2884 | 15943、15944 |

双线性插值为整数地址 $(i,j)$ 分配权重 $\max(0,1-|u-i|)\max(0,1-|v-j|)$。**第 15943 行的 2845、2846 列**在表中第一行的权重分别约为 0.12034、0.01618，第二行约为 0.02574、0.08305，最后一行均为零。这里的两格是 20 个共用像元中的一例。P 在 744.5 m 处的访问只表明该标签被检查过，不要求它有可用的相关分数。

## 计数口径和反例

固定窗、轨、方向及宽度，记 $S(h)$ 为选峰网格在标签 $h$ 的正权原生像元集合，$T$ 为复核网格在 $h^*$ 的正权集合。图 f 的箭头前后分别为

$$
|T\cap S(h^*)| \quad\longrightarrow\quad
\left|T\cap\bigcup_{h\in H} S(h)\right|.
$$

这里 $H$ 包括所有搜索标签，含只用于纹理检查的访问。中心窗有 12,588 个标签，其中 5,779 个可供 7×7 网格计分。全扫并集保留其余标签的访问。图 f 各列先在窗内去重，再相加 15 窗，分母 $n$ 为各窗 $|T|$ 之和。条长按右侧计数除以 $n$，满长为 100%。不跨窗、轨、方向或宽度去重，也不按复核能否计分删窗。7→6 每轨 $15×36×4=2,160$ 像元次，6→7 每轨 $15×49×4=2,940$ 像元次。

- 128、64 m 的原对应全扫均无复用。32 m 两方向都是 A1 的 15 窗均有复用，A2 均为零。16 m 两轨两向的 15 窗均有复用。
- 同标签也可能重叠。16 m、$k=1$、A2、6→7 为 1/196，全扫为 64/196。该方向全 15 窗合计为 1→740，分母 2,940。
- 访问重叠不能说明该像元改变了选峰，不能确定偏差的大小或方向。零重叠仍可共享地形、光学和相机误差。全部标签均为候选索引，图中没有实测高程。

**English caption.** Native pixel reuse under a nominal two-track camera model. **a**, The selection and check grids in a 32 m window. **b,c**, Holding the check grid at the selected label of 808 m, the A1 overlap increases from 0 to 20 of 144 pixels when all search queries are included. **d,e**, Two positive-weight neighbours of Q at 808 m also contributed to the interpolation at P at 744.5 m. **f**, Counts for the physical correspondence, summed after deduplication within each window, track and direction. Bars show the fraction of check pixels visited during the full search. The labels are trial radial offsets. The figure quantifies access overlap only.


## 离线重绘和核查

在工作树根目录以 PowerShell 7 和 py312 运行。前两条命令只需本仓库的公开文件，不需要相机内核或观测缓存。第三条可选，仅在已有指定 A 期内核和 SpiceyPy 时执行，`--local` 后传入相对路径，指向含 `repeat_geometry` 和 `pkg` 的目录。

```powershell
$fig = '06_实验与结果/visuals/support/plot170.py'
conda run --no-capture-output -n py312 python -B -I -X utf8 $fig
conda run --no-capture-output -n py312 python -B -I -X utf8 $fig --check
conda run --no-capture-output -n py312 python -B -I -X utf8 $fig --check --local local
```

1. 从 [R163 逐轨表](../../reviews/R163/counts.csv) 与 [E033 原表](../../records/E033/trials.csv) 逐行比对原对应的 240 项。按 4 种宽度、2 个选峰方向、2 轨汇总成图 f 的 16 格。所用输入的 LF 归一化 SHA-256 见 [evidence.py](evidence.py)。计数采用[原登记](../../protocols/E033_采样相位.md)。
2. 默认用 [geometry.json](geometry.json) 重绘。它保存 85 个选中时的原生投影坐标、图 c 蓝区逐行闭区间、20 个交集地址、10 个复核点索引和 P 的标签轨迹。数组索引从零起，各网格按北向坐标递增、行内东向递增排列。程序核验集合关系、分母与放大处的正权，`--check` 比较中英 SVG 和中文 PNG 的重绘字节，文本仅统一换行。
3. `--local` 经 [R163 的相机入口](../../reviews/R163/sweep.py) 和 [名义投影](../../../04_月球数据/repeat_projection/forward.py) 离线重建主选 A 的两台相机，只重投影图示窗口的 85 个地面点。两轨各 1,069,980 次投影均满足 64 像元余量，均无整数坐标特例。逐轨核对[两网格全扫并集及交集](../../reviews/R163/scans.csv)与[复核侧计数](../../replication/E033/panels/k07_w032.json)。重建几何快照的坐标保留 9 位小数，按固定摘要核查。去掉 `--check` 可从相机重新生成快照和图件。本图没有重新搜索亮度最优标签。
4. 已在 Windows 单核下验证无内核重绘和两轨几何重演。环境为 Python 3.12、NumPy 1.26.4、Matplotlib 3.10.9、SpiceyPy 8.4.0、psutil 7.2.2、Pillow 12.2.0，字体为 Arial 和 Microsoft YaHei。不同渲染环境可能改变导出字节。中英文 SVG 均保留文本和矢量路径，中文 PNG 为 2305 × 2305、320 dpi。英文印刷 PDF 另生成于忽略目录 `build/`，183 × 183 mm，TrueType 字体已嵌入，无栅格。已检查屏幕缩印、灰度与绿色觉缺陷模拟，未做实体打样。
