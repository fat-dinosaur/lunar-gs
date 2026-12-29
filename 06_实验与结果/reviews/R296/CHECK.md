# R296　复算与限制

## 输入与支持

全图脚本只读冻结的 [E042](../../records/E042/) 左右 12 位校正 DN、两眼有效掩膜、几何、单灯预测与 Q 参考，[E046](../../records/E046/) 的 H、J、F。`source.py` 按原输入、预测和评分 JSON 验证各个 NPZ 的 SHA-256。两个灯位均为 256 ms，未使用其它曝光、车灯、RAW 重标定或新配准。窗口灰度来自原观测的校正版本，不能倒推出校正前感光单元饱和状况。

1. 站内以扫描 Q 的左格线性下标为连接键，图像 1936×1216，左上零基，横向向右、纵向向下。视差 $d=u_L-u_R$，单位 px，轴深 $Z=f_xb/d$，单位 m。原分层以原文件中的 d 和 Z 分别与同格扫描参考比较，不能从显示精度的 MAE 反切。逐格核 H 预测和轴深等于 J 有效处的 J、其余处的 F。未重跑匹配。R235 的 original 在本表缩写为 S，与 E046 名为 S 的对照无关。
2. 六带每站每灯首行 $80+192k$，$k=0,\ldots,5$，各 96 行，只评带内 $[16,80)$。读取 [E049](../../records/E049/) 原双目 init，核整带 mask 和 start。独立从本灯 E042 的左眼有效与有限视差生成掩膜，取中 64 行行优先的整数地址。以此对应 [E051](../../records/E051/) 的 `PC.npz` 中 d、code 两列，逐条带核长度与 SHA，再交 Q。绝不能在两个已压缩向量中按序号直接相减。36 带 PC 原预测 2,854,979，Q 后 1,420,202。无 skip 或中心不动。code ≥4 是平面移动预算接近上限，不能当作中心位移恰为 0.8 px。PC7 指 P-C 七窗，未混入 photo 起点、PCL、E049 非高斯 T 或后续面元。
3. PC7 的移动结果用双精度 $f_xb/d$，未动处按 E051 口径保留 E049 raw。原层一律用 E042 定义。`bridge.csv`、`link.csv` 的 raw42_mm 用 E042 已存轴深。六带原细层等权 15.927056 mm，与 E049 初始化中心的约 15.927085 mm 有浮点差异，PC7 为 15.033857 mm。H 同一六带原细层为 23.562589 mm，不能与全图的 24.108241 mm 混用。
4. 直接使用 [R278 原栅格化入口](../R278/terrain278.py) 及冻结双读者多边形，核源码、顶点、每站两张标签图的散列。L 为双 T，wide 为任一 T 或 P，band 为 wide 扣 L，XX 为双 X，uncertain 为其余。wide 与前两项重叠，不能再加。R278 顶点在格边上，直接按原数组索引读标签，避免另作半格偏移。Q 已满足有效左格。标签不能保证两个灯位对应同一物点，更不能证明所有投影参考均可信。

## 灰度分组

[features.py](features.py) 一次只处理一站，9×9 窗以左格和同一行的右格 $(x-d_*,y)$ 为中心。以窗内共同平移采样，右眼用原行相邻两列线性插值，整数坐标只要求单列有效。DN 和各原生点先取整的 $I=\mathrm{round}(255\sqrt{\mathrm{DN}/4095})$ 分别插值。两灯各自都需完整有效的双眼支持，缺失单列。原细层主口径无缺窗。

|标签|每一灯的主判据|
|---|---|
|近满码|任一眼至少 5/81 样值 DN ≥4090|
|暗|任一眼均值 DN ≤64|
|低方差|任一眼 I 总体标准差 <4|
|水平梯度弱|任一眼 72 个水平相邻 I 差的均方根 <2 灰级/px|
|低相关|双眼窗去均值相关 <0.60 或分母为零|
|强|支持完整且上述五项都未触发|

主互斥判据插入缺窗在最前，再按表顺序优先。`either` 先取两灯所有标志的并，再判优先级。`reason_pair` 先分灯判优先级，再交叉，两者回答不同问题。`has_*` 独立检查单项，不可相加。`has_full_code` 查窗内任一 DN ≥4095，`has_center_dark` 查双眼任一中心 DN ≤64。`only_light` 只检查近满码和暗，`only_texture` 只检查标准差、水平梯度，`only_strict` 合并这四项，三种均不加相关门。

敏感性 `loose` 将表中五个界改为 4095、32、3、1、0.4，`tight` 为 4000、128、6、3、0.8。`left` 只查左眼，`self` 改用本灯原视差投到右眼，缺原视差单列，`right1` 在主右窗横坐标上加 1 px。`dim270`、`bright270` 只把 270° 两眼校正 DN 同乘 0.5、2 再裁至 [0,4095]，然后按主口径计算。反事实只改变标签，不模拟重新曝光、噪声、自动增益或重跑预测。主规则的右格依赖评分参考，校正误差或不同表面均可能同时改变标签和分数。

## 表的读法

- [baseline](baseline.csv)、[overlap](overlap.csv) 给全图分母与均值。`both` 指原两灯均细，`only` 指本灯细而另一灯不细或无预测。[selection](selection.csv) 的 H 标签筛选为特意添加的事后反例。不是部署建议。
- [ledger](ledger.csv) 中 $n_0$ 为该灯全图原细层格数，$n$ 为组内数。`worse_mm` 和 `better_mm` 是正、负变化绝对值之**和**。`net_mm` 为差，`within_mm` 为该差除以 $n$，`contribution_mm` 为该差除以 $n_0$。空组贡献为 0，组内均值空白。[macro](macro.csv) 的 plus、minus、macro_mm 是按六灯原分母等权的恶化、改善、净贡献，tail_mm 只计 H 超米记录，rest_mm 为其余。`pool_mm` 为按所有原细层记录合并的贡献。`no_A` 等删除整个机位，两站四灯重新等权。每个 field 都是一个完整分割，不能跨 field 加总。
- [light_terrain](light_terrain.csv) 以同一全图原分母交叉 R278 和互斥灰度标签。[link](link.csv) 才是六带各灯原细层在不同区域和筛选内重新归一的 MAE。`SS_both` 每个同址有两条记录，评两份单灯 PC7，H 为同一份。此补查与 [witness](witness.csv) 的行优先选例均为结果后的解释。例中只给坐标和误差，无实拍灰度。
- [paired_domain](paired_domain.csv) 以站为单位，Q、两灯有效和细层分母以及失配数均保留。[differences](differences.csv) 和 [relations](relations.csv) 只在两灯都有效的同址上报告。`ABC` 为按地址合并，灯序一律 30° 在前，270° 在后。`all` 层不限两灯原误差，`both` 要求均细，`only30`、`only270` 为只有一灯细且另一灯仍有值，`neither` 为均不细。`original` 是两灯原差，`PC7` 是精修后差，`step` 是两灯各自修正量之差，均为 px。分位数采用线性插值。精确零单列，不隐加容差。空组无分位数和相关值。
- `condition` 对应原差负、零、正，两灯原误差同号、异号、至少一项精确零，初始较大绝对误差 ≤0.5 或 >0.5 px，两灯都拟合或至少一次跳过。不同分割有交叉。拟合前两灯都细时，原差不超过 2 px。中心增量各自至多 0.8 px，修正差不超过 1.6 px，PC7 差不超过 3.6 px。这些上限部分由选层和预算直接决定。
- `relations` 的 bias 是预测减参考，mae 是绝对均值。`common0`、`common1` 取两灯误差平均再统计。`shrunk`、`expanded` 比绝对跨灯差，`both_worse` 等逐灯比绝对视差误差，`pc_close_both_bad` 指跨灯 ≤0.25 px 且两灯均 >1 px。相关为 Pearson。设原误差为 $e,f$，则 $\operatorname{Cov}(e-f,e)=\operatorname{Var}(e)-\operatorname{Cov}(f,e)$。即使独立同方差也会有 $1/\sqrt2$ 的正相关。设原差为 $r$，修正后为 $a$，则 $\operatorname{Cov}(r,a-r)=\operatorname{Cov}(r,a)-\operatorname{Var}(r)$。不可把相关方向当作算法识别了照明误差。

## 复算

从本目录用 PowerShell 7 和 conda py312，NumPy 1.26.4。原包不随审核发布。只用公开表和构造例的检查无需照片或缓存。

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
conda run --no-capture-output -n py312 python -I -B -X utf8 -W error test.py
```

完整复算需有经授权的旧 T11 开发包。`--polar` 下含 run/inputs、run/predictions、eval，`--double` 下含 predictions，`--e49`、`--e51` 各含原 run。以下变量代表相应目录。

```powershell
conda run --no-capture-output -n py312 python -I -B -X utf8 -W error run.py --polar $polar --double $double --e49 $e49 --e51 $e51
```

完整入口按冻结散列核查 6 对影像和 6 份单灯预测、3 个评分包、9 份双灯分支包、36 份 E049 初始化和 36 份 PC7。按 [flags](flags.csv) 的摘要验证分组。三个分组缓存只写在本检出忽略的 `local/R296` 下，不含照片，禁止上传。默认重建并逐位检查缓存，再重建 13 张公开表核对。`--cached` 只用于已有缓存的快速检查。`--create` 只补缺失的结果表，不覆盖同名文件。CSV 保留 11 位有效数字。独立对表用未舍入量时，R235 最大差 $9.1\times10^{-13}$ mm，E051 的 24 行 PC7 MAE 差为零。只读导出表时最大差分别约 $4.81\times10^{-8}$、$2.59\times10^{-8}$ mm。

首轮另有独立复算原分母、A 站行 [640,704) 主分组抽验、六带来源与文件结构回查。A 站该片至少一灯原细 44,579 个位置，双强 3,330 个。A30、A270 各自原细且双强为 2,970、2,821 条，净变化总额 1,897.364587、1,552.299414 mm，与另一种小批计算一致。其余区域用全量重算与分区恒等式校验，未另写一套逐窗全量实现。
