# Apollo 11 的 LOLA 实测点与 NAC DTM 高程对照

**这次测得的是产品间的一致性。** 在 0.31–1.24°N、23.37–23.51°E 闭区间内，60 个 LRO 过境窗口中有 21 轨、8,471 个发射帧、38,825 个有效光斑。通过 DTM 边界与置信度筛选后，20 轨、7,828 帧、31,074 个光斑可比。定义 Δh = NAC DTM − LOLA，未平移、未拟合偏差、未剔除大残差。

| 分组 | 有效轨 / 可比轨 | 可比光斑 | 平均 Δh（m） | 中位 Δh（m） | MAE（m） | RMSE（m） | 绝对差 P95（m） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部 | 21 / 20 | 31,074 | −0.2861 | −0.2350 | 1.4543 | 1.8660 | 3.6948 |
| 与两次 NAC 同轨 | 2 / 2 | 3,948 | −2.1436 | −2.0099 | 2.3983 | 2.8553 | 5.3091 |
| 其余轨道 | 19 / 18 | 27,126 | −0.0157 | −0.0296 | 1.3169 | 1.6740 | 3.2325 |
| 离轴角 ≤ 2° | 5 / 4 | 6,881 | −0.2012 | −0.3078 | 0.9854 | 1.1788 | 2.1894 |
| 离轴角 > 2° | 16 / 16 | 24,193 | −0.3102 | −0.2044 | 1.5877 | 2.0192 | 3.9049 |

[逐轨统计](metrics.csv)按光斑等权。两种分组相互交叠，各轨数量、位置、地形不同，不能将差异直接归因于离轴角。2° 取自 [PDS 对通常指向的说明](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/catalog/rdr_ds.cat)，作为敏感性分析的分界。轨 5555 在框内有 690 点，但 404 点越出有效插值边界、286 点邻域未通过置信度筛选。轨 1557 第 93888 帧光斑 3 的 Δh 为 −25.201058 m，已计入统计。

## 哪些数据可以留作检查

[原产品说明](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/APOLLO11/NAC_DTM_APOLLO11_README.TXT)记载 2012-09-17 建模时以 7 条 LOLA 轨迹作控制，控制高差 RMS 为 1.81 m，未给轨号。DTM 内附标签生成时间为 2012-09-14，CONF 为 2020-10-10。当前命中轨道采集于 2009-08-08 至 2011-12-02。后续 RDR 重处理不会产生新观测。我们检查了 37 个 2013 年及以后的窗口，没有找到框内合格点，未穷尽全任务。**当前没有已证实与该 DTM 控制独立的轨道。** 本表也不是高斯模型的精度或复现官方控制 RMS 的结果。

- [M150361817LE](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-2-EDR-V1.0/LROLRC_0006/DATA/SCI/2011022/NAC/M150361817LE.IMG) 和 [M150368601LE](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-2-EDR-V1.0/LROLRC_0006/DATA/SCI/2011022/NAC/M150368601LE.IMG) 的轨号为 7293 和 7294。两轨共享飞行器轨道与姿态误差的风险更高。排除它们仍无法确定其他轨道与 7 条控制轨的关系。
- 下一次从原始 NAC 重新建模时，可将通过掩膜的低离轴轨 1383、3469、5729、10942 作为**候选**整轨保留。该分组在本次产品对照后提出，不能把已看过的对照当作盲测。锁定新试验前登记轨号，检查相机改正、基准 DEM、先验格网、训练、配准与调参是否直接或间接用到这些数据。若使用现有 DTM 或来源不清的格网，只报告一致性。LOLA 自身存在交叉轨调整，共同系统误差仍可能存在。重复统计时按轨汇总，同帧多点不充当独立重复。

## 只复算固定样本

从仓库根目录在 PowerShell 7 中运行。主程序会在本仓库 `local/altimetry/` 下载缺少的 60 对标签与二进制片段、两份原始 IMG，合计约 171 MB。二进制缓存名沿用原名，**本机 DAT 只含窗口**，不能作为整轨文件读取。网络中断可以重跑。哈希或区间响应不一致时先查上游修订。已有另一份相同影像时，两条命令都可加 `--images '含两份 IMG 的文件夹'` 只读复用，主程序可加 `--offline` 禁止网络。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 python '04_月球数据/altimetry/lola.py'
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 python '04_月球数据/altimetry/verify.py'
```

本机实测 Python 3.12.13、NumPy 1.26.4、requests 2.34.2。独立实现的[复核程序](verify.py)另用 rasterio 1.5.0、pyproj 3.7.2、SciPy 1.17.1。首次通过 HTTP 206 获取全部片段，本次用同项目已有的两份 IMG 做 SHA-256 校验后读取。另在空缓存复测轨 1557、7293 的下载逻辑。按 32 位字再次拆包、用 GDAL 仿射与 pyproj 转换位置、用 SciPy 一阶插值复查全部点，光斑键和掩膜匹配，坐标差小于 10⁻⁶ 像元、插值差小于 10⁻⁶ m，RMSE 为 1.866011 m。该交叉核验覆盖实现差异，不能消除共用数据的系统误差。

- [清单](manifest.csv)记录轨号、来源、升降轨、版本、产品起始时间、原文件起始记录号（1 起算）、记录数及标签和片段各自的 SHA-256。链接为 [PDS RDR 根目录](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_rdr/) 后接 `stem` 和 `.lbl` 或 `.dat`。首字节为 `256 × (first_record − 1)`，读取 `256 × records` 字节。
- 输出在 `local/altimetry/results/`。[过境筛选记录](windows.csv)包含零命中轨，[样例](examples.csv)按每条有效轨内记录号和光斑号顺序取零基索引 `n // 2`，保留筛选失败原因。完整 `points.csv` 主键为 `orbit, record, spot`，本次 SHA-256 为 `acbc6dfe2fbcf832bac7126a9b850c44b2fa9d826c1bdb48e8f5059ea4c3fcaa`。

## 怎样从原记录算到高差

1. [RDR 格式表](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/label/lolardr.fmt)与[接口说明 §2.4.3](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/document/rdrsis.htm)给出小端定长帧与月心坐标。60 份标签均为 DE421 Mean Earth/Polar Axis。每帧 256 字节，`spot = 1…5` 的零基字节起点是 `40 × spot`，依次读取经度、纬度、月心半径、量程，偏移 +36 读 32 位质量字。经纬度除以 10⁷，东经为正，框选用整数边界。第 241–242 字节为帧离轴角，除以 20,000 得弧度。文件起始日期不保证与过境日相同。
2. 共 87,240 帧，43,583 个光斑坐标落框，低 8 位不为零剔除 4,758 个。再查半径、量程、时间和角度缺失值及 TDC 异常位 10，本批额外剔除 0 个。保留完整质量字供复查。位 8、9 表示 RMU 相位，位 11 是前一包的捕获状态；要求整个字为零会错误丢弃观测。
3. [LROC NAC 处理指南第 4 页](https://lroc.im-ldi.com/data/support/downloads/LROC_NAC_Processing_Guide.pdf#page=4)以同款产品示范半径换算。取 `h_m = (radius_mm − 1737400000) / 1000`。不减局部大地水准面。例取轨 7293 第 313 帧第 4 光斑，月心半径 1,735,455.594 m，球面高 −1,944.406 m。插值得到 −1,945.564310 m，故 Δh = −1.158310 m。
4. [DTM](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/APOLLO11/NAC_DTM_APOLLO11_E008N0234.IMG) 与 [CONF](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/APOLLO11/NAC_DTM_APOLLO11_CONF.IMG) 的内附 PDS3 标签均为 v1.9，尺寸 2111 × 13978、球半径 1,737,400 m、等距圆柱投影，中央经线 180°、标准纬线 1°、像元间距 2 m。CONF 的[外置 XML](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/APOLLO11/NAC_DTM_APOLLO11_CONF.xml)图像偏移为 2111 字节，与内附指针冲突。采用内附 `^IMAGE = 4` 的 6333 字节；总长 29,513,891 = 6333 + 2111 × 13978，且与 GDAL 读 IMG 的抽样结果一致。DTM 数据从 8444 字节开始。
5. 用投影偏移定位像元中心，只在四邻齐全、置信度均为 10–14 且 DTM 有限无特殊值时作双线性插值。750 点无法取得四邻、7,001 点未过置信度、随后无额外无效值。光斑中心采样没有模拟真实激光足印的面积权重，陡坡、错位、基准或轨道误差均可产生残差。

## 如何复核取样来源

以下外部查询和归档于 2026-12-25 UTC 访问。固定清单可直接重放。若需复查选轨，把以下三项存入 `local/altimetry/`，用同一环境运行 [selection.py](selection.py)。动态索引可能变化。实测重算与清单 60 项一致。

- [ODE 产品足迹相交查询](https://oderest.rsl.wustl.edu/live2/?query=products&target=moon&results=cm&ihid=LRO&iid=LOLA&pt=RDR4&minlat=0.31&maxlat=1.24&westernlon=23.37&easternlon=23.51&loc=f) 保存为 `odefull.xml`。RDR4 返回 26 个候选产品。足迹相交不保证激光发射或回波有效。
- [NAIF 节点表 v68](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/extras/orbnum/lro_v68.nrb) 保存为 `lro_v68.nrb`。按[表说明](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/extras/orbnum/orbinfo.txt)，经度为升交点星下点经度，不能直接当作光斑。另抽 34 个 2013 年及以后可能在日面的近赤道过境窗口，升轨用 23.32–23.56°E，降轨按升交点经度 203.86–204.09°E 粗筛并查降交时间，用太阳与候选经度差余弦 > 0.12 粗选。这个经验范围会漏掉偏航、夜间或大离轴观测。
- [PDS 归档索引](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/index/rdrindex.tab) 保存为 `rdrindex.tab`。用时间匹配并核实轨号。升轨取开头 1,280 帧；降轨估计交点前约 42 秒开始取 1,640 帧，1557、5729、10942 复用按逐点时间定位的 1,280 帧。采用有限片段，没有宣称检索了所有轨道。

另以 [ODE GDS 同框逐点查询](https://oderest.rsl.wustl.edu/livegds?query=lolardr&results=v&maxlat=1.24&minlat=0.31&westernlon=23.37&easternlon=23.51)作交叉检查。下载响应中的 `*_pts_csv.csv`，将其路径传给主程序 `--gds`。本次返回 10,347 点，按 MET 整秒、32 位分秒和光斑号匹配后，经纬度和半径全部吻合。仅覆盖 1383、1557、3469、5555、5729、10942 六轨；这些轨在二进制中另有 7 个边界点。未查明服务差异原因，统计只使用 [lola.py](lola.py) 解出的二进制点，不叠加 GDS。
