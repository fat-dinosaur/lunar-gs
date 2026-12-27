# 证据等级与复算

查阅日为 2026-12-27。A 指本次逐件核验的公开原始元数据，B 指已读原文相关章节，C 指会议摘要或项目内既有规则。证据等级只对应表中命题。无任何高程均值、精度汇总反算或样本再使用。

## 可追溯到什么

| 证据 | 核实位置与用途 | 尚不可推出 |
|---|---|---|
| A · [LROC NAC 立体目录说明](https://data.lroc.im-ldi.com/lroc/view_rdr/SHAPEFILE_STEREO_OBSERVATIONS_EQ)和 [PDS 360° ZIP](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-5-rdr/LROLRC_2001/EXTRAS/SHAPEFILE/STEREO_OBSERVATIONS_EQ/STEREO_OBSERVATIONS_EQ_360.ZIP) | 60°S 至 60°N，IAU Moon 2000，说明中 IMAGE_NAME 至 LL_LON 字段和末行发布截止日。核对整件 SHA-256、DBF 的 ZIP CRC、结构和行数。最晚拍摄日 2026-09-15 | 未知编制足迹使用的逐景姿轨解、形状模型和舍入细节。即使排除大抖动，局部仍可能受抖动影响 |
| A · [16 份原始 XML 链接与摘要](products.csv)和[附着标签散列](headers.csv) | PDS4 的 Identification_Area、Alternate_Id、Time_Coordinates、任务字段、Header、Array_2D_Image 与 File，交叉核对 PDS3 记录边界、ORIGINAL_PRODUCT_ID、轨号、三种时钟、曝光、质检和图像尺寸 | 不能确认像元完整性、整件实际散列、科学列边缘、遮挡、光度或匹配质量。标签指示“机会目标”，不据此命名地貌 |
| A · [NAIF 清单](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/index/checksum.tab)与 [12 个标签](kernels.csv) | 仅查四个拍摄日期对应的 lrorg、lrosc、lrolc，按文件名日期含当日、同族版本号最大选候选，再用标签 MD5 和起止时刻覆盖每景起止 UTC 作二次确认 | 尚未查二进制段间空隙、SCLK 分区、插值质量、闰秒表、仪器内参、参考框架与星历优先级。不能称已恢复推扫 |
| B · [NAIF SPK 说明](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/spk/spkinfo.txt)和 [CK 说明](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/ck/ckinfo.txt) | lrorg 合并任务日定轨 fdf29，lrosc 为平台姿态，lrolc 为温度校正的相机姿态。lrorg 为拟采用的普通解，未混用重处理的 lrorp | 不能保证是最优轨道，亦未证明定轨观测、参考框架和标定互相独立。不同年度的文件名只能说明非同一标签 |
| B · [Wagner 等，2024，The Planetary Science Journal](https://iopscience.iop.org/article/10.3847/PSJ/ad54c6) | 正文第 3 节的定位误差、2018-03-12 MIMU 关闭段和文末选片建议。常规定轨下单景位置误差可能达 100 m，两幅未控制影像间可达 200 m。按其建议优先 2009-09-15 至停用前 | 属一般水平定位量级，不是本片上界、垂直精度或误差分布。本文没有照搬依赖测高的精化轨道建议 |
| B · [LROC 官方处理指南](https://lroc.im-ldi.com/data/support/downloads/LROC_NAC_Processing_Guide.pdf) | 第 1–3 页，影像命名、基本 spiceinit 和形状模型段。`spksmithed=true` 可接入 LOLA/GRAIL 解，默认形状也可能引入 LOLA | “只从原片开始”不能排除软件自动加载其他数据。未来须禁用自动地形和在线自动选核，逐件核实白名单 |
| B · [Henriksen 等，2016，ISPRS Archives XLI-B4, 397–403](https://isprs-archives.copernicus.org/articles/XLI-B4/397/2016/isprs-archives-XLI-B4-397-2016.pdf) | 第 397–398 页的第 2.1、3 节，NAC 常见交会角 10°–45°，SOCET SET 流程以初始地形对齐 LOLA，再将控制点引回三角测量。这里另取 15° 下限 | 工艺证据不能代替逐件生产记录。这是 2016 年会议原文，未把目录另引的 2017 年 Icarus 论文当作本次已读全文 |
| B/C · [官方 IFP ASP 产品字段](https://data.lroc.im-ldi.com/lroc/view_rdr/SHAPEFILE_NAC_IFPASP_DEMS)和 [Schmedemann 等，2026，LPSC 1432](https://www.hou.usra.edu/meetings/lpsc2026/pdf/1432.pdf) | 仅读网页字段定义和会议摘要第 1–2 页的 ASP 处理段。Image1、Image2 可查来源。作者说明用 LOLA 纠正高程偏移、滚转和俯仰 | 未读派生目录数据、逐件地形或统计值。不能凭同名方法断言每版都用了相同控制点，也不能把“另有误差字段”当作独立真值 |

对 Wagner、Henriksen 两篇原文补查了更正信息。检索结果中未见改变这些段落的更正或撤稿通知，未完成全库追踪。滚动档案可能更新，原始链接见表和 CSV。目录与 NAIF 清单的字节版本以 [audit.json](audit.json) 的 SHA-256 为准，新版重跑如不符须保留差异并另建版本。公开网页检索器未能稳定打开部分逐件页面，逐景身份以 PDS 原始 XML 和 PDS3 实读为准。

### 两条常见的错误论证

1. 不同文件或不同相机标号并不自动产生两次独立观测。EDR 和 CDR 的实际同源例见[主报告](README.md)。同曝光左右相机还共享时间、平台姿态和定轨，不能分摊为两个盲样本。
2. 假设两个异轨地形都含同一项 `u(X,Y) = a+bX+cY`。即使 `u` 很大，相减仍完全抵消。若先把验证面配到模型上再打分，也会主动去掉真实待发现的平移或倾斜。两个生产流程都可能用同类控制，不能因软件名或轨道不同就否认这种反例。选择只留出原生影像，可隔开曝光和拟合数据，仍共享平台、标定方法、月固系和足迹筛选过程。

## 标签实读与失败记录

- [products.csv](products.csv) 的 `original` 为 EDR 目录原址或对应 CDR 卷名构造地址。LROC 对 16 个原址的 HEAD 均返回 302，目标与 `img` 列 NASA PDS 地址逐一相同。对 NASA 地址单独发 HEAD 均得 403。首件 `M188670665RC` 以 Python 标准库 http.client 发起首段 GET 也得 403，未读响应体。不能从这些返回码判断公开影像缺失或受限。
- 总控另核首件首段得到 206。本工作树随后用 requests 2.34.2 的 Session、流式 GET、`Accept-Encoding: identity`、禁止重定向，逐件请求 `bytes=0-2047`，确认固定记录、记录长度 5064、标签一条、图像从第二条开始，再请求 `bytes=2048-5063`。**16 件各两段全部 206**。逐次确认 Content-Range、总字节数、传输长度和编码，拒绝 200 整件响应。两客户端差异的原因未经验证。实际范围仅覆盖标签，第一像元在偏移 5064。未试取像元、缩略图和大栅格。
- 例如 `M188670665RC` 依次为 `bytes 0-2047/528929736`、`bytes 2048-5063/528929736`，合并标签 SHA-256 为 `5b92f89d45602a858d4107d152e79a0a039e0337a2d5c28a178d12bdc3209e4d`。每件 EDR 声明 264,467,400 字节，CDR 528,929,736 字节。`img_md5_from_label` 是 PDS4 对文件的声明，没有校验任何完整影像。PDS3 图像对象内的校验值与文件级声明不可互换。
- UTC 结束减开始，再减 `52224 × line_exposure_duration`，余量为 87.5984–99.7296 ms。XML、附着标签和目录的曝光值符合各自精度，仍不能把曝光时长直接当行间隔，或将上述余量拟作校正量。
- 可复核归档元数据按不同对象计 4,426,792 字节，另加 81,024 字节 PDS3 附着头。合计 4,507,816 字节。另一次全目录与外置标签联网复算重复 4,426,792 字节。两次成功的归档元数据读取共 8,934,608 字节，此数不含 HTTP 头、网页文献查询或失败应答，不是线路流量审计。无二进制姿轨、影像或测高样本入库。

## 复算入口

在仓库根目录用 PowerShell 7 和约定的 conda py312 运行。筛选使用 Shapely 2.1.2、GEOS 3.14.1。前三项全离线，不需要任何原始归档。CSV 和历史隔离文件按换行归一为 LF 后核散列。外部文件散列按原字节。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$d = '04_月球数据/independent27'
conda run --no-capture-output -n py312 python -B -X utf8 "$d/audit.py"
conda run --no-capture-output -n py312 python -B -X utf8 "$d/test_audit.py" -v
conda run --no-capture-output -n py312 python -B -X utf8 "$d/plot.py"
```

- [audit.py](audit.py) 默认由收录的八景、16 对内外标签摘要、12 条内核标签及历史隔离名单复算双区几何。只检查已保存的摘要和哈希，不能仅凭摘要复现原标签解析或全部排名。若持有原版光学 ZIP，追加 `--catalog` 和 ZIP 路径可在离线状态重排全部 24,995 条记录。
- 追加 `--online` 只查同版公开目录、16 份 XML、NAIF 索引和 12 个 LBL，单轮负载上限 5.74 MB，无 IMG 请求。实跑与 [evidence.py](evidence.py) 锁定的版本、逐件记录、历史身份映射、各层分母和前十名相符。另用 `--catalog` 通过完整离线排序复算。
- 另一次单独追加 `--headers` 只核 16 件 PDS3 头、最多 81,024 字节。实取使用 [attached.py](attached.py) 的范围与字段校验，首件两份头先分段核对，再送同一解析器。离线用实取字节替换网络层重放命令入口，未为测试重复请求头。程序不会读图像数组。两种联网模式互斥，均需在获准的元数据范围内用。
- [九项离线测试](test_audit.py) 涵盖双区复算、横移 50 m、重复源号、改钟、标签覆盖不足、二进制链接和未知目录拒收、越过头部一字节、伪造响应与记录长度。绘图命令只比较源码和现有 SVG，需要重制时可单加 `--write`。
