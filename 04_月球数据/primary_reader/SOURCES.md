# 主选 A 读入依据

核对日期为 2026-12-27。等级 A 是本轮直接取得并按原字节核验的两份公开外置标签。等级 B 是已读原始格式文档或仪器原文相关章节。等级 C 是本项目代码、已公开记录和本轮工程选择。未使用像元、附着头原件、快视、测高或地形产品。

## A · 逐景 XML

|PDS4 原始标签|长度 byte|SHA-256|
|---|---:|---|
|[M188670665RC.xml](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/M188670665RC.xml)|13,217|`6628ac8627ceea3bd6081845acb1b0a5177e227ffb6bc8bf3fb9c6dd76830047`|
|[M188684964RC.xml](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DATA/SCI/2012101/NAC/M188684964RC.xml)|13,218|`0a898cf16a3fbf0cb9515cbf4a51d64842c007e433f605358686bbafe71670dc`|

网页检索器未能直接打开 XML，改用普通 HTTPS 请求两个固定地址，均返回 200。未跟随重定向。检查了以下字段。

- `Identification_Area`、`alternate_id`、产品版本、轨号、RIGHT、质量码、合并数、预卷与首末钟。LID 末尾分别是 `nac.m188670665rc` 和 `nac.m188684964rc`。
- `File_Area_Observational/File`、`Header`、`Array_2D_Image` 的文件名、声明大小和 MD5、头长、字节偏移、轴序、元素数、`Element_Array` 与 `Special_Constants`。显示轴 Sample 和 Line 的方向也已比对。`scaling_factor` 有值，未指定附加偏置。
- [前期产品登记](../independent27/products.csv)和[头部摘要](../independent27/headers.csv)各只比对第 3、5 行的主选 A CDR。文件声明 MD5、头部 SHA-256、未来小窗原始字节 SHA-256 是三个不同对象。标签记录不能代替文件验收。

## B · 原始规范和冲突处理

1. [PDS4 二进制数据类型，第 2 页](https://pds.nasa.gov/datastandards/training/documents/PDS4%20Binary%20Data%20Type%20Definitions.pdf#page=2)定义 SignedLSB2 的符号和字节顺序。[Array 数据结构说明，第 1–3 页](https://pds.nasa.gov/datastandards/training/documents/Filling%20Out%20the%20Array%20Data%20Structure.pdf)给出字节偏移、乘法缩放、加性偏置和特殊常量。[PDS4 字典 valid_minimum](https://pds.nasa.gov/datastandards/documents/dd/v1/PDS4_PDS_DD_1K00/webhelp/all/ch05s998.html)要求处理低于下界的所有码，不能只剔除五个有名字的值。
2. [同卷 LROC EDR/CDR SIS v1.18，2010-06-09](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1011/DOCUMENT/LROCSIS.PDF)，本次取得文档的 SHA-256 为 `7ec67e7ca2d02eff7873ad7c4c66527959357fa7e34124932dafe84e07e3f45f`。按 PDF 页序核对第 11 页表 2.1、第 15–16 页 2.2–2.3 节、第 21–23 页 3.2.2 节和第 45–46 页附录 C。2.2 节说存储前放大 I/F，示例却将 32767 写进缩放字段，并沿用 52,225 条记录。那一组示例数字不能同时满足 52,224 行 × 5,064 样本 × 2 字节。两景的 PDS4 实际偏移、长度、标度和既有 PDS3 头字段彼此相容，应按 104,449 条 5,064 字节记录解释。2.3 节提及的零填是传输链路丢包处置，不是把所有标定值 0 作为缺失的规定。
3. [Robinson 等，2010，LROC Instrument Overview，4.1.1 节第 95 页](https://lroc.im-ldi.com/assets/LROC_instrument_overview-5b07a1035bc2625c486e7f3d5777034224aa9b6ea887b61fcfd962f863c675f9.pdf#page=15)给出暗参考、过渡和成像像素的数量及读出顺序。[同文第 102 页](https://lroc.im-ldi.com/assets/LROC_instrument_overview-5b07a1035bc2625c486e7f3d5777034224aa9b6ea887b61fcfd962f863c675f9.pdf#page=22)解释辐射因子 I/F。[DOI](https://doi.org/10.1007/s11214-010-9634-2)。读出成像区 `[43,5039)` 经过归档右相机的列反序映至 `[25,5021)`。SIS 附录 C 图 1 若按两端含端点理解，推得 `[25,5022)`。两者在文件列 5021 相差一列。这里排除争议列。表 2.1 的暗参考数本身不足以确定所有过渡像素。
4. [LROC 官方处理指南，第 5–6 页](https://lroc.im-ldi.com/data/support/downloads/LROC_NAC_Processing_Guide.pdf#page=6)第 5 步建议对未合并的 NAC-R 在回波校正后左裁 26、右裁 46。本模块保留完整坐标，在取光度时才应用这个内区。指南面向 EDR 处理，未据此认定本版 CDR 逐列均有相同伪影。

这里使用相关原文章节，没有审读全部论文或所有修订版本。按仪器论文 DOI 和 SIS 版本检索，未见消除上述边界差异的勘误。更新标签或格式说明时须重新检查。

## C · 相机约定和已测范围

- [repeat_geometry 的来源](../repeat_geometry/sources.json)只查 `primary.pids` 前两项和对应 A 条目。[附着标签摘要](../repeat_geometry/labels.json)用于与 XML 曝光码和精确时长比对。两侧时间均从同一预卷时标出发，不能将头部截短的小数重新作为标定。
- [runtime.py 第 28–73 行](../repeat_geometry/runtime.py#L28)给出校时参数、标签解释和场景次序。[optics.py 第 9–14 行](../repeat_geometry/optics.py#L9)及 [NAC 第 103–180 行](../orbit/pushbroom.py#L103)给出相机编号、成像列边界、光轴、焦距、列距和行中心时间。`0.0045` 与 `1024` 取自现有代码，未由 XML 独立估计。
- [批量正投影第 131–184 行](../repeat_projection/forward.py#L131)和[反向射线第 20–55 行](../repeat_projection/rays.py#L20)使用零基原生样本和行。连续边界为 `23.5 ≤ sample < 5023.5` 与 `−0.5 ≤ line < 52223.5`。脱离内核环境的批量接口还加 0.01 px 保护。几何命中与窗口内有足够亮度邻点必须分开判定。
- [复核脚本](verify.py)对使用的五个源码文件按 LF 固定 SHA-256，取相应函数、类或常量做独立核对。未执行模块顶层实景加载、自动数据获取或真实内核初始化。人工摄站与投影的测试只验证接口契合。
