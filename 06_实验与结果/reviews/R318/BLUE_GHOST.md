# Blue Ghost 1 · 有连续驻留的证据，逐时标定仍待核

证据等级沿用[总表](README.md)。以下均指 Firefly Blue Ghost Mission 1，CLPS TO-19D，载荷 SCALPSS 1.1。与另一着陆器上的 1.0 及地面样机分开。数字取自任务组原稿和公开目录。本页没有读取任何影像产品。

## 原论文具体展示了什么

**A**　Tyrrell 等，[AIAA 2026-1312](https://doi.org/10.2514/6.2026-1312)，[NASA NTRS 20250010922](https://ntrs.nasa.gov/citations/20250010922) 的[公开正文转录](https://ntrs.nasa.gov/api/citations/20250010922/downloads/2026_SciTech_SCALPSS_PostLandingDEM_FINAL.pdf.txt)，§II 页 2–5，§III 页 6–7 图 6，§IV 页 9。图注明确每列为一个时刻的同一异焦对，上行为 SFL1，下行为 SFL3。下表按原文记录已经发表的三次拍摄，不新增选样。

|图 6|UTC，2025 年|文中太阳高度|可定位的观察|
|---|---|---|---|
|a，Cap35|03-02 17:46|约 8°|两眼都能看到东北支腿投影|
|b，Cap48|03-03 08:46|约 15°|影形和照亮区域改变|
|c，Cap60|03-03 21:47|该处未给|支腿影继续移过月面|

图注相邻间隔为 **15 h、13 h 01 min**，首尾 28 h 01 min。页 6 首段间隔写约 13 h，与两端标时差 2 h。保留矛盾，不能把拍摄编号差当小时，也不能把着陆时的太阳方位填给图 6。约 8° 到 15° 只给出高度差约 7°，缺方位时不能据此写成精确三维光向夹角。

**可以反驳“只是下降时边飞边拍”**。表中三个时刻均在着陆后，同一对固定在着陆器上的相机有局部共视。相机对本身也要核对。页 7 实用四种配对，其中 1–3 和 0–2 都比相向安装的相机相距近、视向更接近。这样的配置有利于相关匹配，同时削弱交会精度。广角可看约 3 m 直径区域，重叠集中在北侧姿控喷口附近。不能把广角覆盖面积或四机合并成果当作这一个异焦对的全域支持。

**也可以反驳“按时间叠加同一地标”**。作者在每一时刻的两眼之间找同一条影边，再把不同时刻落在不同表面位置的交会点合并。页 9 的约 25,000 点由多次拍摄、多种相机组合得到，其中约 22,000 点来自影线追踪，约 3,000 点为人工选取。作者仍待评估不同像对间精度和一致性。这些点与输入同源，不能用作独立真值。把不同时间的阴影端点当固定空间控制点，反而会引入假位移。

## 实装、时间与辐射的限制

**A**　Fahringer 等，[AIAA 2026-1309](https://doi.org/10.2514/6.2026-1309)，[NASA NTRS 20250010940](https://ntrs.nasa.gov/citations/20250010940) 的[公开正文转录](https://ntrs.nasa.gov/api/citations/20250010940/downloads/2026_SciTech_SCALPSS_Calibration_FINAL.pdf.txt)，§IV 表 1、§V.C、§VI.A/C、§VII。SFL1 用 B4 双机支架，与长焦共架，名义焦距 3.37 mm，水平视场约 93°。SFL3 使用 B3 单机支架，5.4 mm，约 67°。视场数出自上引 Tyrrell 页 5。四台短焦通过地面标志点、位姿解算和光束法平差建立着陆器系外参。集成前后的短焦内参有明显变化，飞行处理采用集成后版本。文中的飞行影像八点约束针对长焦部分，不能转用作 1–3 驻留稳定性检验。未从正文转录取出可直接调用的最终双机数值外参、实装基线长度和跨时投影漂移界，也未从图中估读。

**A**　Maddock 等，[AIAA 2026-1308](https://doi.org/10.2514/6.2026-1308)，[NASA NTRS 20250010973](https://ntrs.nasa.gov/citations/20250010973) 的[公开正文转录](https://ntrs.nasa.gov/api/citations/20250010973/downloads/2026_SciTech_SCALPSS_MissionOverview_FINAL.pdf.txt)，§II 页 3–4 表 1，§III 页 5–6。与上述两篇交叉核对得到以下约束。

- **标定日期有出入。** Fahringer 页 5 把集成后外参标定写在 2022 年 6 月。Maddock 页 4 记 2022 年 10 月交付，2024 年 2–3 月集成，2024 年 6 月标定。后者内部顺序较合理。两稿无法单独裁定版本，不能只靠年份选标定。需要能绑定支架、相机和飞行处理的版本记录。
- **多曝光。** 全局快门，2048 × 1536，3.45 µm，飞行 8 位，JPEG 质量设置 98。着陆约 10 s 后转入驻留模式，早期零增益，0.25、2、16、128 ms 包围曝光。Tyrrell 页 2 先扣暗值 15，再按曝光比与 10、239 计数门限合成 HDR，随后用 γ=2 调整，色调映射供显示。按此流程，两时刻两眼对应四幅合成图，名义需 16 个单曝光输入。没有证实档案逐件齐全、无损、等时或可按论文图版反推线性辐亮度。地面解析的单帧记录含曝光、增益、计时和同步信息，具体公开标签覆盖仍须核对。
- **并非连续定时且场景会变。** 开始由约 10 s、1 min、10 min 过渡到每小时一次，另有断电和临时拍摄。3 月 4 日因高温停机，13 日恢复，日落阶段另改曝光。Tyrrell 页 2–4 记 SFL0 受积尘遮挡，Cap45/46 之间清尘。对其他三眼的检查仅支持相应喷口附近扰动较小。图 6 的首段跨越这次操作。3 月 4 日约 08:12 UTC 首次钻探明显扰动地面，图 6 在其前。不能由此断言三次拍摄间全场完全静止，或断言 SFL1 与 SFL3 也发生过相同的镜面积尘。

## 公开复查到哪一层

**C**　[PDS 任务目录](https://pds-geosciences.wustl.edu/missions/clps/index.htm)中 TO_19D 指向成像节点。总包 [DOI 10.17189/xbv8-7s71](https://doi.org/10.17189/xbv8-7s71)，标识为 `urn:nasa:pds:clps_to_19d_scalpss`。核对日为 2026-12-29。`catalog.py` 只查三条目录头的两个官方接口和文档索引，不列原始影像成员。

|目录头|PDS 网页显示版本|Registry API 返回版本|API 编目数|
|---|---:|---:|---:|
|[总包](https://pds.nasa.gov/ds-view/pds/viewBundle.jsp?identifier=urn:nasa:pds:clps_to_19d_scalpss&version=1.1) · [API](https://pds.mcp.nasa.gov/api/search/1/products/urn:nasa:pds:clps_to_19d_scalpss)|1.1|1.1|不适用|
|[文档集](https://pds.nasa.gov/ds-view/pds/viewCollection.jsp?identifier=urn:nasa:pds:clps_to_19d_scalpss:document&version=1.1) · [API](https://pds.mcp.nasa.gov/api/search/1/products/urn:nasa:pds:clps_to_19d_scalpss:document)|1.1|1.0|8|
|[原始数据集](https://pds.nasa.gov/ds-view/pds/viewCollection.jsp?identifier=urn:nasa:pds:clps_to_19d_scalpss:data_raw&version=1.1) · [API](https://pds.mcp.nasa.gov/api/search/1/products/urn:nasa:pds:clps_to_19d_scalpss:data_raw)|1.1|1.0|9,458|

三个头的网页终时均为 `2025-03-16T10:06:38.741Z`，API 均为 `2025-03-16T22:06:38.741Z`，差 12 h。不能将该差值作帧时修正，也不能据目录总数倒推驻留双目数量。API 总包 1.1 的修订说明指向 DOI 更正，不能据此宣称相机模型已有更新。

[文档索引](https://pds.mcp.nasa.gov/api/search/1/products/urn:nasa:pds:clps_to_19d_scalpss:document/members)中，`Image Capture Descriptions` 说明按次给开始时间、帧数与简述，表 5 另有 `Surface Captures` CSV。两份标有 descent 的表限下降。另有标签字段说明和用户指南。[标定备忘录的登记说明](https://pds.mcp.nasa.gov/api/search/1/products/urn:nasa:pds:clps_to_19d_scalpss:document:calibration_memo.txt)称公开标定后再更新，当前所见文档索引未给可直接使用的参数文件。成像节点的备忘录、指南和字段说明 HTML 直链本次返回 403，未核正文。这里没有据此认定数据永久不公开。没有读取附表内容、影像条目或标签，也没有把论文 Cap 号冒充 PDS 产品号。

后续若另获授权，最先要闭合的是 **论文图注 → 驻留汇总 → 相机身份与各档 UTC → 同版内外参与响应 → 跨时共视误差界**。核验入口已明确，当前证据停在论文与目录层。
