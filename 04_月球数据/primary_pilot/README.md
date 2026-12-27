# 主选 A 双轨 · 原始出处与证据范围

[预先登记](../../06_实验与结果/protocols/E032_主选A.md) · [复算与回执](../../06_实验与结果/replication/E032/) · [格式和掩膜依据](../primary_reader/SOURCES.md) · [E032 结果](../../06_实验与结果/records/E032/) · [E033 事后分析](../phase_transfer/)

本次采用 PDS 的标定数据记录（CDR），没有使用网站精选图、快视图或其他相机的影像。图中重采样、标记、对照和计算由本项目完成。[LROC 使用条款与引注](https://lroc.im-ldi.com/about/terms)的第一、二节分别说明 PDS 数据、网页选图及科研引注的区别。图示鸣谢 NASA/GSFC/Intuitive Machines（短署名 NASA/GSFC/IM）。以下列出实际产品和所用的 NAC 参照，核对日期 2026-12-27。

1. **归档目录与逐景标签。** [Lunar Reconnaissance Orbiter Camera SOC，LROLRC_1011 数据集，PDS4 1.0](https://pds.nasa.gov/ds-view/pds/viewCollection.jsp?identifier=urn%3Anasa%3Apds%3Alro-l-lroc-3-cdr%3Alrolrc_1011_data)。[父包 DOI](https://doi.org/10.17189/bx7p-0d06) 由目录列出，2023 是归档包引注年份。两景 2012 年 CDR 是 M188670665RC 和 M188684964RC，[逐景 URL、回执与两份 XML 摘要](../../06_实验与结果/replication/E032/receipt.json)对应 IMG 实际行段。没有将 EDR 作为本实验输入。
2. **仪器原文部分核实。** [Robinson 等，2010，Space Science Reviews 150，81–124](https://doi.org/10.1007/s11214-010-9634-2)。对成像区、暗参考和 I/F 使用的页码及格式冲突见 [SOURCES](../primary_reader/SOURCES.md)。
3. **辐射标定书目及摘要。** [Humm 等，Flight Calibration of the LROC Narrow Angle Camera](https://doi.org/10.1007/s11214-015-0201-8)。[机构目录](https://asu.elsevierpure.com/en/publications/flight-calibration-of-the-lroc-narrow-angle-camera/)列印刷卷期为 2016 年，200 卷 431–473 页。团队引注页采用早期在线年份。I/F 缩放常数直接取两份 PDS4 外标，不根据书目推算标定精度。
4. **几何标定原始出处。** [Speyerer 等，2012，ISPRS Archives XXXIX-B4，511–516](https://isprs-archives.copernicus.org/articles/XXXIX-B4/511/2012/)。本轮核实发表页和摘要。具体运算依据仍是 [相机内核和表模型](../repeat_geometry/)。本文不能为本次窗口的真实指向误差背书。
