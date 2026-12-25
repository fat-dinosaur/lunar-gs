# 时标、SCLK 与首末行

## 观测标签与采样时刻的区别

两景均为 2013-02-16 的左 NAC CDR v1.9，未做跨轨合并。这里 A 表示 [M1115627847LC](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/2013047/NAC/M1115627847LC.xml)，B 表示 [M1115656261LC](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/2013047/NAC/M1115656261LC.xml)。两个 PDS3 标签都是单独封存的 5,064 字节。对应 XML 与 PDS3 的 UTC 和 SCLK 字段逐项一致，XML 的 UTC 尾随零没有增加观测精度。

[LROC EDR/CDR 产品规范](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DOCUMENT/LROCSIS.PDF#page=28) 将 PREROLL 对应到图像采集前的 1,024 行，START、STOP 对应实际采集始末。[归档字段表](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1001/DOCUMENT/ARCHSIS.PDF#page=15) 关联到首末行。这些文字本身没有规定以首末行曝光中心反解行间隔。这里用 ISIS 实现和这两景的独立计数做区分。

[ISIS 左右 NAC 相机构造函数，第 50–108 行](https://github.com/DOI-USGS/ISIS3/blob/dev/isis/src/lro/objs/LroNarrowAngleCamera/LroNarrowAngleCamera.cpp#L50-L108) 优先按预卷 SCLK 定时，取值为 NULL 才走预卷 UTC。先把标签毫秒换成秒，作乘性与加性改正，再加预卷及常量时差。[行扫描探测器，第 123–124 行](https://github.com/DOI-USGS/ISIS3/blob/dev/isis/src/base/objs/LineScanCameraDetectorMap/LineScanCameraDetectorMap.cpp#L123-L124) 使用一基行号减 0.5。对零基行号 l 和本批 [IAK v05](https://asc-isisdata.s3.us-west-2.amazonaws.com/usgs_data/lro/kernels/iak/lro_instrumentAddendum_v05.ti)，结论是

- Δt = 标签行时长（ms）× 10⁻³ × (1 + 0.0045) + 0 s。
- 起始外边界 t₀ = ET(预卷 SCLK) + 1,024 Δt + 0 s。
- 第 l 行中心 t(l) = t₀ + (l + 0.5) Δt。末行 l = 52,223，结束外边界为 t₀ + 52,224 Δt。
- 整幅外边界之间共 52,224 个周期，首末中心之间只有 52,223 个周期。不能把 START 当首行中心再用 STOP 强迫拟合。

本批曝光码 92。按产品规范，(337.6 + 92 × 128/15) µs = 1,122.666666… µs，与 XML 原值一致。PDS3 为 1.122667 ms。IAK 后的主周期为 1,127.7190015 µs，XML 周期为 1,127.7186667 µs。半行为 563.85950075 µs。XML 相对主值从预卷累积到末行中心提前约 17.829 µs。本审计保持计划指定的 PDS3 主值，并列 XML 灵敏度。

## 标签实差

[结果](results.json) 中 clocks 含 ET、解码 UTC、原始整 tick 和各项差。下表时间均为当日 UTC，仅为显示转为六位小数。计算先在 ET 作差，符号统一为标签时刻减模型。

| 景与端点 | 标签 UTC | SCLK 解码 UTC | 模型外边界 | 模型首或末中心 | SCLK 减边界，µs | SCLK 减中心，µs | 标签 UTC 减中心，µs |
|---|---|---|---|---|---:|---:|---:|
| A START | 04:23:00.618 | 04:23:00.617610 | 04:23:00.617624 | 04:23:00.618188 | −14.31 | −578.17 | −187.70 |
| A STOP | 04:23:59.512 | 04:23:59.511579 | 04:23:59.511621 | 04:23:59.511057 | −42.32 | +521.54 | +942.89 |
| B START | 12:16:34.251 | 12:16:34.250625 | 12:16:34.250639 | 12:16:34.251203 | −14.25 | −578.11 | −202.83 |
| B STOP | 12:17:33.145 | 12:17:33.144596 | 12:17:33.144636 | 12:17:33.144072 | −40.29 | +523.57 | +927.75 |

SCLK 的 STOP 减 START 对 A、B 分别约为 52,223.97516、52,223.97690 个主周期，UTC 为 52,224.00254 个。四个 SCLK 端点距外边界均在 43 µs 内，与中心相差超过 520 µs。预卷 SCLK 解码 UTC 为 04:22:59.462840、12:16:33.095855，较毫秒标签分别早 160.40、145.32 µs。两个预卷及四个端点的 SCLK 解码 UTC 与相应毫秒标签之差均小于 0.5 ms。毫秒标签、计数和曝光中心应分别保留。

## 分开时钟映射与量化

用 [LRO 时钟内核](https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/sclk/lro_clkcor_2026259_v00.tsc) 及 naif0012.tls。[NAIF scs2e](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/cspice/scs2e_c.html) 的字符串路径与先编码 tick 再 [sct2e](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/cspice/sct2e_c.html) 的路径一致。分区 1，细分模数 65,536。冒号后是整 tick，不能当十进制小数。名义每 tick 15.2587890625 µs。实际换算用校时内核，除以模数只供下式分解。

记相邻标签的时钟换算 ET 间隔为 D，计数差按名义模数换成秒为 C，相关行数乘 XML、PDS3 校正周期分别为 X、P。恒等式 D − P = (D − C) + (C − X) + (X − P)。这里 D − C 含时钟到 ET 的换算及数值舍入，不能称为钟差真值。[checks.py](checks.py) 仅从封存结果重算。

| 时段 | 计数差，tick | D − C，µs | C − X，µs | X − P，µs | D − P，µs |
|---|---:|---:|---:|---:|---:|
| A 预卷至 START | 75679 | +0.060 | −14.017 | −0.343 | −14.300 |
| B 预卷至 START | 75679 | +0.119 | −14.017 | −0.343 | −14.241 |
| A START 至 STOP | 3859675 | +2.444 | −12.973 | −17.486 | −28.016 |
| B START 至 STOP | 3859675 | +4.411 | −12.973 | −17.486 | −26.049 |

按 XML 周期计算，两段理论 tick 各为 75679.918632、3859675.850211。两个实际整数都与逐段向下量化相容，不能据此断言产品生成程序如何截尾。两段相加解释 STOP 约 −42、−40 µs 的外边差。直接从大数 ET 中相减与先算小间隔的结果会有约 0.06 µs 以内浮点差，表中末位用于复算。

## 对地后果

在[固定虚拟像素](effects.csv) 上，两景同时漏掉半行会把交会点向南移约 0.810 m，径向约 −0.116 m，双射线间隔仍仅约 0.8 mm。只对 A 漏半行则间隔约 0.809 m。两景都以 START SCLK 作首行中心，三维位移 0.840 m，改作边界约 0.021 m。若以 START UTC 作边界则约 0.535 m。只替换预卷 UTC 为起算输入，三维位移约 0.222 m。漏掉 0.0045 的行时长改正约 199 m，漏预卷约 1,678 m。

这些是同一成像模型中刻意改动假设的后果。禁止由几何闭合、标签残差或覆盖率估计新常数。旧版 SCLK、曝光门控硬件时延与标签生产链未独立恢复。
