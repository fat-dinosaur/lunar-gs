# E008 月球车二区双右影像封存

**影像下载前的限制。** 按 `db0b142`、`e7916ca` 选区与 `899503e`、`2a6b8a7` 的 [219 个预选格网](../lunokhod_sites/README.md)，在双右观测的整个 97 km 隔离区保持开发禁入。只在独立验证的正式算法和判据公开后，才允许由该算法处理相应影像。正式结果列出全部 8 轨和所有预选地块，保留选址过程中遇到的分层冲突和失败地址。任何范围截断不得作为外部地形先验。按照影像预报后读取同帧测高的顺序执行，处理规则不得根据本区可见数据重新选择。

此时只取得原始产品的字节、散列和已许可的标签。不得查看影像、缩略图、统计像值、区域 DEM 或测高。标签与 [行时及轨道输入](../lunokhod_orbit/inputs.csv) 相互核对。固定 GRAIL ES04、平台 CK v02 与相机 CK v09。PDS4 标签来自 [M1113965174RC](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/2013027/NAC/M1113965174RC.xml) 及 [M1113986482RC](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/2013028/NAC/M1113986482RC.xml)。

在根目录以 py312 执行 `python 04_月球数据/lunokhod_images/sealed.py`，串行获取两幅约 1.06 GB，支持已校验字节范围的断点续传。`--offline` 只验本机完整数据。原始对象存于忽略目录 `local/lunokhod_images`。
