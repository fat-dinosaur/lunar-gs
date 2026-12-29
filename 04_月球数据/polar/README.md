# POLAR 实验室摄影数据

选用 NASA Ames Research Center，Intelligent Robotics Group 发布的 [Polar Optical Lunar Analog Reconstruction (POLAR) Stereo Dataset](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/)，Uland Wong 等，2017 年 5 月。以下均在 2026-12-29 UTC 核对。官网列 2023 年两件损坏影像修复和 2025 年外部标签链接更新。本次只用官网 Terrain 11，未用社区标签、合成几何或配套 Traverse 序列。

## 证据与使用范围

- [用户手册 V1.4，2023-10-09](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/PolarDB_Readme.pdf)，全文 18 页，SHA-256 为 982915604e192d7782de8e48e3e67bcd2e11aaab42ec39953e538fc9e5983ff5。第 5–9 页说明 JSC-1A 模拟月壤、钨卤灯与传感器。表 3 的 Terrain 11 为直径约 1.5 m 的人工新鲜坑及 9 块岩石。第 10–16 页给出组织方式、相机标定与扫描坐标，第 17–18 页给出近似站位和灯位。
- 原站提供公开下载、引用格式和研究目的，网页、手册与该 ZIP 目录中均未见单列的开放数据库许可。按 [NASA 媒体使用说明](https://www.nasa.gov/nasa-brand-center/images-and-media/)注明来源，注意第三方权利，不表示 NASA 对本工作背书。不据此推定整个数据库获得特定开放许可。仓库只给取数方法、索引、校验和及本组统计，不再分发原件。
- 这是地球实验室的真实相机观测。月海模拟物不等同于极地高地物质。近场灯的入射角与强度随位置变化。Faro X330 与相机共架并分时扫描，手册第 7 页脚注的单次测距精度小于 2 mm 不涵盖遮挡、角度、投影、配准和离散栅格误差。未据此设定地形真值精度。

## 取数与传感器

[Terrain11_FreshCrater.zip](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/PolarDB_download/Terrain11_FreshCrater.zip) 实测 927,427,278 字节，HTTP Last-Modified 为 2024-01-10 20:25:32 GMT。ZIP 中央目录共 486 项，含 444 幅 PNG、3 件 ASCII XYZ 及 1 件标定。每个机位的车灯开关、太阳灯编号和不同快门均为观测条件，增加照片数不增加独立地形数。

[切片清单](slice.json)逐件给出原成员名、本地别名、原始 DEFLATE 流起点（0 起）、压缩长度、原始长度、CRC32 和解压后 SHA-256。该清单按原 ZIP 最后 200,000 字节内的中央目录解析，尾段 SHA-256 为 aa8e7d38397edc6a0a77751a5d0a0783785af1fd18c757c99bff5c0c8f41dc02，不代表整个 ZIP 的散列。所选条目的本地头是 30 字节固定部分和 ASCII 名，不含扩展。程序按字节范围取 16 个成员，共 112,596,124 压缩字节。返回整包、区间错位或散列变化即停止。

- 输入取 PosA_1500_Loff、PosB_4000_Loff、PosC_1500_Loff 三站的 Sun_30 和 Sun_270，各站同曝光 256 ms 的左、右两帧，另取该地形 stereo.calibration。固定近场灯的位置见表 4，Sun_30 为 (1.422, −3.594, 0.583) m，Sun_270 为 (−4.109, 0.271, 0.591) m，原点在沙箱中心。站位为约数，文件夹距离码不能直接用作相机光轴深度。未给出各站到沙箱坐标系的精确旋转。
- AVT Manta G-235 单色，像元 5.86 µm，镜头 Goyo 12 mm、F/8。未校正像素 1936 × 1216，单通道 uint16，合法 DN 为 0–4095。文件标定得到左右焦距分别为 (2068.44, 2064.29)、(2065.6, 2061.9) px，主点 (964.405, 593.512)、(952.098, 606.559) px。畸变顺序 k1、k2、p1、p2。左到右平移为 (−0.301556, 0.000599, 0.001489) m。以文件中的旋转和平移作校正，不用表 2 圆整基线。未融合 HDR，未做辐射定标。
- 评分另取各站 GroundTruth_ascii/Pos*.xyz。每行按扫描行列、三维坐标（m）、回波强度排列。按左目到扫描器外参的逆映射投回照片。未使用可选的组织点图、插值补洞或扫描参考参与初始化。本站有多次光照，但只有一次空间参考。

进入[算法复现入口](../../05_算法代码/polar/README.md)、[预先冻结的开发协议](../../06_实验与结果/protocols/E042_POLAR.md)或[实测记录](../../06_实验与结果/records/E042/README.md)。
