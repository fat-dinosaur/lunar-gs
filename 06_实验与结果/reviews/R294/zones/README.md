# R294　独立恢复原图分区与旧 S 分母

从仓库根目录运行。需要已授权的 E042 T11 A、B 两站 30°、270° 四对缓存，下面用相对位置举例。只读各对的公开承诺、校正输入包与原预测包，输入包只解出 ROI。无需扫描和 E058 的任何结果。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B -X utf8 '06_实验与结果/reviews/R294/zones/zones.py' --run '../dec29-polar/local/polar/run' --out 'local/r294/zones'
```

## 坐标及交叉检查

[E042](../../../protocols/E042_POLAR.md) 的整数左眼格心 (u,v) 在 [R278](../../R278/PLAN.md) 整数格边坐标中对应 (u+½,v+½)。脚本按两名读者的 [第一套](../../R278/reader1.json) 和 [第二套](../../R278/reader2.json) 顶点顺序覆盖。对水平截线，若边界交点为有理数 a、b，取整数列 [ceil(a−½),ceil(b−½))。结果与逐列发向图像上方的整数叉积奇偶检验逐像元对照。后一判定在恰好穿过格心时令查询点向右无穷小移动，等价于含左端、舍右端。单独测试共用对角边的两个三角形。将同一 (u,v) 错当格边而丢掉两个 ½ 也计算一次，仅用于检验坐标敏感性。

四对输入和预测均先核对 [E042 原始清单](../../../records/E042/predictions.json) 的 SHA-256。旧 S 有值定义为原始视差有限，另验轴深有限性一致，缺测值为 NaN，有值范围合法，完整 ROI 的原预测数符合清单。按 [E049](../../../protocols/E049_实拍高斯.md) 原六带各取 [96+192k,160+192k) 行，k 为 0 至 5。全宽每对 743424 格，另取 [400,1904) 列每对 577536 格。两者均未交 Q。每对均核对分区计数和边际总数。四对回放与双路光栅核验均通过。

## 只在本地保存的接口

- A.npz 和 B.npz 各含 r1、r2，均为原图 (1216,1936) 的 uint8 数组，索引 [v,u]。0、1、2、3 依次为 U、T、P、X。两灯共用同站分区。
- denominators.json 按站给出两幅掩膜行主序原始字节的 SHA-256。各站灯下分 full 和 roi，missing、available 是该区域旧 S 缺测、有值数。missing_available_by_zone 两列依次缺测、有值，四行依次双 T、任一 T/P 去双 T、双 X、其余。corner_reader_change 表示错移后至少一位标签变化的格数，corner_zone_change 表示互斥分层变化格数，corner_zone_change_missing 只计其中旧 S 缺测格。

掩膜仅用于预测锁定后的描述性复核。双 X 包含背景，双 T 也没有独立地面真值保证。行带像元和不同灯下的同址重复观测不能作为独立地形样本。
