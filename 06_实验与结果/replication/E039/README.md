# E039 复算入口

按[预登记](../../protocols/E039_联合地址复核.md)执行。结果和限制见[记录](../../records/E039/README.md)。这是事后开发诊断，局限于 E038 冻结位置、面和 A 的原 15 窗。

## 统一命令

在项目根目录按下节设置单线程后运行，使用空目录或上次相同内容的目录。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B tools/lunar.py reproduce E039 --out local/rehearsal/E039/replay
```

按公开掩膜和中心矩复建 15 张面板并核验全部 20 个文件。输出目录写入 5 份记录，15 张面板仍按清单在原公库核对。930 行是 15 窗各 62 种关系，原向联合支持为 4,899 点。固定旧北向错配的 56 条存活边没有一窗满足容量。 这里只执行公开回放，不读观测缓存。入口先核对原清单及其输入、输出散列，保持预登记和原证据字节不变。

## 公开回放

在项目根目录、单线程、原 py312 及 NumPy 环境执行。第一条测试另需 SciPy，只用人工数组。后两条只用公开档案，不导入测量程序，不需要原始产品、SPICE 或网络。

```powershell
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:OMP_THREAD_LIMIT=$env:MKL_NUM_THREADS=$env:BLIS_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:VECLIB_MAXIMUM_THREADS='1'
$e='06_实验与结果/replication/E039'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/test_core.py" -v
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/replay.py"
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/check_maps.py"
```

[replay.py](replay.py) 固定协议、R189、R192 和 E032–038 偶数实验清单摘要。它核对 E038 面板、逐窗结果与旧总表，再用 [core.py](core.py) 从四个支持掩膜重造所有边、四象限和分母，从中心矩重算 Pearson、资格、四项族差、共有效窗与分解。逐字节核对 15 张面板和 5 份输出。[check_maps.py](check_maps.py) 另以标准库集合、排序、列表切片和小端打包独立核对 930 个有向映射摘要、四象限、资格、分数、16 个重排与 40 个单轴固定边判定，不调用生产和回放函数。这个补充检查器在结果生成后编写，未纳入生成时清单。公开回放能检查边和评分口径，不能单凭旧摘要或中心矩证明新地址和新亮度矩正确。

## 仅限已获授权且有原缓存的档案核查

保持上述环境，另需 SciPy、已核准的 SpiceyPy、原工作树的 A 名义几何内核和 E032 已核定的两套分片。无缓存不要运行，不会下载或替代。工作树按项目约定在主项目的 `local/worktrees/` 下时，只在取两景原矩形时临时切至主项目，其他情形以本树为根。SpiceyPy 可通过当前进程的 `PYTHONPATH` 指向已核准的覆盖包路径。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/measure.py" smoke
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B "$e/measure.py" all
```

- `smoke` 核 E034 行带、先复查 k=−3，不写文件。`all` 仍从该窗开始，逐窗检查，全部通过后要求与现有公开档案字节相同。初次登记结果用 `all --record`，只新建缺少的固定文件，不覆盖已有文件。精确字节重现依赖浮点环境。
- [measure.py](measure.py) 用 [R189](../../reviews/R189/) 的 `support`、`history.book`、`readings.rectangle/lookup/original` 和 [原相机](../../../04_月球数据/repeat_projection/)。从冻结表直接读取各宽度的留窗平移和每个面在 E036 的索引，核对峰记录，不遍历得分择优。E034 检查原训练偏移的行端点，无读图重估。历史按每轨每宽 85 个锚点和全径向细格重投，逐位核对两相及可达集的 SHA-256。排除用前两者的并集，可达集只作原链校验。按轨在完整矩形上另与异宽历史合并、膨胀，检查原 64、128 m 的 C、H 和 R189 的联合点数。行范围核对两轨 E034 同宽训练行。64 m 不采集密格亮度。
- 每窗逐行只取锁定矩形的原码列段。两种行分片的字节、逐窗摘要及有效性必须一致。原 85 点核对 128 m 八面的训练和交叉分数。仅在内存按 E038 的原密格计算 128 m 双线性 I/F，逐窗检查旧的方差、三项协方差、有效性、每面和每族分数，核 R192 旧边计数。无逐点亮度、图像切片或历史地址表落盘。

## 读表

- `panels/k00.json` 至 `k14.json` 对应 k=−7…7。`w64/w128` 存原偏移、历史及查询与训练的空行数、查询行范围和联合点数。`anchor_n/error` 为 128 m 原锚点分数核对数与最大绝对差。`masks` 为 C、H、J、K 的 4096 位小端十六进制，西南起向东快变。`moments` 的每项按 Fa、Fb、Ta、Tb、Ga、Gb、Pa、Pb 依次存两侧方差和协方差，单位 (I/F)²、分母 n，整项无边用 null。任一面不达标则该族相关占位 −1，另有有效位。
- [maps.csv](../../records/E039/maps.csv) 逐窗每项的 n、源宿四象限数（西南、东南、西北、东北）及有向边 SHA-256。先按首端格心编号升序排列，每边按首末编号交错存小端有符号 32 位整数。空集摘要为零字节的散列。
- [edges.csv](../../records/E039/edges.csv) 逐窗各转移两轴的外层、内层、旧边首端 D、宿端 R 数及两集合对称差。shared 为内层重排后仍同一对象的条数。三个比例分母分别为外层、内层、内层。bridge_self 只指桥接中的自配。汇总 pooled 合计边数再取比，不是打分权重。
- [trials.csv](../../records/E039/trials.csv) 逐窗每项资格、每面 Pearson、各族较小值、差和有效标志。首字母 C/H 为同宽，J/K 为两宽联合，H/K 加隔一像元。`JI` 为 J 原对应，`JE/JN` 为在 J 重排东优先、北优先。`CJN.old` 为 C→J 北向原边两端均在 J，`.D/.R` 为两侧各自原对应，`.swap` 保持 D 按 J 重排，`.bridge` 保持 D、R 两端集合分别排序后循环半长。各项的中心矩各自重算。
- [summary.json](../../records/E039/summary.json) 的 `pairs.TF.reordered.J` 为 J 的 T−F 旧口径检验，`pairs.TF.fixed.CJ` 为 C→J 固定旧边。`space` 为空间合格窗数，`all/up_all` 含 15 窗缺失占位，`common/both` 是两族共同有效数及均值，`wins/losses/ties` 只数真实可比者，`one_missing/both_missing` 分开。`joint` 使用同轴 old、D、R 三项共同有效窗，`decomposition` 另取外层错配、旧边、桥接、同首端换对、内层重排五项共同有效窗并列出 k。`gate` 区分通过、未通过、容量或纹理不足。`original` 和 `above_axes` 仅为中间条件，缺失占位不作获胜证据。
