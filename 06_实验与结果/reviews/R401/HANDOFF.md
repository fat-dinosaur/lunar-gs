# R401 · 训练前转接合同

本页描述读出，不授权追加评价、再生成、设备运行或训练。记录按 [FIRST](FIRST.md) → [PLAN](PLAN.md) → [人工与实现锁](LOCK.md) → [锁指纹](lock.json) → [运行清单](manifest.json) → [统计](outcome.json) 核对。读出包不进 Git。以本机单次导出目录为根，先核公开清单与每个相对文件 SHA-256。若清单或八字段不匹配应中止。

## 最小复核

从本工作树顶层执行。先将 `$conda` 指向已约定的 conda 可执行文件，`$export` 指向本机首批 R401 导出目录。两项均走 py312、单 CPU，无需影像下载。

~~~powershell
$d = '06_实验与结果/reviews/R401'
& $conda run --no-capture-output -n py312 python -B -X utf8 -W error "$d/synthetic.py" --full
& $conda run --no-capture-output -n py312 python -B -X utf8 -W error "$d/verify.py" "$export"
~~~

前者只用人工夹具，不再写人工锁。后者只读封存的衍生文件，不重启生成。分支提交了核查脚本，实拍原件与衍生件均只在原机。首次生成的程序入口为 `run.py --run-once`，需 R384 封包为唯一目录参数，只能在输入、授权、代码、输出空位均已核实且尚无公布结果的条件下执行。**本轮已占用该次机会**。不可清空、重命名或替换现有目录重跑。重读清单只验证一致性，并非数字签名或独立验证试验。

## 本机文件与口径

|名称|使用约定|
|---|---|
|camera.json、native.npz|与 R387 的相机及原生掩膜合同一致。带内 v 加 768 得原全图行。code16 为原始整数，d、D 为像素，z 为米。旧答 O 在左核的判据为 D 有限。loss、old 在两眼整带上。右 old 只是经 O 投影的最近格，不是右眼真值。|
|peaks.npz|classic 和 free 是未拼回原答的两张修正视差面。anchor 为稀疏旧答生成的局部面。peaks、peak_cost、peak_quality 每处最多三峰，拒答 NaN、无质量为 0。front 是第一峰启发式门。quality 为 free 对应权重。classic_source、free_source 的 0/1/2/3/4/5 表示未答、弱照片、其他照片、局部面、混合、全局中位。整张表来自同一组照片和本次搜索。|
|每臂 direct.npz|左核心格 384 行×512 列，D、z 分别为修正视差 px 和轴深 m，缺失 NaN。slope 为横纵的 D 差分或拟合斜率，tau 为条件宽度，sx、sy 为左图足迹，三项宽度单位均为 px。以 D 有限性为准，拒绝处其余量无物理含义。|
|每臂 seed.npz|八个数组，行与 id 对应。xyz 是左相机三维米制中心，scale 是三条米制标准差，quat 为 wxyz 主动旋转。alpha、gray 是开区间 (0,1) 的物理值，非 logit。整数谱系为 id、parent、born。|
|每臂 main_left.npz、main_right.npz|全带 image、alpha、z，物理 Z 的读数为前缀透射贡献加权均值，alpha≤10⁻⁶ 记零，z 不取倒数后混同于中心 D。mass 是按文件行序、只在固定眼域内求和的核贡献。group 和 pin 另有 small_left、small_right。主滤波加 .30 px²，小滤波加 .125² px²。|
|每臂 check.json、根目录 common.npz|check 是该臂封装验收，整体共同域结果见 outcome。half 是九个密集对照在各自眼域内 alpha≥.5 的交，不能替代固定分母。|

## 来源、坐标和后续入口

`direct.source` 取 −2 表示原答，−1 表示未答。9 是直接对照，8 是门失败后的经典回退（no_anchor 回退 free）。0..7 依次为经典原值、经典拟合、无锚拟合、同行拟合、首峰拟合、次峰拟合、第三峰拟合、首峰原值。有相同 D 也可能是不同来源。strict 只留原答和 group 的 0..7。O 不一定正确。前景 gate、出生和回退不具有独立概率含义。

若将来获授权，读取前把项目的算法代码根加入导入路径。`root` 为已核验的本机 R401 目录对象，`role` 为协议中的固定臂名。下例仅作内存接口说明。

~~~python
import json
from ellipsoid_gs import field, stereo78
meta = json.loads((root / "camera.json").read_text(encoding="utf8"))
k = stereo78.Stereo(**meta["camera"])
state = field.read(root / role / "seed.npz")
check = k.inspect(state)
chart = k.chart(state["xyz"])
~~~

中心反查槽位为 `row,col = divmod(id,512)`，投影到 `(col+1184,row+34)`。右眼光心为 (0.176252,0,0) m，右列为左列减 D 加 209.059。未签收的槽位没有核，不可把紧凑数组行号当槽位 ID。所有核是根，parent=−1。born=0 保留 O，born=1 为本轮新增，未表示优化步数。来源放在 direct 的逐槽表中。O 在本次各臂上的八字段完全相同，本次统一的核形、透明度与出生约定不等同于 R387 早期模型。

设备阶段如另获授权，由 [R387 原生模型](../../../05_算法代码/ellipsoid_gs/stereo78.py) 使用 `Model(k,state)` 首次编码。必须重新记录设备第零步与初始读数。这里没有优化器、设备重启块或设备渲染结果。不得把 CPU 重读、近似 float32 模拟或训练前中心直接称为设备第零步。评价时所有臂共用原照片、相机和支持规则，分开直接中心、由三轴混合的几何与后续训练几何。记录旧答、空白、近远及横四纵一两类边，并保留所有未答。任何新的参考接触需另行授权。
