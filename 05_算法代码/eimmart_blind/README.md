# E020　EIMMARTA 双右人工五例准入

[实施协议](../../06_实验与结果/protocols/E020_实施.md) · [人工例的既定选择](../../04_月球数据/eimmart_sim/PLAN.md) · [最终生成接口](../../04_月球数据/eimmart_sim/RELEASE20.md) · [相机](../../04_月球数据/eimmart_orbit/INTERFACE.md) · [求解器](../eimmart_pair/INTERFACE.md) · [影像签收](../eimmart_image/SCHEMA.md)

本目录仅处理**人工软件准入**。预测接收两条模拟影像带和站心坐标，不接收种子、处方、标签、检查报告或任何测高值。原始编号及真值对应由保管方单独持有。坐标可定位公开站点，匿名是指隔离处方和真值，不承诺隐藏地理位置。五例不能用于估计实拍精度。

## 版本和验证范围

- 从同一树的 [jackson_blind](../jackson_blind/) 已提交运行源码迁移。与其最终源码逐文件比较，[score.py](score.py) 保持原样，[gate.py](gate.py) 仅改实验名称。使用 [E020.json](../../06_实验与结果/protocols/E020.json) 的十法次序与区域常量。预测包和判定摘要的 schema 均为 **E020.double-right.synthetic.1**，与 E020 影像合同的 ARTIFICIAL 一致。
- 对齐合并基线 3c144ab。已用 py312 单线程运行 [18 项自检](test_synthetic.py)。输入是人造标记站、常数图带、平面数组和相机替身。覆盖 364 行假窗口的乱序与边界、跨帧边隔离、原权重、五份图带和回执、末包损坏、拒判后危险首峰、六法通过而十法不通过、五张输出表及摘要、相机切换和核池未清。只用源码解析核对了 23 个求解依赖和 10 个相机依赖。真实的 handoff.inputs 与 eimmart_pair.Strip 使用常数数组联调，target.load() 只检查同树代码与签名。
- 未接触原件、相机核、真实读数、旧区实测结果或私库。未运行开发窗、正式五例、求解器或实拍作业。未用生产水平表和姿轨表做全量复演。自检中的判定是预置逻辑分支，不能用作正式准入记录。生产内存及运行时间未测。
- 最终 [runtime.pair()](../../04_月球数据/eimmart_orbit/runtime.py) 用 GRAIL GRGM900C L600、PDS3、平台 v02、右头 v07、CSPICE。早期方案中预计的 direct 读取器已由 12 的实际接口和 01 的生成接口更新。预测和评分按相同提交保存源码清单，预测进程另需经批准的 spiceypy 8.4.0、可用的本地相机依赖及上游锁定的 Git 历史对象。验收和评分无需开启相机。

## 可以单独执行的人工自检

从合并后的工作树根目录，在 PowerShell 7 中执行。各角色只给本阶段需要的目录。下面的函数把单进程检查失败转为终止性错误。使用本机已安装的 conda 路径。

~~~powershell
$ErrorActionPreference = 'Stop'
$job = '05_算法代码/eimmart_blind'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = $env:OMP_THREAD_LIMIT = '1'
$env:GIT_NO_LAZY_FETCH = '1'
function Invoke-EimmartGatePython {
    & $conda run --no-capture-output -n py312 python -B @args
    if ($LASTEXITCODE -ne 0) { throw '阶段失败，停止并保留现场' }
}
Invoke-EimmartGatePython "$job/test_synthetic.py"
~~~

## 供保管方冻结后分阶段使用

以下各段是接口示例，实际输入和输出路径由保管方提供。生成、匿名编号、选择、抽种及披露由 [release20.py](../../04_月球数据/eimmart_sim/release20.py) 的责任方控制。这里不会触发生成。五份文件需逐份核对保管方另存的图带与标签承诺。程序能发现错位、重复和篡改，但不能单凭一份回执证明抽样随机性或私账正确。

**预检。** 保管方核对干净的同版本工作树、相机与求解依赖、环境、种子承诺及原始窗口表摘要，保存下列源码清单摘要。影像原件及标签文件不属于本预检输入。必须在各阶段使用同一套源文件。

~~~powershell
git rev-parse HEAD
git status --short
Invoke-EimmartGatePython -c "import sys; sys.path.insert(0, r'$job'); import seals as s; print(s.sha(s.encode(s.sources()))); print('eligible',len(s.windows()))"
~~~

[seals.py](seals.py) 锁定本目录五个运行文件、相机及求解模块和源码清单、公共几何与盘积分代码、公开区域表、输入清单、站窗表和两份实验配置。源码按 LF 规范化。相机输入清单还要求与生成端的 INPUTS_SHA 相符，站窗表另按原字节核对 WINDOWS_SHA。这些摘要各有用途，不能替代独立的预测承诺。

**角色目录。** 以下命令中的 `$Role` 取 test 或 dev。test 的 `$Images` 下只有 1 到 5 五个目录，各自仅一份 image.npz。独立的 `$Truth` 采用相同布局，每目录只有 truth.npz。dev 分别直接指只有 image.npz 或 truth.npz 的单例目录，输出使用全新地址。不要直接传入混放文件的生成私库。目录互不包含，按普通文件独立复制，拒绝链接。判定或生产接入异常不改编号、不换例。

**预测方。** 仅在预检和授权均完成后运行 [predict.py](predict.py)。`$Package` 不可已存在。已获准的 spiceypy 可按姿轨组约定在单独预测终端使用下列进程模块路径。输出末行是 prediction.json 原始字节 SHA-256。保管方将该行独立保存到包外的 `$Commitment`，格式为无 BOM 的一行小写 64 位十六进制文本，扩展名 .sha256 或 .txt。

~~~powershell
$env:PYTHONPATH = Join-Path (Get-Location).Path 'local/pkg/Lib/site-packages'
Invoke-EimmartGatePython "$job/predict.py" $Role --images $Images --out $Package
~~~

预测先校验全部输入，再逐例重新核对文件摘要并求解，避免五对图带同时常驻。每份结果在 `$Package` 的数字目录下给出 receipt.json 与 maps.npz，即使算法拒判也保留编号和空数组包。密集搜索覆盖原 ±11 km。只有事后稀疏旁证接收稳定 64 px 内缩区间，其结果不能修改首峰或投票。相机只开一次，要求空池进入、12 个核在用、退出后场景和核池清空。全部完成后才写 prediction.json。

**独立验收方。** 从无真值的独立环境运行。使用保管方的包外承诺。核对编号、来源、窗口资格、文件及各数组摘要、首峰、掩膜、格数和名义盘重算。test 应返回相同摘要且 verified 为 5。禁止以待验包自算的摘要充当承诺。

~~~powershell
Invoke-EimmartGatePython "$job/seals.py" $Role --package $Package --commitment $Commitment
~~~

**独立评分方。** 签收完成且另行放行后才可取得独立标签目录。程序重新验证整个预测包，之后才解析 `$Truth`。`$Report` 必须尚不存在。

~~~powershell
Invoke-EimmartGatePython "$job/score.py" $Role --package $Package --commitment $Commitment --truth $Truth --out $Report
~~~

末行给出 summary.json 的原始摘要。保管方需同时核对 prediction_sha256 与 artifacts 中五张表的字节摘要。cases.csv 逐例给出图带和真值指纹、原首峰误差、拒判、危险与两项资格。methods.csv 记录各方法覆盖、误差和盘支持。sectors.csv 和 bearings.csv 分列缺测方向。edges.csv 写出同帧边逐条差值及原分母，拒判和不完整边仍占行，缺值不填零。

## 固定口径

| 核对项 | 约定 |
|---|---|
| 输入 | 图带字段仅 if_image、pid、line0、lon_E、lat_N。顺序 M1098408548RC、M1098422839RC。float32 数组 2×400×5064，科学列 [24,5024) 全有限，外侧 NaN，两个 int32 原生起行为零基 0 到 51824。经纬度为 float64 标量，单位度。 |
| 标签 | 仅 lon_E、lat_N、height_m、spacing_m、row_bias_px，均为 float64。129×129，1.5 m，中心 [64,64]，列东行南。MOON_ME_DE421，径向高程相对 1,737,400 m 基准球，行偏为第二景实测减名义。 |
| 身份 | 13 轨每轨 28 窗，883 帧，3374 斑。5648 条同帧、8179 条跨帧边分别精确核对每轨 1/13 权重。准入只用同帧边。按顺序核对 364 窗身份、stable_64=1 和 interpolated=checked。入选窗需唯一高度区间严格包含 [−4300,3450] m。 |
| 抽样 | dev 只接 9686-279-3。test 排除 9686 整轨，五轨互异，纬度 23.59、23.80、24.01、24.22、24.43、24.64° 划定左闭右开的五带，各一窗。 |
| 方法与域 | plane、stereo、prior、gs、inverse、joint 是六法。另加 traditional、p_direct、p_gs、p_inverse。fixed 只作六法初始支持诊断，common6 为原六法共同域，common 为十法交集。四个新增高度须落在立体支持内，与立体初值相差至多 2.501 m。 |
| 合格 | status=ok 且原选中首峰 chosen 的中心高程误差模 ≤20 m，行偏误差模 ≤1 行，common6 至少 13313 格且中心和所有同帧端点的直径 5 m 均匀圆盘完整。十法在此基础上还需 common 满足相同格数与支持。 |
| 危险 | 只要原选中首峰高程误差模 >40 m 或行偏误差模 >4 行就计入，后续拒判也保留。 |
| 汇总 | 至少 4/5 例合格且危险数为零才有 proceed=true。十法另按相同规则给 extension_pass，未过时不否决原六法。dev 两项均为 null。十法资格不能救回六法失败。 |
