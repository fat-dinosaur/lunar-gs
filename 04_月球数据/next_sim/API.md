# E014 双右人工门禁接口

基线 `ab3f32c`。仅面向 JACKSONPK01 双右人工软件检查，不输入真实图像、地形或测高。公开开发例一个，保留五例尚未授权。物理与判据见 [plan.json](plan.json)。仅新增本目录。正式入口强制拒绝，连种子也不读取。后续需单独授权及审计版本才能放行。

在 Python 模块搜索路径中加入本树的 `04_月球数据`，调用 `next_sim.recipes.load_cases()` 得 `("dev",[case])`。开发站 `10079-594-3`。在 `next_orbit.runtime.pair(shared)` 上下文内，`next_sim.simulate.arrays(cams,case)` 返回 `image, truth, diagnostics` 三个字典。`generate(cams,"dev",1,case,verify=False)` 落盘至本目录下忽略的 `raw/dev/1`，`verify=True` 逐项比对。命令行 `simulate.py [--shared 项目根] [--verify]` 仅供相机模块及核就绪后的开发例使用。当前基线未含该模块。

**十法仅可共用 image.npz**，禁止向算法传入 truth.npz 或 checks.json。双右顺序 M1112885551RC、M1112899753RC。image.npz 包含 float32 `if_image[2,400,5064]`、Unicode `pid[2]`、int32 `line0[2]`、float64 标量 `lon_E,lat_N`。光学列为零基 [24,5024)，其余 NaN。首行取零高中心原生投影行的最近整数减 200。第二景观测行等于无偏行加偏行，逐行位姿按实际观测行减偏行求取。truth.npz 含同一经纬度以及 float64 `height_m[129,129],spacing_m,row_bias_px`，参考球半径 1737400 m，格距 1.5 m，列东行南，中心索引 [64,64]。用 `allow_pickle=False` 读取。待 `jackson_pair` 接口实测后另报。

[436 窗](../next_region/centers.csv) 全数进入几何预筛。中心在双相机各自 64 px 裕量的唯一高度窗须严格含 [−4300,+3450] m。开发站取靠近粗双右覆盖中心 (196.916°,22.05359°) 的固定窗，若不合格则停止。保留站将按固定五个纬带各抽一窗，轨号互异并避开开发轨。随机种子仅保存在本树本目录的忽略区，承诺见计划。仅冻结抽取算法和种子，未物化保留参数或样例。高程、地表、反照率、照明与探测器扰动完全人工，沿用双右五例的扰动尺度和完整支持门槛。倾向覆盖居中、可见高度跨度大的位置，排除了部分边缘困难样本。不同编号仍使用同一相机对，不能外推真实地形精度。
