# R387 · 完整场和后续出生接口

[训练模块](../../../05_算法代码/ellipsoid_gs/stereo78.py) · [重读模块](../../../05_算法代码/ellipsoid_gs/stereo78_read.py) · [封存清单](manifest.json) · [独立重放](replay.py)

## 读取什么

本机 R387 成果根内所有文件都是只读交接件。公开清单只保留相对键和 SHA-256。输入为 [R384](../R384/README.md) 的两个原封包，以摘要引用，不复制原照。camera.json 提供 camera、左核心框、原图带起点和两输入散列。settings.json 另记实际种子、训练预算、环境版本与眼域分母。native.npz 是未训练的原生对照。

|对象|键和单位|不可混用|
|---|---|---|
|原生左核心 384×512|code16 原始码，d、D 均为 px，z 为 m，未答均用 NaN 表示，原始无效码保留|d 是左右下标之差，可为负；D=d+209.059 为正深度换算量|
|固定支持，2×432×2880|loss 是两眼训练域，old 是左原答与右侧最近整数格去重的标记|均为本次坐标推导。右格非独立右眼求得的深度|
|各臂 providers.npz|source 为 384×512 左核心供者索引，行优先，−1 表示未放置|这是来源关系，不能当作遮挡或深度质量标志|
|各臂 seed.npz、encoded.npz、restart.npz|双精度构造场、首次浮点编码物理场、可精确重启的原生块|编码改变末位。真实第 0 步按重启后的场比较|
|initial.npz、final.npz|第 0、60 步八字段场|先按 manifest 校验再用 field.read 重载|
|initial_params.npz、final_params.npz|p=(u,v,D)，q 为四元数块，s 为三轴自然对数，a 与 c 是透明度和灰度 logit，另有三项谱系|重建新 Adam 时从这些参数开始，不能假装恢复了旧 Adam 历史|
|initial_left、initial_right、final_left、final_right 的 npz|整带 image、alpha、z，另有每核 mass 和 radius|z 是各层中心轴深的前缀贡献加权平均，alpha≤1e−6 为零未答。mass 只在该眼固定 loss 内积分。radius 是设备足迹半径|
|history.npz|mse 为 60×2，每步更新前。grad_norm 为 60×6，依次 p、q、s、a、c、D|末步更新后的读数见 final 与 report.json，不能用历史尾行代替|

图像按 [行,列] 索引。左眼空间向右、向下、向前，以米为单位。原图垂向坐标为带内 v+768。左核心原生带切片为 [34:418,1184:1696]。左、右主点各为 (1445.077,216.186)、(1654.136,216.186)，右光心 (0.176252,0,0) m，焦距 4161.221 px。两眼渲染均不重采样原图。单核中心可由 D=fB/Z 还原 d。若另对渲染的混合 Z 求倒数，得到的是一个读出约定，与逐层视差的加权平均一般不同。正深度门之外不得求倒数。禁止把 R384 共主点画布的列直接送入本相机。

## R386 或其他上游最小合同

代码根加入导入路径。建立相机、提供完整场、以原生照片和布尔有效域接入。下例为接口说明，不是本次运行之外的实测授权。

~~~python
from ellipsoid_gs import stereo78 as api
from ellipsoid_gs.stereo78_read import reload_pair

k = api.Stereo(**camera)
k.inspect(state)
gs = api.render41.load_graphdeco()
cams = k.cameras(gs)
target, use = api.observations(k, gray01, fixed_domain)
m = api.Model(k, state, native=restart_or_none)
m.guard()
metrics = m.step(cams, target, use)
state1, params1 = m.export(), m.native()
# 调用方分别写入新文件，不能覆盖任何既有场。
state2, views, checks = reload_pair(new_field_file, k, cams, use)
~~~

1. 逐核行对齐的 xyz、scale 各 (N,3) 米，scale 为三正标准差，quat (N,4) 为单位 wxyz、主动旋转局部到左相机。协方差为 R diag(scale²) Rᵀ。alpha、gray 各 (N,)，可训练输入在 (0,1) 以便取 logit。全体有限，正定，中心在两眼视口、深度与视锥守卫内。违反时拒绝，不替上游夹值。
2. id、parent、born 均为 (N,) 有符号整数，id 非负唯一，根 parent=−1，子代 parent 小于 id，born 非负。本轮所有根 born=0，id 为左核心初始位置的行优先索引。独立新生核由上游分配未使用 ID，列明生成步、父子关系、证据、被拒原因和核数成本。附加的来源索引另存，不塞入八字段契约。
3. gray01 与 fixed_domain 均为 (2,H,W)，取值域内照片必须有限，域外无效值在构造目标时移除。新生策略可以改场，不隐式改变眼域。仅供物理场时传 None 做首次编码，重新检查物理回投和身份。已知原生块时要求其导出与给定场完全相符。变拓扑的 Adam 状态迁移尚未实现，若新生后重启须同预算对手也重启。
4. 本轮的供者与原答统计按旧 ID 还原核心槽位，不能直接套在新 ID 上。另建新生来源映射。相机、Model、直接重读可独立复用；冻结驱动只接受当前两包。不要解除其输入锁。

## 复核命令

在工作树根目录、PowerShell 7 和 conda 的 py312 下。只核公开统计无需本机素材。传入本机成果根可核实 80 件实物。GPU 入口要求核验过的 [E012 本地运行库与光栅器](../../../05_算法代码/official_probe/README.md)，仅进程内设置 PYTHONPATH 与 LUNAR_DGR，后者指向扩展包的父目录。桌面 CPU 版 torch 不兼容。原启动方式为 conda run -n py312，以下在激活 py312 后等效。GPU 命令逐条等待结束。

~~~powershell
conda activate py312
$r = '06_实验与结果/reviews/R387'
python -B "$r/verify.py"
python -B "$r/verify.py" "$sealed"
$env:OMP_NUM_THREADS = $env:OMP_THREAD_LIMIT = $env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:VECLIB_MAXIMUM_THREADS = '1'
$env:PYTHONPATH = $verifiedGpu
$env:LUNAR_DGR = $objects
$env:CUDA_CACHE_DISABLE = $env:NVIDIA_TF32_OVERRIDE = $env:PYTHONNOUSERSITE = '1'
$env:CUDA_MODULE_LOADING = 'LAZY'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -B "$r/synthetic.py"
python -B "$r/smoke.py"
python -B "$r/replay.py" "$sealed"
~~~

仅在获准另作独立重算时，训练入口为 `python -B "$r/frozen.py" "$r384" "$newOutput"`。两个参数分别指封存输入根和不存在的新目录。它不运行匹配。重算不可复用已占目录，CUDA 训练结果不预设逐位相同。新实物使用自己的 manifest 和 replay，公开 verify 的摘要绑定本次归档。
