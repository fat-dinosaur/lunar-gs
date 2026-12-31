# R403 · 只读交接

[预测总锁](predictions.json) SHA-256 `bc5ed7d485be5f9e89c89b4ca971ffd1d8ab7cd91e49f50301a11efc0bf78afa`。其中 ready 对应 [初态锁](ready.json) `ef03c11e48a471c1dfee34cd6330e00ba102fdb0a32ed36041cc35d812a160fe`。本机 R403 目录按两份清单封存，files 中相对键每件独立 SHA-256，不含总锁自身。R401、R384 输入不改。只读核验成功不构成进一步授权。

## 三种左眼答案

固定左核心大小 384×512，数组顺序 [行,列]。在原生灰度带取 [34:418,1184:1696]，带内行加 768 得全图行。整数中心，左右焦距 4161.221 px，基线 0.176252 m，主点横坐标差 209.059 px。D=fB/Z，原生 d=D−209.059。世界即左相机系，向右、下、前。右侧文件保留完整原生视口。

1. 上游直接 z 和 D 读各初始角色 direct.npz，拒答 NaN。source=−2 指旧答，−1 未答，0 至 7 签收，8 回退，9 直接对照。两眼固定域和旧答格取 native.npz 的 loss 和 old。peaks.npz 是原冻结照片峰，第一峰为末维第 0 项。所有初始和末态均可追溯其来源。
2. 每个物理场的实际核中心按 id 放回出生格，行列为 divmod(id,512)。读 xyz[:,2] 得米制中心轴深；同时保留当前中心投影和 D。即使出生格的编号没变，投影也可能移出该格。缺核留 NaN。不要把中心值当作固定射线读数。
3. 固定格读真实设备渲染的 z，未答为 0，结合 alpha>1e−6 判定。不要对它取倒数后冒充层内平均视差，也不要用 CPU 近似帧替代。最小读取示例在 [delivery.py](delivery.py)，不调用训练或参考程序。

~~~python
from delivery import Archive
p = Archive(root)
a = p.left("group")
b = p.left("mix", block=0)
# source_z、center_z、render_z 分别为来源答案、随根中心与固定格读出。
# center_uvD 取带内原生坐标和修正视差。source_code 是 R401 的逐槽来源。
~~~

## 本机布局

- 根目录 camera.json、native.npz、peaks.npz 按上游完整指纹复制。每个初始角色保有直接表与 seed.npz 物理场。初始角色为 old、row、classic、free、photo、open、plane、group、pin、no_anchor、strict。old 和 strict 非稠密，不能用紧凑行号代替槽位。row 为 R401 逐行线性。
- 每个角色 initial.npz、initial_params.npz、initial_left.npz 和 initial_right.npz 是实际设备第 0 步、原生重启包和两眼重读。seed 和 initial 不应替代彼此。八字段含 xyz、scale（三正标准差，米）、quat（主动 wxyz）、alpha、gray、id、parent、born。born=0 是 O，born=1 是 H，根 parent=−1。
- b0 和 b1 子目录下按方法名读取相应 final 文件组，字段与 initial 同名规则。基础 group、classic、row、pin、free、photo 使用各自的初态。freeze、gray、mean、double、mix 共用 group 的起点。complete.json 给出实际重启散列和执行成本。每个训练输出 196,608 核，保持原始行序。左右帧中 mass 是按眼训练域积分的逐核颜色导数，radius 为设备半径。
- states.npy 为 [61,196608,12] 单精度轨迹，列依次为 p=(u,v,D)、q 四元数、s 三对数轴、a 透明度 logit、c 灰度 logit。建议只读内存映射。history.npz 的 step 为 1…60，diagnostics 每行前两列为更新前的左右固定域 MSE，随后五块梯度范数和 D 梯度范数，再按左右眼各列均值项、二阶矩项、负值数、最小带符号量，未计算项填零。adam.npz 存末次各块一二阶矩和步数。
- [metrics.json](metrics.json) 为无标签诊断，只压缩了 JSON 空白。initial 与 end 的 eyes 按左右顺序，O 及 H 按各自固定范围，old 比旧稀疏场，initial 比本方法自己起点。domains 分左眼 O/H、近远、固定 group 签收及回退；edges 的 OO、OH、HH 只用固定格对。变动与丢答并列。照片首峰不等于真实对应。

## 复核

PowerShell 7，用现有 conda py312。前两条 Python 命令分别查公开汇总与本机 33 组交接。后端复核请使用原程序版本及已有 [E012 光栅器](../../../05_算法代码/official_probe/README.md)，仅设置当前进程。下例直接读已封结果，调用 inspect 不覆写已有 audit.json，设备复核单进程。root 为本机 R403 根，verifiedGpu 和 objects 为既有核验运行库和扩展父目录。

~~~powershell
conda activate py312
$r = '06_实验与结果/reviews/R403'
$c = '05_算法代码/ellipsoid_gs'
python -B "$r/sanity.py"
python -B "$r/delivery.py" "$root"
$env:PYTHONPATH = $verifiedGpu
$env:LUNAR_DGR = $objects
$env:OMP_NUM_THREADS = $env:OMP_THREAD_LIMIT = $env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:MKL_NUM_THREADS = $env:VECLIB_MAXIMUM_THREADS = '1'
$env:CUDA_CACHE_DISABLE = $env:PYTHONNOUSERSITE = '1'
$env:NVIDIA_TF32_OVERRIDE = '0'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:CUDA_MODULE_LOADING = 'LAZY'
python -B -c "import sys;sys.path.insert(0,sys.argv[1]);import refine82_check as q;print(q.inspect(q.Path(sys.argv[2]))['seal'])" "$c" "$root"
~~~

原运行顺序为人工反例与 60 步检查、协议和代码提交、ready、提交初态和顺序、train、提交整批预测、独立进程检查、无标签诊断和交接复核。每个生成入口只适用于新目录。没有重跑上游或更新既有锁。两名反方做独立 CPU 合成或静态验收设计；实际全量重读是作者用独立进程和同一个受检设备后端执行，未获得第三方几何判断。
