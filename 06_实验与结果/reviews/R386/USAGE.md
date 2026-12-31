# 复跑和接入

## 一次调用

由调用方将 `05_算法代码/ellipsoid_gs` 放在本次进程的导入路径。仅下游另行取得对应输入权限后才可用于其它照片。R386 本身只有人工数据。下例取校正后两幅灰度数组和同一左相机坐标下的**现有场**。无需真深度、评价范围、旧核身份提示或监督。`Rig` 长度参数和 XYZ、三轴均用 m，主点、焦距和搜索界用 px。右相机只有向右的正平移，两个像素坐标系共享内参，中心索引从 0 开始。

```python
import numpy as np
from pathlib import Path
import field
import insert78

def add_to_scene(left, right, camera, old, destination, limits_px,
                 *, valid=None, background=.2, step=None, first_id=None):
    modified, audit = insert78.insert(
        camera, np.stack([left, right]), old, bounds=limits_px, budget=8,
        bg=background, valid=valid, method='guard',
        step=step, first_id=first_id)
    with Path(destination).open('xb') as f:
        np.savez(f, **modified)
    disk = field.read(destination)
    for k in field.KEYS:
        assert disk[k].dtype == modified[k].dtype
        assert disk[k].tobytes() == modified[k].tobytes()
    prediction = insert78.cache.render(camera, disk, bg=background)
    return disk, prediction, audit
```

- 传入 `camera=field.Rig(width,height,fx,fy,cx,cy,base)`，`old=field.read(path)`。要求非空且旧场浮点数组是 float32 或 float64，形状遵循 [field.py](../../../05_算法代码/ellipsoid_gs/field.py)。左右图均为 H×W，数值在 [0,1]，须与场训练使用同一种亮度变换。底色必须显式核准。传 `valid` 时仅允许物理相机有效性，形状 (2,H,W)，不得传评价域。人工样例全幅有效。表面残差大的像素也会保留。真实旧场若在非恒底色或不同的截停机制下训练，须先检查原模型与本重画的偏差。
- `bounds=(dmin,dmax)` 给定相机共同范围，正视差为 uL−uR，最大值小于图宽。离散间隔 0.5 px。例中 (48,88)，大场代理 (48,396)。只搜索 9×9 原片支撑不越界的视差。无效信息不参与收益，NCC 的采样点必须均有效。`budget` 限制尝试锚数，默认 12，例中显式 8。`max_events` 默认 20,000,000 个旧层像素事件，超限抛 MemoryError，不静默丢尾。`insert78.compare` 让多个对手共享候选与索引。生产默认主臂 guard，程序中的 ncc 是无保护臂，附加等保护版本只在 [contrast.py](contrast.py)。
- 原有行逐字节保留。新增八字段为 xyz、scale、quat、alpha、gray、id、parent、born。四元数是主动局部到左相机 wxyz，三轴为标准差。追加顺序按提名收益，id 比所有旧核大，parent 恒为 −1。默认 step 和 first_id 取现存最大值加一。若剪枝过，必须从完整训练历史传入下一步和未用身份。`audit['decisions']` 仅 reason 为 birth 的条目写回，order 是从 0 开始的新增行号，support 是每眼椭圆像素数。可用 `insert78.one.project(camera,disk)` 重建全部二维中心与协方差。四组门数值见 alone 与 final，未通过时保留决策原因。
- 输出可经 [训练器](../../../05_算法代码/ellipsoid_gs/train_core.py) 的 Model 所需字段接入。原 [train.py](../../../05_算法代码/ellipsoid_gs/train.py) 的外部初值入口会重置谱系。需要保留原身份和出生步时由后续集成保留八字段，另处理新增优化器状态。还须复核训练器视差限制、尺度限幅和光栅阈值。这里没有运行训练或验证训练后输出。

## 稀疏成本

设两图像素总数 P、旧核数 N、旧有效事件数 E、候选包围框像素访问总数 A。缓存不随候选数增长。单次构建做一次排序、三次旧足迹遍历。持久索引的字节数约为 $24(E+1)+16P+8N$。每个事件用一个 int64 键、两个 float64，另存整图底色合成和总透射。按 48 颗候选分批向量查询，二分查找代价约为 $O(A\log(E+1))$，边框填充也计在 A 内。接受集合的并集按需局部重建，最坏随锚数二次增长。候选不是整图密集深度体。

[实测代理](proxy.json) 为 13,600 个随机三轴旧核，2×385×1281，8 个锚，16,728 个候选。有效事件 2,677,413，持久索引 76.44 MiB，进程峰值 190.24 MiB。建索引含锚提取 2.43 s，候选与拟合 2.26 s，选择及装配 0.002 s。从调用到返回 4.70 s，含另存、重读和重画 5.36 s。8 颗写入不作正确率。峰值计整个代理进程，时间不含构造输入，单次观测不作性能保证。

同尺寸若逐旧层存整图 P、T、B 三个 float64 通道，**估算**约 300 GiB。默认事件上限的持久数组约 473 MiB，不是进程峰值承诺。13,600 颗平均双眼累计超过约 1470 事件/核就会触线。E073 的照片、场、实际足迹和运行时间均未读取或测量。建议后续先核覆盖、底色和事件数，再以 8 个锚作资源探测。超限应另做留完整轨迹的分块，不能把宽核裁成窄核。暂不建议直接批量增密。

## 仅重放人工清单

仓库根目录 PowerShell 7，`$py` 指向项目约定的 conda 可执行文件。下列环境仅限当前进程。复跑器在 R386 内创建临时目录，顺序调用同一 py312 解释器，核对锁和数值表后清理本次临时文件。默认重放盲测，加 `--post` 同时重放事后对照。单次代理单独测，不要求机器时钟和峰值内存一致。

```powershell
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$r='06_实验与结果/reviews/R386'
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/replay.py" --post
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/proxy.py"
```

若要保留人工场，以下三步使用三个不存在的目录，均放在获准的本地临时空间。预测进程只读 inputs 下的样例，评分进程先核对锁才读 truth。单独验证生成器和代码版本会计算对应源码摘要。样例号仅组织文件，不传给算法。

```powershell
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/blind/make.py" $data
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/predict.py" "$data/inputs" $output
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/audit.py" $data $output $reports
```

输出子目录内 `guard.npz` 可直接用 `field.read`，`trace.npz` 的 raw 是 UTF-8 JSON 的 uint8 数组，禁止 pickle。只有指纹和轻表进库。封存按字节比较依赖相同代码行尾、依赖版本、浮点与 NPZ 封装环境，跨平台变化须单列调查。
