# 单步接口与复算

[实现](../../../05_算法代码/ellipsoid_gs/propose78.py) · [人工发生器](artificial.py) · [分离预测和计分](run.py) · [单元检查](test78.py) · [独立重载](verify.py)

## 接口

将 `05_算法代码/ellipsoid_gs` 放入本次进程的 Python 模块路径。用 `field.Rig` 给出图像宽高、焦距、主点和正水平基线，长度单位 m。`images` 是 (2,H,W) 左右同域标定灰度，范围 [0,1]，没有自动曝光校正。`state` 是先前已有的场，不是实物真场。`edit` 在内存中返回新场、决定和候选。示例仅用人工对象。运行位置与数据边界由调用方负责。

```python
import numpy as np
import field
import propose78 as p

def one_step(camera, images, state, destination, old_id=None):
    updated, decision, candidates = p.edit(
        camera, images, state, replace_id=old_id, background=.2,
        bounds=(48., 80.), method='guard', eps=.01)
    if decision.action in ('birth', 'replace'):
        with destination.open('xb') as f:
            np.savez(f, **updated)
        result = field.read(destination)
        for key in field.KEYS:
            np.testing.assert_array_equal(result[key], updated[key])
    return updated, decision, candidates.anchor
```

- 未指定 old_id 表示在现有场上尝试出生。指定的是 id，不是行号。动作 keep 或 reject 时所有字段原样返回，决策中的候选参数只是审计信息。不能拿拒绝时的 index 写入场。需要空起点时传八个相应零长数组。未生核时不会得到可由原训练器读取的非空场。
- xyz、scale、quat、alpha、gray 分别为 N×3、N×3、N×4、N、N，浮点场使用 float32，主动局部到左相机四元数 wxyz。id、parent、born 为有符号整数。替换移走原核，新 id 为本步输入最大 id 加一，parent 指向原 id。出生 parent 为 −1。默认 born 按原最大出生步加一，实际训练接续须传单调的 step，跨剪枝时另维护全局 id 分配与历史。与旧场保持同一单位。内存中的状态可作为原训练器外部初值。其 `--init` 会重置谱系，保留历史须由集成者按场状态接入。未运行 GPU 或原训练器。透明度、灰度等于端点时训练器的 logit 限幅会改变量值，屏幕截停也会改变读数。
- `propose` 计算照片多峰、联合矩和逐候选层位。`screen` 给出消去物方细节后的判别输入。`decide` 的逻辑不接收相机、答案、真场或样本名。`screen_twin` 则把投影和遮挡顺序交给 `paired_planes`，另以二维行列式和透射重建相同接口。`writeback` 只应用本次决定。替换请求由调用方指定，程序不自动确认哪颗旧核错误。
- 单核动作默认使用绝对视差格，部署不要求达到此处合成尺寸，但要求公共搜索带和完整 9×9 支撑存在。候选成本约为核数与候选数之和乘双眼像素数，使用完整画布缓存。不适合直接放进大场。每条深度匹配以偶行 4,352 点训练，另有奇行 4,096 点检验。独立判据要额外做逐眼对手拟合，原始相关只取偶行的 45 点。各方法共用候选机会，不主张等算力、等时或同样多验证查询。local4 无待替换核时等于 joint。真实图不存在已知背景和误差包络的保证。

## 人工复算

首轮 `96c3f760` 登记路线，`9a687094` 锁场景和判据，`77ad6341` 固定实现和独立核验，`84614990` 提交无标签[动作包指纹](lock.json)，`0e08c71e` 提交评分。`50b863ca` 另登记事后检查。两名子 Agent 分别独立编写[朴素逐层渲染器](independent/naive.py)和[一维凸求解器](independent/oracle.py)，第三名子 Agent 提出 12 px 同像配对。计算均单线程，无实拍。

从仓库根运行，`$py` 指向约定 conda。`$run` 和 `$tables` 分别为本机全新人工场目录与轻表输出目录。只复验时使用最后一行，它在任务目录的临时目录生成并清理本次人工数组，不改已存档文件。

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$r='06_实验与结果/reviews/R377'
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/test78.py"
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/run.py" predict $run
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/run.py" score $run $tables
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/verify.py" $run
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/verify.py" --replay
```

首轮的 225 个 NPZ 仅留本机，包含 28 个输入、196 个输出和 1 个动作索引。每例从 00 编号，05 为 reorder。`guard.npz` 是完整八字段，`before.npz` 是对应旧场。可用 `field.read` 加载。动作包为 UTF-8 JSON 的 uint8 数组，禁止对象反序列化。跨平台线代库和压缩包字节不保证一致。另有 `run.py all NEW_TABLE` 仅留轻表。

## 核验范围

四组单元检查通过。覆盖范围包括数值对照、同深排序、保持双眼足迹的正定扰动、阈值错配和奇行扰动不改提名。独立数值对照包含 29 组，每组穷举 8,385 点并检查一阶条件。首批全部 5,460 个候选分别以非零固定外观显式插入并逐层重渲，最大亮度差 2.23×10⁻¹⁶ 以内，另按独立一维求解器核偶行 SSE，最大差 3.42×10⁻¹³ 以内。196 个输出重读后最小协方差特征值大于 4.43×10⁻⁵ m²，预测公式与独立重画最大差小于 2.23×10⁻¹⁶。复跑的动作索引、全部输出场散列和三份结果文件一致。

事后测试中，.16 的白核与 .15 的弱核最大亮度差仅 .00799999。joint 生核，guard 因仍有三个不可排除的对手拒绝。此测试验证了独立分支，不贡献 28 例统计。主表 alpha 和 gray 是提名的量，不能把已拒绝的参数当成最终参数。selected_ok 评几何提名，不要求最终写入。success 才按重读结果计。无原核的拒绝保留空值，不以零误差填入。
