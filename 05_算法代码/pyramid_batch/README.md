# 分层高斯法的 GPU 多场景实现

[批量求解器](../src/lunargs/pyramid_batch.py)与[冻结的 CPU 实现](../src/lunargs/pyramid.py)共享相机、扫描初值、优化目标、参数和天底提取定义。仅用 E001 开发纹理 3、9 和解析平面检查。未查看盲测数据、盲测统计或拟合缓存。下面的误差衡量执行方式的一致性，不代表真实月面精度。

## 00 接入

从工作树根目录执行。输入是 NumPy 或 CPU Tensor 浮点灰度 `[B,V,H,W]`，所有成员的角度顺序、格距、尺寸与配置相同。按这些条件分组即可。图像在 CPU 端传入，内部只将当前小批量传入 GPU。

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("05_算法代码/src").resolve()))
from lunargs.pyramid_batch import fit_scene_batch

result = fit_scene_batch(
    np.stack(stacks), angles_deg, gsd_m,
    steps=100, seed=11, device="cuda", max_batch=8,
    noise_sd=0.015, detector_sigma_px=0.65, chunk_rows=32,
)
first = {k: v[0] for k, v in result.items()}
```

- 另有同签名别名 `fit_scene`。两者都要求四维输入。指定 `device="cpu"` 会逐景调用冻结函数，申请 CUDA 失败时不会静默改用 CPU。
- `seed=0` 为默认值。传标量时每景重新使用同一个种子，传长度 B 的整数序列时逐景使用。各自的随机扰动、正则权重和 Adam 状态相互独立。选项复用冻结的 `_Options`，无新增候选参数。沿用分层法默认 `smooth_weight=0.0004`。只新增执行选项 `max_batch`，控制内部拆批上限，输出顺序不变。
- 返回 NumPy float32。原视角重渲染 `fitted` 为 [B,V,H,W]。扫描初值 `init_m`、冻结中心后的天底期望 `init_mean_m`、优化后中心 `centers_m`、最终天底期望 `mean_m` 及总吸收率 `opacity` 均为 [B,H,W]。局部高程单位 m，吸收率无量纲。
- 时间和算子显存取决于可用显存、视图数和高程层数。当前对每小批限制 B×V 通常不超过 32，单景超过 32 个视角时仅尝试 B=1。另按几何大小、驱动和系统空闲量估算上限。在 Windows 上用 `nvidia-smi` 再核对物理空闲量，保留 2 GiB 及额外余量，预算最多 4 GiB。空间不足会拆批或在拟合前报错。该估算针对本机小块，不能对外部进程的突然占用作保证。

## 保持可比的实现选择

1. 平面扫描及其灰度初值仍逐景执行冻结 CPU 的 SciPy 计算。相机三角函数、卷积核、随机初值同样在 CPU 生成。核心 GPU 工作为多视图投影、分层透射、灰度拟合、几何优化和读出。未缓存先前拟合。
2. 把场景维并入张量，保持每景的条带边界和上下文。按单景像素数归一化后累加各景损失，避免批次大小改变 Adam 看到的梯度量级。每景每条带独立确定最近层起点，只补齐远端空层。垂直卷积核对称，其伴随使用同一卷积。
3. 列间距 K 若满足 $K\cos a - 2z_{\max}|\sin a| > 5$，则任意合法高度下这两列的五像元足迹互不重叠。按源列对 K 取余分配累加位置，先写不同槽位，再固定顺序归约。重叠点不争写同一有效槽位。所有越界项写零到被丢弃的槽位。这样避免浮点原子累加顺序漂移，代价是额外临时显存。
4. 粗网格双三次插值在 CPU 生成一维基函数，GPU 分轴运算。关闭混合精度、cuDNN TF32 和算法自动测速。10 步及以上复用单次拟合内的 CUDA Graph，捕获与尺度无关的反传部分。预热和捕获不更新参数，灰度预热阶段舍弃高程梯度。每个小批结束后释放空闲的 PyTorch 缓存块。CUDA 上下文随运行进程退出释放。
5. 标量 CPU、不同 PyTorch 构建与 CUDA 的求和次序和浮点运算存在差异。高程迭代中若点跨越离散足迹或深度层边界，局部差异可能放大。重复性、逐像元等价、科学结论一致性需分别检查。

## 计时范围与数据

2026-12-26 本机运行。Windows 11、i9-13900H、RTX 4060 Laptop GPU 8188 MiB，驱动 576.28，Python 3.12.13，NumPy 1.26.4，SciPy 1.17.1，CPU 算子最多 3 线程。三个独立进程分别使用 py312 原生 PyTorch 2.2.2 CPU、隔离 PyTorch 2.5.1+cu124 CPU、同一隔离版本 CUDA。旧 CPU 文件的 SHA-256 为 `10417c4bdef20cf0a44861f0ce3fccafd15b64aa68751106e9ea1b7fd7a44e91`。

- [基准脚本](benchmark.py)通过原开发脚本按路径读取主仓 `scene.py` 和 `E001.json`，在本工作树生成模拟影像。24 景全为 64×64、0.5 m/格。双视角 ±16° 为 4、8、16 m 直径，±4°、四视角及八视角仅用 8 m。每组每直径均有纹理 3、9 的 P 起伏和 M 同貌平地。E001 噪声标准差 0.015，加噪种子为 1000 + 纹理编号，拟合种子 11、100 步、32 行分条，其他参数同冻结分层法。
- 附加解析输入为 32×48、−18°/7°/21°，三个延伸到图外的有纹理平面，局部高程 −0.6、0、+0.4 m。由投影反解横坐标后直接代入光滑纹理函数，未加噪。求解器仍使用原探测器核，存在成像模型差异。
- 冷启动统计每个独立进程内的首次拟合，包含首次优化器或 CUDA 初始化，不含 Python 启动、包导入和模拟造数。暖运行是同进程后续调用。计时包含平面扫描、GPU 显存检查、双向数据传输、CUDA Graph 构建、训练及读出，GPU 同步后停表。CPU 逐景串行，GPU 按组并行。总时长取 4 组首次暖运行之和，不含额外复跑或解析平面。运行顺序固定，受系统负载和笔记本功耗影响，不能直接外推到其他机器。

### 速度

[计时明细](timings.csv)中 `cap` 为请求上限，`chunks` 为实际 GPU 分块。时间单位为秒，加速比相对原 CPU。

| 输入 | 场景数 | 2.2.2 CPU | 2.5.1 CPU | GPU | 加速比 | 实际分块 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 首次 ±16° | 1 | 3.025 | 3.288 | 2.255 | 1.34× | 1 |
| 暖 ±16° | 12 | 20.313 | 28.514 | 3.681 | 5.52× | 12 |
| 暖 ±4° | 4 | 6.762 | 10.971 | 1.210 | 5.59× | 4 |
| 暖四视角 | 4 | 9.339 | 14.320 | 2.531 | 3.69× | 4 |
| 暖八视角 | 4 | 14.382 | 15.636 | 4.786 | 3.01× | 3+1 |
| 开发景暖运行合计 | 24 | 50.796 | 69.441 | 12.208 | **4.16×** | 按角度分组 |

解析三平面另外从新进程计时。原 CPU 冷 3.008 s、两次暖 2.034 / 1.841 s，隔离 CPU 冷 3.565 s、暖 3.209 / 2.747 s，GPU 冷 1.995 s、暖 0.761 / 0.639 s。每次六项输出与各自此前的结果一致。

**批量建议。** 12 景 ±16° 固定工作量下，GPU 批量上限 1、2、4、6、8、12 分别用时 7.76、5.96、4.29、4.01、3.83、3.68 s。只看同一 GPU，整批相对逐景为 2.11×。双视角有 8–12 景时可一起传，四视角先用 4，八视角先用 2–3。八视角上限 4 实际拆为 3+1，耗时 4.79 s，上限 2 用时 4.89 s。当前证据不能断言更大批次一定更快。

### 精度和重复性

[逐景对照](cases.csv)及[汇总校验](summary.json)由[比较脚本](compare.py)生成。原生 CPU 的 24 景最终高程逐阵列校验均匹配上次开发表。每组各端输入逐字节一致。GPU 17 项冷暖、复跑和改变分块的比较中六项输出均逐元素相等。另在[解析自测](../tests/test_pyramid_batch.py)检查了每景不同种子、乱序、余批、分支冻结、前向和梯度。

以下为各端**差异的绝对最大值**。数组比较覆盖 24 景和 3 张平面的全部像元。评价统一去掉边缘 8 格，并对高程采用不透明度 ≥0.5 的共同掩膜。坑深和假起伏只在 24 个模拟场景上按原 `Patch.measure` 计算。格网 RMSE 与偏差行比较两个后端各自相对同一开发参考面的评分。三套比较均未发生有效掩膜翻转。

| 指标 | 原 CPU 与 GPU | 隔离 CPU 与 GPU | 两版 CPU |
| --- | ---: | ---: | ---: |
| 扫描初值 `init_m` / m | 0 | 0 | 0 |
| 初始天底 `init_mean_m` / m | 8.34e−7 | 7.15e−7 | 4.77e−7 |
| 最终中心 `centers_m` / m | 0.03109 | 0.03033 | 0.01203 |
| 最终天底 `mean_m` / m | 0.02356 | 0.02302 | 0.00778 |
| `opacity` | 1.19e−7 | 1.19e−7 | 1.19e−7 |
| `fitted` 灰度 | 0.002854 | 0.001968 | 0.002299 |
| 天底坑深或假起伏 / m | 0.006489 | 0.006319 | 0.000610 |
| 格网 RMSE / m | 0.000184 | 0.000175 | 0.000042 |
| 平均高程偏差 / m | 0.000199 | 0.000182 | 0.000034 |
| 训练影像 RMSE | 1.74e−6 | 1.00e−6 | 1.51e−6 |

- 原 CPU 与 GPU 的最终天底高程全图平均绝对差为 0.0000594 m。最大差约 23.56 mm，位于 ±16°、纹理 3、16 m 的 P 景内部。此组 12 景坑深或假起伏最大差为 0.467 mm，全部 24 景最坏差为 ±4°、纹理 9、8 m 的 M 景的 6.489 mm。平均差值不能作为像元级误差上界。
- 解析三平面的 GPU 内区平均高程为 −0.6010、+0.0014、+0.3985 m，与原 CPU 的格网 RMSE 差异最大约 0.071 mm。它们检查符号、尺度和数值行为，未覆盖遮挡、不稳定相机或大地形。
- **替换边界。** 适合固定版本的同批模拟筛查，不能视为旧 CPU 的逐位复现。涉及毫米级方法差异、单点剖面、符号翻转、阈值附近判定、历史发表数字或已锁定 CPU 协议，应保留原 CPU 复核。若 00 计划切换后端，应在看盲测前声明容差与复核规则，同组候选和对照统一后端，记录设备、库版本和拆批。这里没有按开发差异反推合格阈值，也没有验证盲测等价性。

### 显存与复跑

PyTorch 计数器测得峰值分配 **79.58 MiB**，峰值预留 **320 MiB**，不含完整驱动上下文或其他应用。Windows 的驱动预算与物理空闲量有差异。首轮 `nvidia-smi` 文件缓冲未正常刷新，备用监视在其中一段取得 113 个样本，最低空闲 3259 MiB。为补齐检查，在[独立复跑](replay.py)中从首次创建 CUDA 上下文之前到最后一次拟合之后逐次读取系统空闲量。四组各运行两遍，六个输出的哈希均与首轮一致。共 86 个[带时间戳的读数](replay.json)，最低空闲 **3234 MiB**，高于 2 GiB 要求。离散采样不能证明两个读数间的瞬时最小值。独立复跑得到相同的分配和预留峰值。

## 复算

在工作树根目录启动新的 PowerShell 7 进程，使用现有 py312。原生 CPU 命令应在未注入 GPU 路径时运行。以下 GPU 设置仅作用于当前进程及子进程。脚本会写入本目录被忽略的 `outputs/`。各模式只新建目录，已有同名运行时请另存原始运行再复算。已提交的轻量表不被脚本覆盖。若已合入主仓，从主仓根目录使用相同入口。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$base = '05_算法代码/pyramid_batch'
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '3'
$env:NUMEXPR_NUM_THREADS = '3'
& $conda run -n py312 python -B "$base/benchmark.py" native
& $conda run -n py312 python -B "$base/compare.py" native

$runtime = 'local/runtime/verified-gpu'
if (-not (Test-Path -LiteralPath $runtime)) { $runtime = '../../../local/runtime/verified-gpu' }
$oldPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path -LiteralPath $runtime).Path
    & $conda run -n py312 python -B -m unittest discover -s '05_算法代码/tests' -p 'test_pyramid_batch.py' -v
    & $conda run -n py312 python -B "$base/benchmark.py" isolated
    & $conda run -n py312 python -B "$base/benchmark.py" gpu
    & $conda run -n py312 python -B "$base/compare.py" isolated
    & $conda run -n py312 python -B "$base/compare.py" gpu
    & $conda run -n py312 python -B "$base/compare.py"
    & $conda run -n py312 python -B "$base/replay.py"
} finally {
    $env:PYTHONPATH = $oldPath
}
```

[五项自测](../tests/test_pyramid_batch.py)全部通过。没有 CUDA 时 GPU 两项跳过。完整复算需要已有的隔离运行库及 `nvidia-smi`。三组主运行分别在 `outputs/native`、`outputs/isolated`、`outputs/gpu` 保存本次开发数组和计时记录。比较端只读取这些新生成的本地开发文件。汇总和逐例表位于 `outputs/`。独立显存复跑记录位于 `outputs/gpu/replay.json`。
