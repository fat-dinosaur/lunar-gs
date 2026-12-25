# 复算与独立核查

[方案](plan.md)、[锁定摘要](lock.json)、求解、执行、解析测试和统计脚本由本地提交 `040fb94` 在完整试验前固定。运行清单采用 LF 规范化 SHA-256。地形生成器是项目 `05_算法代码/src/lunargs/terrain.py` 的固定版本。主仓通过 `--repo` 指定，仅以文件加载该生成器，不导入主线训练、评分或结果目录。传统模型只读导入[前一轮的反查类](../fair_ablation/control.py)。本目录重新实现扫描、增益、引导权重、二阶正则、动量预条件与分层成像。没有从历史记录载入高度或暖启动。

实测时两个 conda 进程同时启动，其中一个在环境激活阶段打印了一条 OpenCL 临时文件缺失提示。两进程均通过版本、摘要及线程检查，各自返回退出码 0 并生成 512 行。全程 CPU 求解，没有请求 OpenCL、CUDA 或修改共享配置。按下列命令顺序执行即可避免并发激活。

## 使用

在本专题工作树根目录，PowerShell 7、已激活的 conda `py312`。如果已合入包含同一生成器的仓库，把 `$repo` 改为当前仓库根或省略生成器参数。依赖版本见 `lock.json`。以下命令顺序执行即可，只需一个 CPU 计算线程。实测以两个单线程进程分别计算两个母地形，输出文件独立。不要在两个进程中同时跑同一母地形。

```powershell
$repo = (Resolve-Path -LiteralPath '../../..').Path
Set-Location -LiteralPath '02_高斯泼溅学习/factorial'
python -B tests.py
python -B experiment.py 3 --repo $repo
python -B experiment.py 9 --repo $repo
python -B analysis.py
python -B plot.py
python -B check_inputs.py --repo $repo
```

- `tests.py` 只跑解析检查，不生成地形。`--lock` 仅在初始锁定时使用，已有锁定文件不能覆盖。
- `experiment.py` 只接受 3 或 9。每格完成后保存，续跑会按已有完整行组跳过已完成格。随库表格已完整，直接运行相应指令不会重新训练。要从头复算，请在独立副本中仅带源文件、锁、方案及固定依赖，不带 `cells3.csv`、`cells9.csv` 等结果。中途异常会记下条件与异常类别。若出现截断行，应保留异常副本，在空输出副本重新计算。
- `analysis.py` 每次从逐格记录复核输入与初始化摘要、覆盖、负控、条件顺序和所有主判据，输出效应和判定。`plot.py` 只从第 100 步的反查减泼溅效应绘图，图不参与锁定判据。运行统计和绘图会刷新对应派生文件。若需核对提交的原始证据，先按 `result.json` 检查 CSV 摘要。
- [check_inputs.py](check_inputs.py) 是观察到 Q 路径为零后的补充检查，固定所有条件，重建 48 份观测，只计算校正前后的梯度功率、空间权重变化和摘要。输出见 [inputs.csv](inputs.csv)。未改动锁定判据。初次统计的 `result.json` 记录主试验六份 CSV 的摘要，补充表于统计后生成。若在已有补充表的目录重算，统计脚本会将当前全部 CSV 的摘要写入 `result.json`。
- 单测覆盖原始扫描初态不变、增益三路径的首步重算、关闭高度数据梯度后真实渲染对几何无反馈、锚零梯度、常高影像差、分层成像有限差分、平面和混合差。通过只证明被测条件下的实现性质。其他依赖或硬件下的浮点顺序可能改变末态，不宣称与既有 GPU 或 CPU 末态逐位相同。

## 数据字典

- [cells3.csv](cells3.csv)、[cells9.csv](cells9.csv) 为 `8×32×2` 行的母地形记录。`angle` 是对称视角幅值，`diameter_m` 是生成坑径，`changed` 标记第二视图是否变光。`inputs` 是三个输入世界的影像摘要，`starts` 汇总三个世界的高度和辐射初值摘要，`heights` 汇总同一臂在 P、M、F 内窗的中心高程。只留摘要和测量，不留模型。`renderer` 取 `gs`、`pull`、`none`，其中 `none` 表示切断影像对高度的梯度。T、A、H、W、Q 的定义见[机制推导](mechanism.md)。`rms` 仅列在 gs 行，表示相同开关下三世界内窗高程相对 pull 的合并均方根差。`coverage` 为所有臂及检查点的共同内窗覆盖，`rim`、`floor` 为共同缘带和底区覆盖，`own_X` 为本臂对应世界的内窗有限率。
- 每个世界 X 的 `truth_X`、`pred_X` 为真值与预测的缘带中位高程减底区中位高程，保留正负。`mae_X` 是同域高程绝对误差均值，不做垂向对齐。所有高程、误差、RMS 及其差以米为单位。
- [arms.csv](arms.csv) 对每个母地形、步数和臂的八个条件等权平均。P、M、F 列是各世界高差误差的绝对值。L 为配对误差，J 为三世界平均绝对高差误差，paint 为 M 与 F 的偏差之差的绝对值。MAE 为三世界等权平均高程 MAE。B 为相消量。先在每格取绝对值，再汇总。
- [effects.csv](effects.csv) 中 `main_*` 为主矩阵，`gain_*` 为增益矩阵。单字母是平均关减开，R 为 pull 减 gs。`RxA` 等为开另一因子后相对关时的改善之差。`_gs`、`_pull` 后缀为固定渲染器的条件效应。`R_T1A0H1` 等固定主矩阵其余三因子。`whole_gain` 为三路全关减全开，`shapley` 为逐路径的顺序平均分摊。`cut_minus` 为负控减成像。`default_angle` 和 `default_changed` 用默认点按角度或照明分层。`L_wins`、`J_wins` 是行内先按其余因子求平均后差值严格为正的格数，分层行分母 4，其余行分母 8。交互行正值表示交互方向，不能直接当作方法获胜。
- [default.csv](default.csv) 完整保留默认开关下每格 pull 减 gs 的差。[gate.csv](gate.csv) 分别记录每个母地形和步数的 RMS 计数、默认点 L 改善格数、边际与默认点各自的误差条件以及联合判据。[result.json](result.json) 只在 100 步作最终判断。结果检查可从标量表重算判据，无法从摘要反演逐像素 MAE 或 RMS。
