# 三维高斯椭球训练器

此目录是算法研发的独立入口。训练场在校正左相机坐标系内，x 向右、y 向下、z 向前，长度以米计。重复照片不能用作独立验证。本次输入是 [NASA Ames POLAR](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/) 地面 T11 的 A_30 双目。完整训练基线的[上游程序](https://github.com/graphdeco-inria/gaussian-splatting)与这里的自研优化器分别验收。上游许可适用于对应代码及依赖，本仓库不附带其源文件和可执行文件。

## 怎样训练

核心见 [field.py](field.py) 和 [train_core.py](train_core.py)。前者负责从立体候选生成带旋转的正定协方差、读写校验和二分。后者在训练中用 (u,v,d) 确定一个三维中心。令主点为 (cx,cy)，焦距为 fx,fy，基线为 B，则 Z=fx B/d，X=Z(u−cx)/fx，Y=Z(v−cy)/fy。u、v 和 d 均可调整。尺度是以米计的三个正标准差。主动旋转 R 从局部变换到相机，协方差 R diag(s²) Rᵀ。alpha 是中心不透明度，gray 是拟合平方根灰度的单通道外观，没有校准反射率含义。

`train.py` 整图匹配后取共同裁区，在左图去掉左侧 368 列、右图去掉右侧 368 列的训练损失。计算全部椭球对两张照片的贡献，反向传播更新位置、姿态、尺度、外观与不透明度。Adam 各组学习率依次为 .035、.006、.018、.035、.04。第 40、80 次更新后以不透明度乘可见步数加一的因子排序，剪去最小 2%，另取 12% 二分。子中心各移半个父标准差，该轴缩为 √0.75 倍，子不透明度为 1−√(1−父不透明度)。等权三维分布保二阶矩。仅在两子完全重合时中心透射能还原，真实位移后不守恒。幸存者保留 Adam 动量，新生者矩置零，共享参数组步数。参见 [E062](../../06_实验与结果/records/E062/) 和 [E063](../../06_实验与结果/records/E063/)。

## 本机复算

py312。轻量复算只需小表，不调 GPU。CPU 自测需 NumPy、SciPy、PyTorch。完整复算另需 OpenCV、与 [E012](../official_probe/) 对应的本地构建和匹配的 PyTorch、CUDA 设备。将 LUNAR_DGR 指向含已核扩展目录的父级。上游包在首次 GPU 使用前核哈希，旧机位或其他堆栈需另建环境记录。先按 [E042](../../06_实验与结果/records/E042/) 获得有权使用的照片、标定和扫描。在 PowerShell 7 中令 $polar 指向含 run、eval 的 T11 目录。训练只传校正观测包与允许的初场。

```powershell
$src = '05_算法代码/ellipsoid_gs'
$inputA = Join-Path $polar 'run/inputs/A_30.npz'
conda run -n py312 python -B -X utf8 "$src/smoke.py"
conda run -n py312 python -B -X utf8 "$src/train.py" $inputA local/e62/run
conda run -n py312 python -B -X utf8 "$src/starts.py" paired $inputA local/e63/starts
foreach ($arm in 'solid','sheet','both_solid','both_sheet') {
  conda run -n py312 python -B -X utf8 "$src/train.py" $inputA "local/e63/run/$arm" --init "local/e63/starts/$arm.npz" --arm adaptive
}
conda run -n py312 python -B -X utf8 "$src/starts.py" seal local/e63/starts local/e63/run
```

各自训练写入全新目录。NPZ 场存储 xyz、scale、quat（wxyz）、alpha、gray、id、parent、born。另存各阶段双目重载渲染 image、alpha（累积覆盖）、z（黑底合成后除以覆盖，低于等于 10⁻⁶ 记 0，未测到）。change 文件登记剪掉的 ID 和分裂关系。相机在 settings.json。stats.json 记录每步损失抽样、训练时点与干预事件。时间、设备、浮点原子加和与同深排序都可能改变散列。场可继续用于推断，未保存 Adam 断点，重新训练需从输入开始。

```powershell
conda run -n py312 python -B -X utf8 tools/lunar.py reproduce E062 --out local/check62
conda run -n py312 python -B -X utf8 tools/lunar.py reproduce E063 --out local/check63
```

原封存档可用 `archive62.py score POLAR RUN NEW_JSON` 和 `archive62.py archive RUN JSON NEW_DIR` 完整核算，E063 同理。重新训练的新场另行登记，不得覆盖原封存。其评分用 [R333](../../06_实验与结果/reviews/R333/) 和新预测清单。小表复算只验证分母、覆盖、谱系与判据，无法代替重新训练和独立扫描。


## E064 训练约束

在上述已核对的训练环境中，`verify64.py` 运行几何条件矩、梯度及遮挡数值小例。执行 `train64.py A30_INPUT NEW_RUN` 一次计算八臂。评分与归档命令同上，脚本换成 `archive64.py`。公开小表用 `tools/lunar.py reproduce E064 --out local/check64`。

## E065 厚度与双目补丁

训练和评分沿用 E064 次序，入口换为 `verify65.py`、`train65.py`、`archive65.py`。在封存后执行 `diagnose65.py RUN POLAR NEW_JSON` 才按扫描参考划分门值和核形状。梯度来自训练时记录。公开重放命令 `tools/lunar.py reproduce E065 --out local/check65`，不重算二级诊断。

## E066 路径和置信度

与 E063 复用同一训练流程。用 `starts66.py paired A30_INPUT NEW_STARTS` 代替 `starts.py`。八个独立训练进程各用 `train.py A30_INPUT NEW_RUN/ARM --init NEW_STARTS/ARM.npz --arm adaptive`。ARM 依次为 paths、local、both_paths、both_local、geo_paths、geo_local、alpha_paths、alpha_local。封存用 `starts66.py seal NEW_STARTS NEW_RUN`，核对原始起点散列。公开重放入口 `tools/lunar.py reproduce E066 --out local/check66`。

## E068 从梯度到实际位移

按 E065 环境用 `verify68.py` 验证内点、残留与小张量。训练 `train68.py A30_INPUT NEW_RUN`，评分归档 `archive68.py`。九组步长摘要在各自 stats.json 的 updates，几何投影与裁剪前取样。公开重放 `tools/lunar.py reproduce E068 --out local/check68`。

## E067 同一第 60 步状态分支

[R348](../../06_实验与结果/reviews/R348/) 中的 `train67.py A30_INPUT NEW_RUN` 在第 60 步保存参数与优化器，派生七个分支。用本目录 `archive67.py` 评分及复核。公开重放命令 `tools/lunar.py reproduce E067 --out local/check67`。

## E069 对每条射线的合成输出施加约束

运行 `verify69.py` 校验门和梯度，然后 `train69.py A30_INPUT NEW_RUN`。本机生成的训练权重、支持和原始观测只在本机留存。封存后 `archive69.py` 按 R333 评分。公开重放 `tools/lunar.py reproduce E069 --out local/check69`。

## E070 三站两灯独立重训

`train70.py POLAR/run/inputs NEW_RUN` 逐对产生 D、G、U 及 F，核对全部文件指纹封存后，`archive70.py archive POLAR NEW_RUN NEW_PUBLIC` 才能读入扫描。公开 CPU 重放 `tools/lunar.py reproduce E070 --out local/check70`。保留 B 站空分母。

## E071 体核匹配与早期传播

按 R350 与 R352 生成六份初场。执行 `starts71.py paired R350_DIR R352_DIR NEW_STARTS`，核对初场指纹。逐个调用 `train.py A30_INPUT NEW_RUN/NAME --init NEW_STARTS/NAME.npz --arm adaptive`，再用 `starts71.py seal NEW_STARTS NEW_RUN`。按 R333 评分三十个视图后由 `archive71.py` 复核。公开重放 `tools/lunar.py reproduce E071 --out local/check71`。

## E072 只干预观测项

先运行 `verify72.py`。再以 `train72.py A30_INPUT NEW_RUN` 生成 D、G、P、M、R 和图上对照，核对 [E072 的预测清单与响应](../../06_实验与结果/records/E072/)后，使用 `archive72.py score POLAR NEW_RUN NEW_SCORES` 和 `archive72.py archive NEW_RUN NEW_SCORES NEW_PUBLIC`。公开重放 `tools/lunar.py reproduce E072 --out local/check72`。响应针对抽中的高权重位置。

## E073 由双目照片重新确定二级椭球中心

先执行 [R354](../../06_实验与结果/reviews/R354/) 的初场生成与指纹核验，再按 [E073](../../06_实验与结果/records/E073/) 的三臂命令运行。三种训练使用同一后端，重锁的核包含新估计的亚像素视差。使用 `check73.py POLAR NEW_RUN` 逐带复算。公开表格复核 `tools/lunar.py reproduce E073 --out local/check73`。

## E074 固定双目下的冻结场配对

在仓库根用 py312 运行 `python tools/lunar.py reproduce E074 --out local/check74`，输出目录须全新。统一入口核验开发记录与 [C079](../../06_实验与结果/claims/C079.json) 指纹，再由 [archive74.py](archive74.py) 从公开分项表重建摘要与门槛。复算保留[联合判据失败](../../06_实验与结果/records/E074/)，不重训 E073 终场。逐像素重匹配和参考计分另需经授权的密集材料，见[验收边界](../../06_实验与结果/audits/E074/INTEGRATION.md)。

## E075 与 E076 的公开回放

在仓库根的 py312 环境中运行，两个输出目录都须全新。统一入口先核各自的清单与主张，再调用原归档程序。两项均为同一开发双目上的固定照片检验，回放不训练、不读原图或扫描。

- `python tools/lunar.py reproduce E075 --out local/check75` 由 [archive75.py](archive75.py) 从公开表重建换槽预报、默认几何比较与端点诊断。[同像场配对判读](../../06_实验与结果/audits/E075/INTEGRATION.md)
- `python tools/lunar.py reproduce E076 --out local/check76` 由 [archive76.py](archive76.py) 结合公开预测锁与 R378 预检回执，复核第 0、30 步和重复漂移。[完整场重定位判读](../../06_实验与结果/audits/E076/INTEGRATION.md)

## E077 重复漂移与 E078 中止

在仓库根的 py312 环境执行 `python tools/lunar.py reproduce E077 --out local/check77`，目标目录须全新。[archive77.py](archive77.py) 由公开分表和回执重建主表与判定，核对每块的两份 keep 和逐指标漂移，不重新训练。[E077 验收](../../06_实验与结果/audits/E077/INTEGRATION.md)

[E078](../../06_实验与结果/audits/E078/INTEGRATION.md) 在选锚前触发旧核事件上限。仅用 `python tools/lunar.py report` 核查技术中止。统一入口拒绝该编号的 run 与 reproduce。

[E079](../../06_实验与结果/audits/E079/INTEGRATION.md) 完成八臂选择，在第四臂 `joint` 的独立重读中止。用 `python tools/lunar.py report` 或 `python tools/lunar.py check --light` 核验原选择与失败收据。三个已重读角色不能接入训练，禁止第 0 步和评分。

## E080 从照片提出新椭球、重载与独立计分

在仓库根的 py312 环境执行 `python tools/lunar.py reproduce E080 --out local/check80`，只写全新目录。[archive80.py](archive80.py) 从 E080 自己的候选锁、预测锁和公开分表复算开发汇总，无需照片或重训。新增核已参与双眼合成，主臂未通过双 keep、同保护 ncc 和重复波动的共同要求。E078、E079 继续阻断。[回放边界和反例](../../06_实验与结果/audits/E080/INTEGRATION.md)
