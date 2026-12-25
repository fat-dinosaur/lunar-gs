# 复算与数据字典

[原方案](plan.md)写于第一次数值运行前。[补充边界方案](edge_plan.md)在初步结果后提出。两者分开判读。仅在本目录保存代码和汇总，不写缓存、参数、数据集或主仓记录。

## 依赖和执行

PowerShell 7、已激活的 conda `py312`，从本目录运行。`$repo` 应指向含指定版本 `05_算法代码/src/lunargs` 的仓库根目录。合并后可用下列写法，独立工作树则先把 `$repo` 设为主仓根目录。未激活环境时按项目约定通过 conda 的 `run -n py312` 执行各命令。均用 CPU 单线程，顺序执行，不使用优化模式禁用断言。

```powershell
$repo = (Resolve-Path -LiteralPath '../..').Path
python -B experiment.py --repo $repo
python -B edge.py --repo $repo
python -B verify.py --repo $repo
python -B plot.py
```

- [experiment.py](experiment.py) 读取源码前检查 LF 规范化 SHA-256 和导入位置。参数在脚本顶部，固定开发配置来自 `06_实验与结果/protocols/E001.json` 的开发部分。仅生成纹理 3、9 的无噪声真坑和解析平面，不读取已训练结果或正式划分。与 E001 的正式流程、噪声和统计口径相分离。实际版本、线程和逐项最大差值见 [checks.json](checks.json)。
- 主仓 `scene.py` 的 `Patch.make`、`ground`、`regions`、`measure`、`render`、`image_stack` 定义地形、亮度、成像与坑深。独立前向先在局部正交投影下求交，按纹理和地表坡度着色，再积分、模糊。自生成的中心灰度取独立正下视图，截断至 [0.02,0.98] 再转为 logit。自生成与独立输入共享由独立输入初始化的固定背景，故 self 中的背景带有辅助信息。切换生成器会同时改变成像和初始灰度。不同开发编号也会改变亚格点坑心位置。
- 主仓 `splat.py` 提供 `_Options`、`_strips`、`_initialize` 和 `_render`。本目录按 `_fit` 顺序重建训练循环并记录梯度。默认高度、灰度 logit、不透明度 logit 学习率 0.08、0.08、0.02，初始不透明度 logit 为 0.85。每步先逐视角逐块累积全图 MSE 梯度，再加相邻差分项和可选配对项。冻结块仍求导，更新前将对应梯度设为空。无反向求导穿过排序。`stock` 用原微扰初始化，独立纹理 3 额外调用原 `fit_scene` 做逐元素一致性测试。
- [edge.py](edge.py) 只覆盖渲染残差的取值，复用其余优化过程。[verify.py](verify.py) 检查解析坡道、左右换序、单像元闭式导数与中央差分、并列反例、表格完整性、冻结与零正则、首步重算、累计量、掩膜有效性以及检查点替换。[plot.py](plot.py) 仅读步表累计 β 并输出 SVG，检查 XML 和坐标范围。所有脚本以本目录为输出位置，重复运行会更新对应文件。

## 表中每行代表什么

- [results.csv](results.csv) 的键是 `kind,seed,arm`，`seed` 是开发纹理编号，解析平面留空。初末形态系数为 `beta0,beta`。`ref_m,center_m,mean_m` 分别为真值、中心高度、正下视归一化均值图的有符号坑深。`mean50_m` 限正下视累计不透明度 ≥0.5，缘底任一区有效比例不足 0.75 则缺失。`coverage,rim_valid,floor_valid` 为该阈值下内窗、环带、底区的有效比例。`mae_m,bias_m,sd_m` 取内窗中心高程误差的平均绝对值、均值、总体标准差。`rmse0,rmse` 取全部视图和像素的灰度 RMSE，量纲为 [0,1] 灰度单位。末三列是分块一阶预计影像降损量之和。
- [steps.csv](steps.csv) 增加 1 至 100 的 `step`。`mse,reg,pair_mse` 依次为步前渲染 MSE、加权平滑损失、配对 MSE。非配对组也算最后一项作观察，梯度和更新不含它。`dir_img,dir_reg,dir_pair` 是三个实际参与项的负高度梯度投影，未参与项记零。后两者通过累积梯度相减记录，有浮点舍入。`dbeta,drim_m,dfloor_m` 为本步真实变化，后两项是区域均值增量。`work_z,work_g,work_a` 为对渲染 MSE 的一阶预计降损量，`work_reg,work_pair` 为对平滑和附加项的一阶预计降损量。正号表示预计下降。平面没有形态方向及缘底指标。
- [probes.csv](probes.csv) 为 flat、plant 在指定步的单块替换。`base` 为步前影像 MSE，`drop_z,drop_g,drop_a,drop_all` 为精确重渲染的单块和全块降损，`interaction` 为后者减前三项。重渲染用原始 float32，聚合平方差用 float64，步表按原训练顺序用 float32 归约。
- [edges.csv](edges.csv) 的 `edge_fraction0,edge_fraction` 为全图平方残差中两列边界所占的初末份额，`inside_rmse0,inside_rmse` 取其余 62 列，`full_rmse` 是末次全图 RMSE。`init_only` 只比较自生成的初始分布。其余字段同终值表。
- CSV 保留八位有效数字，缺失字段留空。首次导出遇到区域覆盖不足的 NaN 而中断，修正为空值，增加覆盖率和误差分解后按原方案重跑。该改动不改训练、掩膜或判据。
