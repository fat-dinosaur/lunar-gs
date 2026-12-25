# E008 人工五例解封

本目录仅对应双右相机的五组软件测试。真实输入限于相机标签、轨道与姿态内核、公开站点几何表。场景地形、反射率、成像扰动和偏行均为合成量。未调用预测或评分程序，未读取真实影像像元、激光记录、地形产品或其他留出集。

## 身份和次序

1. `d245cbc` 固定[抽样规则](../lunokhod_sim/recipes.py)和[计划](../lunokhod_sim/plan.json)，`af901c4` 固定[生成器](../lunokhod_sim/simulate.py)。按[源码清单](../lunokhod_sim_seal/sources.json)逐项核对 15 份依赖的 LF 文本。第一阶段早于本次参数公开，[该阶段清单](../lunokhod_sim_seal/manifest.json)在 `3f6176c` 记录了模型冻结来源、交接顺序和每例的预承诺摘要。
2. 总控登记预测承诺 `616d6b3b959896c5aea408d733e3472735322b69` 后授权第二阶段。预测文件的摘要来自总控回执，见[解封记录](release.json)。此处未打开预测文件。
3. [seed.hex](seed.hex) 是仅供这次合成实验使用的公开伪随机种子。用 `bytes.fromhex` 取原始 32 字节，再求 SHA-256。逐例种子摘要的输入是这 32 字节与规范 JSON 数组 `[交接序号, 场景整数种子]` 拼接的字节。[cases.json](cases.json) 是按交接顺序重新抽出的完整参数。规范化沿用 Python 的 `json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8")`。五例序列和逐例参数摘要均与两阶段承诺相同。
4. 初次生成保存的五份 `checks.json` 按顺序收录在 [quality.json](quality.json)。质量报告的数值随此次解封公开，第一阶段预承诺了两类 NPZ 文件的完整字节。交接目录分开，`images/{1..5}/image.npz` 与 `truth/{1..5}/truth.npz` 各仅五份文件。影像、真值及副本均用原件字节计算 SHA-256。

## 生成检查

|交接序号|站点标识|人工中心高度 m|第二景偏行 px|最小边距 px|最大径向残差 m|抽检最大往返差 px|
|---|---|---:|---:|---:|---:|---:|
|1|8850-80789-3|−352.269867|−5.0044|117.383|2.0473e−9|6.9544e−5|
|2|1028-13906-2|−3295.909805|+2.8921|117.751|2.7001e−8|6.9529e−5|
|3|6243-13438-3|+1187.974906|0|120.505|4.2775e−8|6.9465e−5|
|4|2593-81035-3|+2028.586427|−8.8254|114.019|2.2920e−6|6.9439e−5|
|5|7460-80855-3|−1427.542887|+9.5581|111.933|2.7433e−9|6.9521e−5|

每例 2 × 400 × 5000 条科学像元射线，检查连续曲面求交残差。每景每 8 行抽 3 条射线，五例共 1500 条检查反投影。五例共 83205 个真值格心都投影在双景有效区内，边距含偏行，取至最近科学区或条带边缘的像素距离。五例均通过原有的 10⁻⁵ m 径向残差、0.002 px 抽检往返误差与正边距条件。行偏定义为第二景观测行减无偏投影行。真值格网 129 × 129，间距 1.5 m，列东行南，参考球半径 1737400 m。详见[接口与物理假设](../lunokhod_sim/README.md)。

这五组均共用相同双右相机和投影实现。所列检查衡量同一模型的数值自洽和离散格点视域。它们不检验真实测量偏差、匹配准确性、影像可见性或算法泛化。解封后应当视为公开合成基准。

## 复现

从项目根目录执行。第一步用 Python 3.12 标准库就能复核两次承诺、参数、源文件和静态报告，无需下载或访问本地实验输出。

```powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$check = '04_月球数据/lunokhod_sim_release/verify.py'
$sim = '04_月球数据/lunokhod_sim/simulate.py'
& $conda run --no-capture-output -n py312 python -B $check
& $conda run --no-capture-output -n py312 python -B '04_月球数据/lunokhod_sim_release/selftest.py'
```

[自测](selftest.py) 仅复制上述源码依赖和公开摘要到本地临时目录，独立还原种子。替换种子、反转参数顺序、错配真值摘要时，即使同步重写后发的文件摘要，三次检查均被早期承诺拦截。

完整重放还需要 [ES04 相机依赖](../lunokhod_orbit/README.md)。按 [inputs.csv](../lunokhod_orbit/inputs.csv) 的 URL、字节数及 SHA-256 准备 solution 为 both、grail 或 v02 的记录。pool 为 orbit 的 10 个公共内核放在 `local/orbit/`，pool 为 local 的 3 个内核及双景 XML / 标签放在 `local/lunokhod_orbit/`。两个 .lbl 只取所列 .IMG 的 HTTP 206 字节 0–5063，须与 XML 的图像起始偏移 5064 相符。无需任何像元。运行时会核对每个文件。独立工作树可仅在下方两条生成器命令末尾加 `--shared` 和公共内核所在的仓库根路径。数值版本见 [release.json](release.json)。

```powershell
& $conda run --no-capture-output -n py312 python -B $check --decode
if ($LASTEXITCODE -ne 0) { throw '身份检查失败' }
$seed = 'local/lunokhod_sim/public.seed'
if (-not (Test-Path -LiteralPath 'local/lunokhod_sim/test')) {
    & $conda run --no-capture-output -n py312 python -B $sim --released $seed
    if ($LASTEXITCODE -ne 0) { throw '生成失败' }
}
& $conda run --no-capture-output -n py312 python -B $sim --released $seed --verify
if ($LASTEXITCODE -ne 0) { throw '重放失败' }
& $conda run --no-capture-output -n py312 python -B $check --arrays
```

`--verify` 会重新渲染两景、重新求投影边距、逐数组核验键名、类型、形状、数据字节，并逐字比较初次诊断。本机五例重放全部通过。`--arrays` 另核对十个 NPZ 的文件身份、条带掩膜、I/F 统计、站点和真值元数据。若还保留两份独立交接目录，可追加 `--handoff`。跨平台浮点计算、依赖版本和压缩容器差异都可能改变文件摘要，脚本对偏差报错，不自动改写身份。
