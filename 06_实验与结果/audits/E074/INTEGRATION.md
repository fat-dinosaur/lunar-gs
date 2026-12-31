# E074　统一接入验收记录

[预先登记](REGISTRATION.md) · [原实验](../../records/E074/README.md) · [C079](../../claims/C079.json)

## 接入前

基线 `9d098cc6` 的 `reproduce E074` 实测退出 1，报缺少非空 evaluation 分组。E074 已冻结为单一开发样本，不能添加虚构的保留组。接入现成的 development 路由，继续执行原来的协议、文件指纹、行数和路径检查。

静态检查还发现两处完整性边界。通用检查只逐项查已列输入，未绑定清单本身；主张回归只遍历在场的 JSON。若省去输入条目或整份主张，就会少查。仅对本次已验收版本固定 [manifest](../../records/E074/manifest.json) 与 C079 原字节指纹，再让同一回归逻辑逐条校验 18 项。以后修订这两份材料须显式复验。此措施防止当前登记与冻结材料悄然分离，不独立认证录入前的科学数据。

## 验收结果

`4a8eefbc` 在 [统一入口](../../../tools/lunar.py) 登记 E074 为 observation、仅 development。按现有实验索引惯例归 00，直接依赖 E073。`PROJECT.yaml` 的 verified 表示记录可复核。**科学判据仍为 fail**，47 项中 23 项失败，三项旧解保护均未满足，参考误差硬界仍未知。

- `reproduce E074` 复核 38 项公开输入和 2 项输出散列。原 [archive74.py](../../../05_算法代码/ellipsoid_gs/archive74.py) 按原样复制 [1,118 行分项表](../../records/E074/trials.csv)，从表重建 [summary.json](../../records/E074/summary.json)。两份结果和封存件逐字节相同。统一入口维持原有数值及行序检查，并核对这两个新文件的 SHA-256。`report` 输出 E074 与 C079，18 项声明按路径逐一回归，附加测试还核对了类型与精确值。
- 公开表可核分带与六方向的计数、封顶均损加权关系、缺答及失败计数、裁片拆分计数、配对贡献加法和门槛。field 在 570,604 个起伏模板上的封顶均损 218.448 mm，高于 zero 的 216.304 mm、photo 的 217.029 mm。相对取消条件厚度重权仅降低 0.113 mm，原细横四封顶与主域未截断均损分别升高 0.027、0.051 mm。
- 与裁片原双目相比，416,283 个共同已答模板贡献 −57.860 mm，154,321 个新增已答模板贡献 +115.249 mm，净额 +57.389 mm。两项均以全部模板归一。只看净额会漏掉共同已答处的退化。这是从已存统计核对贡献关系，未重新判定逐点可答性。
- 本项只核公开指纹与表内关系。原有校验器对绑定的公开标注文件只核散列，不解读标签。无法由表恢复模板地址、逐像元误差、匹配峰值和回退过程，也不能独立重做原场读出、扫描配准或估计参考误差。封存预测与密集计分分别见 [R364](../../reviews/R364/README.md)、[R365](../../reviews/R365/README.md)。无新训练、主动观测或跨场泛化证据。

## 复算命令

在仓库根目录用 PowerShell 7，`CONDA_EXE` 指向 conda.exe。`local/check74` 须尚不存在。换目录复核时使用新的普通子目录。

```powershell
$py = @('run','--no-capture-output','-n','py312','python','-B','-X','utf8')
& $env:CONDA_EXE @py tools/lunar.py reproduce E074 --out local/check74
& $env:CONDA_EXE @py tools/lunar.py check --light
& $env:CONDA_EXE @py tools/lunar.py report
& $env:CONDA_EXE @py -I -W error '06_实验与结果/audits/E074/test_registration.py' -v
foreach ($f in 'R357/test_lift74.py','R358/test74.py','R359/test359.py','R364/test74.py','R365/test365.py') {
    & $env:CONDA_EXE @py -W error "06_实验与结果/reviews/$f"
    if ($LASTEXITCODE) { throw $f }
}
```

本次 CPU 轻量检查通过 157 项及 29 个子检验。[接入单测](test_registration.py) 6 项通过。禁止直接 run、缺少输出、已有目录、向外跳转或写保护目录均被拒绝。清单删项、C079 缺失或改判、协议、源码、预测清单或记录字节偏离，以及回放后文件尾新增空行均被拒绝。负例通过进程内替身及临时输出验证，未改原件。R357、R359、R365 的 13、18、3 项合成测试均通过。R364 核过 450 个合成采样位置，R358 程序正常完成并仍报告人工斜面 `tilt_gain=false`。
