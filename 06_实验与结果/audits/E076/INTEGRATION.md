# E076　完整场重定位的接入验收

[登记](REGISTRATION.md) · [协议](../../protocols/E076_完整场重定位.md) · [原记录](../../records/E076/README.md) · [C081](../../claims/C081.json)

## 接入前

未改动的 `f154b8c7` 入口实测 `reproduce E076` 退出 1，未创建目标。旧分组检查要求非空 evaluation；本项只有 development。按 `457d8ee3` 核对材料，沿用原计分器。

特别保留两种对照。协议描述“原场”与主臂的共同已答，摘要中 `left_vs_base` 为原场口径，`left_vs_keep` 是同期重启口径。两者分母同为 458,836，改动超过 0.1 mm 的计数分别 44,123 和 44,120，不能把两数混称。回放用 keep 核对“至少一个”，原场口径这一布尔值也为真。移动核比例另有判断，不因读出有变化就通过。不改作者门槛。

## 接入后

`2cd1db32` 沿用 E073 末场依赖，E075 不参与选臂。核对 E076 的 40 项输入、2 项输出和 C081 的 65 处取值、类型及路径。经 [archive76.py](../../../05_算法代码/ellipsoid_gs/archive76.py) 复制 2,154 行原表并结合公开预测锁与 R378 预检回执重建摘要。两份输出与归档逐字节一致。`verified` 仅为记录可回放，未把技术通过计为科学通过。

- **作用门失败。** 实际移动 105/13,580 颗核，1% 门至少需 136 颗。虽然相对原场和同期重启都有超过 0.1 mm 的左眼变化，仍不满足两个条件的合取。若以后两个参照在“有无改动”上异判，须先由协议与评分作者处理，接入端不得自行换参照。
- **几何未过联合门。** 相对同期 keep，第 0 步细点和横四完整均损下降 0.069141 和 0.001594 mm，主域上升 0.010197 mm。第 30 步细点、横四反升 0.257879 和 0.090545 mm。两条主臂轨迹、两时点、六对手共 24 次比较均未通过，六项存续判断均否。plane 末期相对 keep 单独通过，不能转作 volume 的结果。image 复现初始干预，不主张体信息独有收益。
- **不能删未答。** 正覆盖时八臂两期在五个主要支持上全答。半覆盖诊断中，volume 末期全地形 99,156 点有 3,076 点未答；条件均值 146.616 mm，缺答罚满后封顶均损 173.089 mm，完整均值无定义。诊断不能替代主判。

公开表可核分带、方向、支持、损益、判据与重复漂移，动作和共用起点的部分事实来自既有回执。不能仅凭汇总复原训练、逐核数值、逐像素参考或同一干预在别处的结果。两项开发试验不提供新的独立场景证据。

## 复核命令

从仓库根用 PowerShell 7 和指向 conda.exe 的 `CONDA_EXE`。输出必须是新的普通本机目录。`report` 检查 C079 至 C081 等已登记主张。两份接入单测分别检查 [E074](../E074/test_registration.py) 和 [E075、E076](test_registration76.py)。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$py = @('run','--no-capture-output','-n','py312','python','-B','-X','utf8')
foreach ($id in 'E075','E076','E074') {
    & $env:CONDA_EXE @py tools/lunar.py reproduce $id --out "local/replay-$id"
    if ($LASTEXITCODE) { throw $id }
}
& $env:CONDA_EXE @py tools/lunar.py report
if ($LASTEXITCODE) { throw 'report' }
& $env:CONDA_EXE @py tools/lunar.py check --light
if ($LASTEXITCODE) { throw 'light' }
foreach ($test in 'audits/E074/test_registration.py','audits/E076/test_registration76.py','reviews/R372/test75.py','reviews/R376/test376.py','reviews/R378/test378.py') {
    & $env:CONDA_EXE @py -I -W error "06_实验与结果/$test" -v
    if ($LASTEXITCODE) { throw $test }
}
```

本次三项公开回放的六份文件逐字节相同，报告通过；轻量检查 157 项及 29 个子检验通过。既有接入 6 项和新增 7 项通过。R372、R376、R378 分别通过 4、3、8 项人工测试。清单删源、主张缺失或删项、协议及输出字节变化、已有目录、受保护路径、无输出参数、直接 run 均遭拒绝。负例在测试进程和临时输出中完成，未改冻结材料。
