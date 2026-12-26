# E020 EIMMARTA 双右影像的隔离打包

本目录给总控提供[白名单](whitelist.json)、[发放与核验程序](prediction_stage.py)、[历史查询](history.py)和[读带接口](sensor.py)。[接口约定](INTERFACE.md)列出冻结字段、人工准入条件和影像契约。开发只使用已提交的公开材料和人工替身，尚未核准真实资产、签发实景作业或运行正式预测。

## 总控核对公开清单

在完整集成仓库根以 PowerShell 7 执行。`$conda` 指向已有的 conda 可执行文件。`inventory` 不探查原件目录，也不签发任何文件。

```powershell
if (-not $conda) { $conda = $env:CONDA_EXE }
if (-not $conda) { $conda = Read-Host '输入本机 conda 可执行文件路径' }
$stage = '05_算法代码/eimmart_stage'
& $conda run -n py312 --no-capture-output python -B -X utf8 "$stage/prediction_stage.py" inventory
```

完整集成基线为 `3c144ab` 加本次交付。`prediction` 应有 **79 项**，`missing` 应为空。73 项固定依赖覆盖 `eimmart_pair/sources.json` 的 23 项计算依赖和 `camera_sources.json` 的 10 项相机依赖，另有本目录五项运行文件及总控的 `E020.json`。文件按原始字节核对，保持 UTF-8 和 LF。缺项时禁止使用 `present_sha256` 拼接冻结清单。已登记文件摘要不符时程序直接报错。

| 输入 | 数量 | 公开依据 |
|---|---:|---|
| 两景完整右相机 CDR | 2 | [products.json](../../04_月球数据/eimmart_images/products.json) |
| 两景 XML 与 PDS3 首记录 | 4 | 上表与 [inputs.csv](../../04_月球数据/eimmart_orbit/inputs.csv) 交叉核验 |
| GRAIL、平台 v02、相机头 v07 及公共核 | 12 | `122d5a8` 的 [runtime.py](../../04_月球数据/eimmart_orbit/runtime.py) 主解 |
| SpiceyPy 8.4.0 与随包 CSPICE | 10 | 沿用 [E014 白名单](../jackson_stage/whitelist.json) 的包文件摘要 |

28 项输入规范摘要 `sha(encode(inputs(ROOT)))` 为 `45d1c55b4983410cea2ba8bce99c9a930f1bd85b17338c327a9fd63c9b88da17`。用公开承诺计算，未访问对应原件。只带主解 16 项姿轨与标签文件，排除 `regular, v01, v06` 三份对照。跨日两景共用 `e020_v02.bc`。只复制登记的资产，不整目录复制或另带临时姿态段。

## 由总控单独签发

1. 按[冻结接口](INTERFACE.md)核准完整源码版本和已独立签收的人工汇总，生成 `06_实验与结果/protocols/E020_sources.json`，在包外保留原始文件 SHA-256。`gate.summary` 可指向 `06_实验与结果/replication/E020_phantoms/report/summary.json` 或 `local/external/E020/report/summary.json` 等专用位置。人工合同须为 `E020.double-right.synthetic.1`，六法主域至少四例合格且危险首峰为零。十法扩展仅核一致性。打包程序不打开逐例材料，不复算人工评分，也不代替外部授权。
2. 在有完整历史对象的发放仓库根调用下列命令。`$freezeSha` 为上述独立保存的摘要。三个目录参数均为本机绝对路径，分别直接包含两件 IMG、16 项主解文件及 `spiceypy` 包内文件。省略 `--spice` 时只用发放树的 `local/pkg/Lib/site-packages/spiceypy`。全程离线、单线程、禁写字节码。

```powershell
& $conda run -n py312 --no-capture-output python -B -X utf8 "$stage/prediction_stage.py" stage $freezeSha --images $images --orbit $orbit --spice $spice
```

3. 冻结、人工汇总和 Git 历史均通过方可访问指定原件。按白名单独占新建 `local/external/E020/image_run`，逐文件复制并回读核对，最后写 `job.json` 并打印其 SHA-256。不得复用目录、链接或覆盖中断现场。未得到有效作业摘要时停止。人工汇总、签发文件、分数、测高资料、Git 库和源目录绝对路径均不随作业发放。
4. 在副本根另按[影像接入命令](../eimmart_image/README.md)运行。先核作业摘要与来源，首次导入 `sensor` 时配置仅本进程有效的只读历史查询，再核验环境并逐项比对 28 份资产摘要，之后才映射影像。`predict_track.py` 调用 `sensor.main_pair`，包括仅续核已完成窗的进程也检查 CSPICE 核池 `0→12→0`。`out` 只接受 `001` 至 `364` 各窗约定文件和 `sealed` 清单。撤去大文件后允许只核源码和封存。副本不提供操作系统隔离，保管方须控制目录写权限、外部摘要和离线环境。

## 复算与边界

```powershell
& $conda run -n py312 --no-capture-output python -B -X utf8 -m unittest discover -v -s $stage -p 'test_*.py'
& $conda run -n py312 --no-capture-output python -B -X utf8 "$stage/check_interfaces.py"
```

- [人工测试](test_stage.py)与[传感器测试](test_sensor.py)共 19 项通过，涵盖门槛、摘要与路径篡改、跨日主解、核池异常、四行伪影像的只读映射、原生行列与有效值边界。另复跑影像组 14 项人工回归，全部通过。
- [隔离联测](check_interfaces.py)先用 Git 核对预案、父子关系和 13 条历史对象记录。在本目录临时副本中保留公开源码并改用人工输入、人工门禁与临时摘要，禁用 Git 回退与联网。实际导入 `750645c` 的绑定、`122d5a8` 的相机代码与 `b0e0102` 的读窗器，核对 364 窗、13 轨、883 帧、3,374 斑、5,648 条同帧边、8,179 条跨帧边。验证 12 个核占位文件的选取、两条人工条带的起行和摘要，拒绝三条未登记的历史查询。
- 本轮三个独立 py312 测试进程的峰值工作集均低于 150 MB。未读取实拍像元、真实标签或轨姿文件，未加载真实 SpiceyPy，未开启物理相机、运行正式五例、求解或评分。实际标定字段、核池和实景资源占用仍须保管方在授权阶段核实。
