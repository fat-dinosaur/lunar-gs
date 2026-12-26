# E021 离线运行与复验

接口及字段按 [INTERFACE21.md](INTERFACE21.md) 的事前版本 `ee83729`。总控负责独立保存承诺、提供已授权的 SEED、分隔进程和挂载目录、执行评分。下面只演示开发命令。

## 复算入口

从本工作树根运行以下命令。自测只在本目录下建立可清理的临时子目录，不使用 HOME，不需要实测数据和正式承诺文件。

```powershell
$py312 = 'D:\conda\miniconda3\Scripts\conda.exe'
$rep = '06_实验与结果/replication/E021'
& $py312 run --no-capture-output -n py312 python -I -B "$rep/test21.py"
```

另需持久开发批时，总控使用下列顺序。实际隔离时将 `$work` 替换为隔离区内被授权的同一份 work 根路径。调度端必须从外部已核准记录取得 job pin，执行前检查可信代码副本。每一条命令都检查返回码，命令失败时不能发布下游记录。

```powershell
$line = & $py312 run --no-capture-output -n py312 python -I -B "$rep/custody21.py" dev devA 1
if ($LASTEXITCODE -ne 0) { throw '开发输入失败' }
$bound = $line | ConvertFrom-Json
$work = 'local/04_训练输出/E021/devA/work'
foreach ($id in 0,1) {
    & $py312 run --no-capture-output -n py312 python -I -B "$work/code/predict21.py" $bound.job_pin predict $id 2
    if ($LASTEXITCODE -ne 0) { throw "分片失败 $id" }
}
$seal = & $py312 run --no-capture-output -n py312 python -I -B "$work/code/predict21.py" $bound.job_pin seal
if ($LASTEXITCODE -ne 0) { throw '封盘失败' }
```

`verified_rows(HOME/"devA",input_pin,seal,True)` 的两个散列取自 `$bound.input_pin` 和 `$seal`。每个分片负责按匿名 ID 递增切片后的一组窗。并行时每个编号只能有一个写者，全部成功退出后再运行 seal。只有封盘前能续跑，按同一 job 和分片参数重启。已有完整记录重验后跳过，`.part` 必须逐字节匹配新结果前缀才续写。若封盘文件本身中断，重跑 seal。建批是一次性操作，不能用重启覆盖旧批。

## 信任边界

- `custody21.py` 只在控制端。正式 freeze 覆盖 12 个公开预测文件、控制入口、4 个保管/生成源文件、总控的 score21.py 和 E021_实施.md，以及 Python、NumPy、SciPy、threadpoolctl 版本、系统及架构。正式输入恰为 32×432 请求。开发锁排除尚待总控提供的后两项，不能代替正式登记。代码不抽种，commit 只读取总控已提供的精确 32 字节。正式的 freeze、commitment、input、prediction、reveal 五个 JSON 各自固化后再进下一阶段。文件内容比较不能证明对外公布时间或 Git 提交顺序，须由总控保留时间和版本证据。
- `work` 是唯一需要交给预测侧的目录，初始包含匿名二进制、无真值代码、job.json。不能挂载父目录、保管树、SEED、另窗记录源或评分代码。控制端保留完整 work 副本，或将已核对的 output 和 prediction.json 归回同一输入树。已复制脚本本身在运行前需可信，运行中再核对代码、清单和请求摘要。`-I -B` 排除用户 site、PYTHONPATH 与字节码写入。调度进程可见匿名整批及分片号，调用同一解释器的独立求解进程，传入最小环境与标准流管道。
- 求解进程启动参数仅有 `_window`，预加载固定数学库后禁用 Python 文件读取、目录枚举、进程派发和网络。每次只收一条 152 或 280 字节观测的小端原始字节的十六进制文本，求解函数只接收只读 y、z、eps。逐窗删除管道消息，固定数学模块保留核表和几何缓存。没有逐窗重启解释器。可信源码与进程审计不能对抗任意本机恶意代码、原生扩展或进程外访问，操作系统级隔离由运行方提供。
- 求解时每窗只运行一次 A.comparisons 和一次 B.certify 默认主法。调度端重算 A 并调用独立 B.proof.verify。续跑、seal、正式 publish 和评分入口按原始输入复验。正式 reveal 对已发布封盘再逐项核对摘要和保管树。单窗文件不含 ID、时间、真值或分片编号，按 `output/00001.json` 等路径索引，重复观测必须得到相同字节。区间冲突、模型不符、证据缺失、额外文件均停止，不自行修补或删窗。
- 证明重验验证已保存的 B 切分和结果，不要求证书唯一，也不能单凭可行性证明优化器实际做了哪些搜索。公开揭示后用 replay 从同一冻结源与环境重建输入，在新的工作区再次求解，比较完整封盘 SHA-256，可另行核对确定性。重放须使用同一份代码字节和对应版本，底层数值库不同导致证明选择变化时保留差异并拒绝冒充相同输出。

## 开发演练记录

在 `0aa6a25` 的 A、B 与生成库上，只使用 `bytes(range(32))` 第 0 组。首次启动时 Windows 审计事件中的默认解释器路径为空，改为显式传入当前 py312 的 sys.executable 后重试，保留命令白名单。未打开正式承诺、种子或任何实测资料。`score21.py` 和正式实施协议由总控另行交付，本次未执行正式冻结、公开揭示或评分。

| 开发 1 组 | SHA-256 |
| --- | --- |
| input.json | `feec7a8ae89fc27baad069000d388e36c8a7d5e4d39a77c2e4ab523b0251b3ef` |
| job.json | `89270d65fc1ef7fcb6294c7be1fd815ca497cb848fb4b796dc37d224cc039142` |
| 公开请求清单 | `517676a339b4e80d9869a1cbbcaa0bb2d9a5c580bcff29dcf80767bff5bbde82` |
| prediction.json | `3eecaefe55dad35cc6a070a835d7150bf3135a2ab9c11246f9ec09fd16913e07` |

- 首轮两片串行，每片 216 窗，建批及预测共 84.55 s，封盘 7.79 s，评分接口独立核验和取数 10.29 s。共 432 窗，耗时约 102.62 s。按单组线性估计 32 组串行预测约 45 分钟，另计封盘、正式控制阶段与实际评分。未实测并行加速比。
- `test21.py` 第二轮串行演练约 134.96 s，两个首次分片分别 46.54、53.38 s。只写一半时封盘被拒绝。将本次一条记录改为 61 字节部分文件后，同一分片复核 215 条并重算 1 条，恢复原字节。篡改 B 列、A 逐对区间、交集、请求、额外代码、错误 pin、封盘后再写均被拒绝。第二轮封盘 8.62 s，封盘摘要与首轮一致，评分入口完整复验 432 条约 7.95 s。使用同一开发主值另建输入并独立重跑第 3/8 号分片，54 条逐字节一致。仅检验分片独立及串行复跑，没有在本次单核约束下并发运行。
