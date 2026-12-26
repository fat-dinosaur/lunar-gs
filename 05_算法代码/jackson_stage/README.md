# E014 双右影像的隔离打包

**离线程序和人工自检已交付，尚未签发正式作业。** 本目录负责 [输入白名单](whitelist.json)、[打包与核验](prediction_stage.py)和[原生读带](sensor.py)。[接口约定](INTERFACE.md)在 `ad5ea62` 首次提交。预测、旁证调用和封存由 `jackson_image` 负责，签发和原始资产授权由总控负责。这里没有求解器入口。

## 总控冻结

在完整集成树根运行。只列公开文件和已承诺输入，不探查任何原件目录。以下命令均离线，使用 PowerShell 7 和 conda 的 `py312`，禁写字节码。

```powershell
$stage = '05_算法代码/jackson_stage'
conda run -n py312 python -B -X utf8 "$stage/prediction_stage.py" inventory
```

`missing` 非空时 `prediction=null`。`present_sha256` 只作查缺，不得拿它代替完整清单。`inventory()` 列相对路径，`source_list(root)` 复核源码和求解器嵌套依赖，`inputs(root)` 从公开标签清单和内核清单重建目标路径到整件 SHA-256 的映射。代码用原始字节，禁止行尾改写。

- 按 `7d06457` 锁定 66 项公开依赖，含 `jackson_pair/{sources,camera_sources}.json` 及其 19 项求解依赖、9 项相机依赖，`next_orbit/lock.json`、窗口身份、公开隔离表和运行时按需提取的两份定义源码。另有本目录 5 件和总控 `E014.json`，共 72 项。程序不复制其他测区的原始材料、测高或评分程序。
- 主解输入为 2 件 CDR、4 份标签、12 个主解内核、10 个 SpiceyPy 文件，共 28 件。`sha(encode(inputs(root)))` 固定为 `20428d766f9d9ebfe6fa50f04beb87659e567b50c4031209234b9d8e15087bca`。`encode` 与 `jackson_image.contract` 在这些记录上的规范编码相同。未从实际资产取数。
- 签发文件 `06_实验与结果/protocols/E014_sources.json` 固定为 `id="E014"`、完整 `prediction`、上述 `assets_sha256` 及 `gate`。允许另有 `scoring` 字段，其列出的材料不进入作业。`gate` 只含 `summary`、`summary_sha256` 和 `prediction_sha256`。独立保留签发文件原始 SHA-256。总控须核每项均为已提交并批准的版本，程序的摘要比对不代替授权或身份认证。
- 只按总控承诺核一份 `summary.json`。路径可为 `06_实验与结果/replication/E014_phantoms/report/summary.json` 或 `local/external/E014/report/summary.json` 等，须在 `06_实验与结果/replication` 或 `local` 的 E014 专用目录下，不许指向其他工作树。只接受 `E014.JACKSONPK01.double-right.synthetic.1`、`split=test`、严格整数五例、`primary=common6`、四或五例合格、危险首峰为零、`proceed=true`。检查十法合格数、扩展损失与扩展通过标志自洽，十法不参与放行。五个 `artifacts` 键为 `cases, methods, edges, sectors, bearings`，不带扩展名。只核摘要格式和预测承诺，不开单例或分表。旧 E008 汇总不适用。

## 01 与 02 的五例交接

`04_月球数据/next_sim/release14.py` 生成的匿名公开层仅有 `1..5/image.npz`，字段 `if_image, pid, line0, lon_E, lat_N` 对齐 `jackson_blind/predict.py`。沿用原生双右顺序、零高行偶数舍入减 200、两条 400 × 5064 带。真值字段 `height_m, lon_E, lat_N, spacing_m, row_bias_px` 对齐 `jackson_blind/score.py`。第二景行偏按观测减名义取正。

**私有生成目录不能直接作为评分输入。** 01 每例同时含 `image.npz`、`truth.npz` 和 `checks.json`，根层还有私有记录。02 仅接受独立目录的 `1..5/truth.npz`。总控须在另行授权评分后按私有清单逐例核 SHA-256 并单独交接真值副本。生成清单摘要、预测包摘要、评分汇总摘要、实景冻结摘要各不相同。此脚本不负责拣取真值，也不会把匿名材料带入实景作业。

## 历史对象与隔离

`next_orbit/reference.py` 和 `gate.py` 需要历史定义与预案。打包前 [history.py](history.py) 在授权发放仓库用真实 Git 核验 `3f163ff` 是 `4d0dadb` 的直接父提交，再核 12 个路径对象身份、10 个唯一公开文件的原始字节与祖先查询。`50a371f` 的宽带几何和右相机定义、`4d0dadb` 的六份位置材料与两份预案，以及 `3f163ff` 对应两份预案全部按固定相对路径承诺。每个对象同时核 Git blob 身份和 SHA-256。

预测进程先调用 `check_stage`，再导入 `sensor`。此时核对 SpiceyPy 文件，按白名单重建上述 23 个已验证查询的返回值，仅在本进程内将 `next_orbit.reference.git` 设为此有限只读查询函数。原相机文件和 `gate.locked()` 保持不变。不得预加载相机、查询 HEAD 或回退读取父仓库。签发记录的来源是外部保存的 SHA-256，作业不含 Git 库和提交人信息。

## 只供另行获准的保管方使用

`prediction_stage.stage(freeze_digest, images=..., orbit=..., spice=...)` 要求主工作目录为仓库根，`images` 和 `orbit` 明确传入已复核的绝对目录，分别直接含两个 IMG 和 16 个主解文件，`spice` 指向 `spiceypy` 包目录，省略时为本树 `local/pkg/Lib/site-packages/spiceypy`。命令行形式为 `prediction_stage.py stage <freeze_sha256> --images <目录> --orbit <目录> [--spice <目录>]`。程序不会记录来源绝对路径或查找备用来源。

通过准入后才新建 `local/external/E014/image_run`。按白名单原相对路径独占复制，在传输时及写完后核摘要。拒绝链接、目录联接、硬链接、额外输入和已存在的作业根。中途失败保留现场，不自动清理或覆盖，缺 `job.json` 或外部承诺不得预测。只有完整复制且复核通过才写 `job.json` 并返回其 SHA-256。作业记录六项为 `schema, freeze_sha256, gate, prediction, assets, environment`。保留该输出摘要供影像组独立核对。

`check_stage(job_sha256, for_prediction=False)` 只允许在作业根运行。它核作业摘要、固定源码、输入清单和目录边界。源文件齐备时允许大文件已移走，以支持重封。传 `True` 另核软件版本和全部输入摘要，`images` 在映射两件前强制使用完整核验。影像组用 `next_orbit.support.read_windows()` 取得稳定区间，只传给稀疏旁证。`sensor` 不读区间，不改变站址或搜索。输出只允许 `out/001` 至 `out/436` 的指定三件、`out/sealed` 的指定 JSON 及对应原子写入临时件。全量分母和内容签收由影像组实现。

副本不是操作系统沙箱。运行者须保持副本封闭、禁网、禁写字节码，每进程单 CPU 线程。建议总控在受控副本内先用完整模式核验，再启动独立预测进程，避免在库导入前留下文件替换机会。运行期不能靠父仓库的 Git 对象、缓存或其他工作树补缺。

## 本轮验证

```powershell
conda run -n py312 python -B -X utf8 -m unittest discover -v -s $stage -p 'test_*.py'
conda run -n py312 python -B -X utf8 "$stage/check_interfaces.py"
```

[六项读带测试](test_sensor.py)和[九项隔离测试](test_stage.py)均通过。临时目录仅建在本目录内，使用内存构造的数组、两件四行虚拟 IMG 和 28 件小型替身。覆盖半像素舍入、首末合法行、无效列和 DN、头偏移、只读、错标签、错门槛、重放、额外输出、输入篡改、缺件、路径及硬链接拒绝。人工汇总和签发仅存在于测试副本。

[独立接口演练](check_interfaces.py)按 `7d06457` 的公开 Git 对象和当前保管模块复算 71/72 个文件。仅缺总控 `E014.json`。用人工公私目录、匿名占位字节和判定记录测试 01 的目录检查及 02 的输入检查和纯函数 `decision`，六法四例、十法三例、零危险这一构造通过主门槛，混合私有目录被拒。未调用生成、预测、正式评分或实景入口。

演练在本目录临时副本内另造协议及 28 件输入替身并重新绑定其摘要。真实历史查询在本工作树校验，临时树逐字节与其对照。进入作业根后禁止 Git 子进程、网络和副本外项目输入。相机依赖导入、原几何身份检查、全部 436 窗与原表对齐均通过。两条人工带的起行是 300、502，`jackson_pair.Strip` 和 `delivery.identify` 对接通过。首次隔离导入中 Torch 回溯读取测试脚本被拒，复验在进入副本前缓存本测试文件。未打开真实内核或相机上下文，未核实真实标签标定、五例成绩、观测像元或正式作业有效性。
