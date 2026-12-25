# E014 双右影像的隔离打包

**离线程序和人工自检已交付，尚未签发正式作业。** 本目录负责 [输入白名单](whitelist.json)、[打包与核验](prediction_stage.py)和[原生读带](sensor.py)。[接口约定](INTERFACE.md)在 `ad5ea62` 首次提交。预测、旁证调用和封存由 `jackson_image` 负责，签发和原始资产授权由总控负责。这里没有求解器入口。

## 总控冻结

在完整集成树根运行。只列公开文件和已承诺输入，不探查任何原件目录。以下命令均离线，使用 PowerShell 7 和 conda 的 `py312`，禁写字节码。

```powershell
$stage = '05_算法代码/jackson_stage'
conda run -n py312 python -B -X utf8 "$stage/prediction_stage.py" inventory
```

`missing` 非空时 `prediction=null`。`present_sha256` 只作查缺，不得拿它代替完整清单。`inventory()` 列相对路径，`source_list(root)` 复核源码和求解器嵌套依赖，`inputs(root)` 从公开标签清单和内核清单重建目标路径到整件 SHA-256 的映射。代码用原始字节，禁止行尾改写。

- 预测源包含 `next_region/{centers,spots,edges}.csv`、`next_images/products.json`、`next_orbit` 主解和几何契约、`jackson_image/{contract,delivery,observables,predict_track}.py`、`jackson_pair` 及显式列出的算法依赖。E008 原清单的 `beam_group`、`beam_shift`、`laser_support` 运行源码和 `external/guarded.py` 均在内。只用旧算法定义，不复制旧测区影像、站表或结果。
- 主解输入为 2 件 CDR、4 份标签、12 个主解内核、10 个 SpiceyPy 文件，共 28 件。`sha(encode(inputs(root)))` 固定为 `20428d766f9d9ebfe6fa50f04beb87659e567b50c4031209234b9d8e15087bca`。`encode` 与 `jackson_image.contract` 在这些记录上的规范编码相同。未从实际资产取数。
- 签发文件 `06_实验与结果/protocols/E014_sources.json` 固定为 `id="E014"`、完整 `prediction`、上述 `assets_sha256` 及 `gate`。允许另有 `scoring` 字段，其列出的材料不进入作业。`gate` 只含 `summary`、`summary_sha256` 和 `prediction_sha256`。独立保留签发文件原始 SHA-256。总控须核每项均为已提交并批准的版本，程序的摘要比对不代替授权或身份认证。
- 与 E008 约定相同，唯一可在批准打包时读取的人工汇总是 `06_实验与结果/replication/E008_phantoms/report/summary.json`。检查摘要、`E008.double-right.synthetic.1`、`test`、严格整数 5 例、4 至 5 例合格、危险首峰 0、`proceed=true`、预测承诺和五张表的摘要字段。未通过前不解析输入目录，不读取独立个例或结果表。本次开发没有打开该汇总。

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

[六项读带测试](test_sensor.py)和[七项隔离测试](test_stage.py)均通过。临时目录仅建在本目录内，使用内存构造的数组、两件四行虚拟 IMG 和 28 件小型替身。覆盖半像素舍入、首末合法行、无效列和 DN、头偏移、只读、错标签、错门槛、重放、额外输出、输入篡改、缺件、路径及硬链接拒绝。人工汇总和签发仅存在于测试副本。

[独立接口演练](check_interfaces.py)使用本地 Git 中的公开对象，依赖 `ab3f32c`、`56b2a3b`、`f1bbcf1`、`1255f06`。载入白名单中的相应源码，核 19 项求解器复用依赖、输入承诺和 436 个公开窗的次序、经纬度、轨号及 64 px 区间状态。人工相机得到起行 300、502，实际 `jackson_pair.Strip` 和 `delivery.identify` 对两条人工带的回执一致。未调用真实相机、预测或评分。最初演练把本机主机名查询和 NumPy 的处理器探查误当作外部访问，复验仅允许本机主机名查询，子进程保持禁用并按不可用返回。

本分支初始集成树只有 38 项可见。上述交接快照合计核到 53/56 项，尚缺 `next_orbit/runtime.py`、`jackson_pair/target.py` 与总控 `E014.json`。`56b2a3b` 的 `reference.py` 尚有 Git 取源路径。相机正式入口若调用它，须先由相机组提供不依赖版本库的绑定，补齐所有实际依赖再重新冻结。本次没有验证实物标签校准字段、内核覆盖、封存人工五例成绩或实景作业。
