# R041　冻结前版本差异和门禁接口复核

**结论。** 按 `ced870d7fcb35bace8de3da5138132cd95c2e005` 可重建 72 个来源和 28 个输入声明，公开接口之间没有发现阻止交接的矛盾。`97af32f` 的旧审查器会因两项来源摘要过期而拒收。现已只接受更新后完整清单。此次未见门禁例、真实汇总、预测产物或本地输入，不能给出通过门禁或实景签收的结论。

## 固定证据

原[预登记](PLAN.md)未修改。先确认 `97af32ff314209fa6db07925599bb707e5bb5c03` 再快进至目标提交，R041 目录在这两版之间无差异。[静态核验](preflight.py)只读取指定提交的公开 Git 对象。按已核 SHA 的 `whitelist.json` 和 `prediction_stage.py` 的常量重组 `source_list`，不执行原脚本。逐个校验 66 件固定文件、0 件待补项、`E014.json` 及 `jackson_stage` 的 5 件。后五件是 `INTERFACE.md`、`history.py`、`prediction_stage.py`、`sensor.py`、`whitelist.json`。另外核对两个依赖表中的 19 件求解和 9 件相机依赖、12 个历史引用与直接父提交。按公开产品和轨道清单重建两个影像、四份标签及十二个主解内核的名称和摘要，十项运行库声明取自固定白名单。路径仅作为字典键，不解析或探查原件。

| 对象 | SHA-256 |
|---|---|
| 旧 R041 版本表 | `c84edeced1feb2b58bed7e2b97e222d13b3d1aab0cb9941f898c79c58249b522` |
| 现行 [pins.json](pins.json) | `6f11dab580117af1d36adf85199b1322ca676397b403b5b9aaab41e099a319aa` |
| 阶段白名单文件 | `e3efe959ae53f45a5d2614fe750b66dc0050939995aa866896b630c846b422ac` |
| 72 项来源字典规范字节 | `0bfc31e1e66dcb683fa44a7a8acc3fb7d12716c9865a778946de532d4f01aea4` |
| 28 项资产字典规范字节 | `20428d766f9d9ebfe6fa50f04beb87659e567b50c4031209234b9d8e15087bca` |

来源字典摘要只标识 `job.prediction` 这个字段，**不能**用作作业、门禁预测或正式 `prediction.json` 的摘要。正式锁及这几个包外承诺均未提供。作业中两个字典均逐项、等集合比较。额外项、旧版值、改名、缺项均拒收。若冻结前再有源码或协议变化，停下列明版本差异，不自动追随工作树。

## 从旧版本到本次版本

[逐件变更](preflight.json)记录旧表 33 项的去向。30 件相同，2 件更新，`jackson_image/SCHEMA.md` 内容相同但仅作补充说明，正式作业不携带它。新增 40 件。`verify_public.py` 及门禁汇总生产端的三份公开定义也只作旁核，不混入作业。

| 实际变化 | 复核影响 |
|---|---|
| `f2e833c` 到目标版的 `jackson_image/predict_track.py` | 确认所有窗口读回成功后才建立 `sealed`，避免未完成作业被提前锁住。清单、站序、文件名、字节摘要和拒判回执合同不变。 |
| `f1bbcf1` 到目标版的 `jackson_pair/solver.py` | 拆出 `check_active`。新 `target.py` 约束双右、主解、时序和活动上下文，允许已核的 direct 主几何读取器。R041 不加载相机。 |
| `contract.py`、`observables.py`、`delivery.py` 及原 19 件求解依赖 | 摘要不变。首峰、冲突、拒判、网格邻接、支持判别、积分和原权重容差不改。`logic.py`、`horizontal.py` 和 `discs.py` 沿用原版。 |
| `paired_innovation` 返回值 | 四个新增图由 float64 计算，按已锁实现收紧为小端 float64。其余方法、覆盖权和布尔量类型不变。仍以交付端更严格的有限支撑相等为准。 |
| `sensor.describe` 与 `project` | 仅接受双景 `sample,line,inside,reason` 四字段，成功必须 `reason=ok`。继续核两条带的偶数舍入起行、完整裁片和同起行摘要。没有相机重投影证明。 |

## 三层门禁承诺

1. **冻结记录**含 `id,prediction,assets_sha256,gate`，可另列 `scoring`，不能将其引入作业。此处的 `gate` 有 `summary,summary_sha256,prediction_sha256`。第一项只用于定位专用汇总。
2. **正式作业**六字段为 `schema,freeze_sha256,gate,prediction,assets,environment`。其 `gate` 仅余上述两项摘要。正式作业的 `schema` 是 `E014.image-only.1`。环境声明按阶段代码的七个字段及七个包名核验，不能认证私有进程实际环境。`witness.py` 仅核声明，输出明确 `summary_content_checked=false`。
3. **门禁汇总**按 `jackson_blind/{gate,score,seals}.py` 的公开定义和阶段 `passage` 对照。`schema` 必须是 `E014.JACKSONPK01.double-right.synthetic.1`。影像合同另有短名 `E014.double-right.synthetic.1`，不能替用。正文共 12 个字段，见[纯字节校验](gate_contract.py)。要求 `split=test`、`primary=common6`、严格整数 `n=5`、`qualified` 为 4 或 5、`dangerous=0` 且 `proceed=true`。`qualified10` 不得超过六法合格数，`extension_losses` 等于两者之差，`extension_pass` 与十法至少四例相符。扩展失败只限制十法解释。`prediction_sha256` 必须等于门禁预测承诺。`artifacts` 恰含 `cases,methods,edges,sectors,bearings` 五键，无文件扩展名。

[纯字节接口](gate_contract.py)只接收调用者已有的字节，不提供按路径加载汇总的功能。本轮仅验证人工材料的字段、摘要和阈值逻辑，不获取门禁数据，不判定真实汇总。正式预测包自身缺少汇总正文，不能仅凭包内摘要宣告门禁已通过。

## 压力与状态衔接

- 每窗依旧是 `receipt.json`、`maps.npz`、`pressure.npz`。后者含 `key,axis_m,disc_m,full`。盘值为斑 × 10 × 17 × 17，末两轴先南后东，切片 [4,13) 和 [0,17)。依据目标版 `verify_public.py`，压力文件压缩字节及成员解压后总字节均严格小于 2,000,000。地图仍为 12,000,000。拒判仍保留压力键、全假支持和 NaN 盘值。
- 在原 `support.overall`、`by_orbit`、逐窗支持位串之外，按公开核验器字段提供 `support.all_tracks`、`by_track`、`common_disc_reasons` 和 `pressure_checked`。分别记录 `spots,same,same_original_weight`，另添跨帧与精确分数。只以两端同域盘同时有效判边。五个互斥状态按顺序为 `refused`、`fixed_missing`、`lost_at_six`、`lost_at_ten`、`full_ten`。有图而无盘不能混入拒判。逐轨及总表都检查全质量及六到十法损失守恒。

## 复算证据与边界

按 [README](README.md) 的前两条 Python 命令复算静态版本与[人工记录](synthetic_checks.json)。共 31 个测试，含初版 23 个和新增 8 个。[迁移测试](test_transition.py)逐项改摘要、删除和改名，共 300 个单项故障均被拒绝。人工三窗有 1 个成功、1 个搜索拒判、1 个初值拒判。压力共 4,335 节点，有效 1,445。独立两窗构造中，主边八条按上述五态依次为 4、2、1、0、1，原权 1/2、1/6、1/12、0、1/4。刻意令六法四例而十法三例，仅验证主门槛和扩展标识的区别。所有这些数字均来自内存中的人工构造。

未执行原门禁、原打包器、真实预测、真实验收或计分。未打开门禁例、实际汇总、影像、内核、测高或任何本地缓存。核到的只是公开版本和声明之间的相容性。本目录不能发出放行或签收凭证。
