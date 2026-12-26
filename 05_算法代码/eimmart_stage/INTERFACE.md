# E020 影像作业接口

[签收约定](../eimmart_image/SCHEMA.md)与[水平交接](../../04_月球数据/eimmart_region/README.md)已确定。主协议为 `06_实验与结果/protocols/E020.json`。本目录只准备预测副本，不负责选择几何、判分或签发正式准入。所有路径均相对于仓库根或按原层级复制的隔离根。

## 冻结入口

- `prediction_stage.py inventory` 仅读公开代码与元数据。白名单中 `at_freeze` 非空或应有源码缺失时，`prediction` 为 null。仍缺摘要时 `pending` 列出需登记项，`assets_sha256` 也为 null，不可封装。补齐后再核对 `fixed`、求解器两个 `sha256_lf` 清单、`objects`、`ancestry`、`inputs` 和代码内 `PINS_SHA`。只有手工复核并提交精确承诺后才可完整冻结。
- `06_实验与结果/protocols/E020_sources.json` 的原始 SHA-256 由总控独立持有。字典字段为 `id="E020", prediction, assets_sha256, gate`，可另含 `scoring`。`prediction` 是按名的全部预测公开文件字节 SHA-256，`assets_sha256=sha(encode(inputs(ROOT)))`。`gate` 为 `summary, summary_sha256, prediction_sha256`，引用已独立签收的人工五例汇总。打包器只读取该汇总，校验承诺、资格和产物摘要字段，不复制它和评分文件。
- `passage(gate,report)` 要求 `schema="E020.double-right.synthetic.1"`、`split="test"`、`primary="common6"`、`n=5`、`qualified≥4`、`dangerous=0`、`proceed=true` 和预测承诺一致。扩展 `qualified10, extension_losses, extension_pass` 只作内部一致性检查，十法失败不否决六法。五类产物摘要键为 `cases, methods, edges, sectors, bearings`。
- `stage(freeze_digest, *, images, orbit, spice=None) -> job_sha256` 只在发放仓库根由总控调用。先核对冻结与已提交历史，才按白名单逐项访问显式源目录。目标固定为 `local/external/E020/image_run`，必须新建。按 `local/eimmart_images/`、`local/eimmart_orbit/`、`local/pkg/Lib/site-packages/spiceypy/` 保留受控副本。明确禁止回退父仓、复用旧作业、目录通配复制、链接和额外文件。

## 跨日主解与历史

- `eimmart_images/products.json` 与 `eimmart_orbit/inputs.csv` 共同锁定两份 CDR、四份对应标签和 12 个核。19 行清单整表入包，实际只带 `both` 13 项及 `grail, v07, v02` 各一项。按原行序载入，平台两日完整姿态段共用 `e020_v02.bc`，相机头用 `lrolc_2012213_2012245_v07.bc`，航天器轨道用 `lro_sm_25_grgm900c_l600.bsp`。PDS3 行曝光为 `0.422933 <ms>`。两景起始日依次为 2012-07-31 和 2012-08-01。另有 10 个 SpiceyPy 8.4.0 包文件，包括 CSPICE 动态库。
- `eimmart_orbit` 没有独立的 `plan.json`、`lock.json` 或 `index.csv`。保留 `next_orbit/plan.json` 和四个被直接或间接导入的公开代码文件。发放时 `history.verify_checkout` 核对 `0b5f45a` 至 `b7c22a4` 的直接父子关系、预案和全部 13 项历史对象身份。副本不执行 Git。`history.install` 在相机首次导入前绑定 `next_orbit.reference.git`，只返回七条 `show` 和两对 `rev-parse, cat-file blob` 已核验的固定响应，不服务其他历史查询。
- `sensor.main_pair(rt, spice)` 调用无参 `rt.pair()`，强制主解为 `grail, pds3, v02, v07, cspice`，核池计数依次为 0、12、0。异常退出也检查清空。求解器继续负责检查每景相机、内核覆盖和曝光时长。使用原解算和诊断接口，不增加回退解。

## 作业接入

- `eimmart_image/predict_track.py` 在副本根以 `-B` 执行，先导入 `prediction_stage` 并调用 `check_stage(job_sha256, for_prediction=False)`，随后依次导入 `sensor`、相机及其依赖。该检查返回规范 `job.json`，核验作业身份、白名单与所有源码，允许无资产重封。`sensor` 在隔离副本首次导入时必须已通过这一检查，复核已登记的运行文件与历史查询。先用 `-B` 禁止写入字节码，作业中不允许出现 `__pycache__`。`sensor.images(rt,job_sha256)` 再强制 `for_prediction=True`，重新核验全部资产与环境后方可打开两份只读映射。
- `E020.image-only.1`，`001` 至 `364`。顺序固定 `M1098408548RC`、`M1098422839RC`，轨号 14225、14227。`sensor.geometry(cams,model,position)` 只用零高投影。`sensor.native(cams,model,position,pair)` 按最近偶数舍入行号减 200，返回 400×5064 的 `model.Strip(data,top)`，`left=0`。不翻转、不裁列、不依据影像调整起行。零基科学列 [24,5024)，有效 DN 至少 −32752，带符号小端 16 位，乘 3.05185094759972e-5 后存为 float32，其余为 NaN。标签、版本、轨道、载荷和摘要不符即失败。
- `sensor.describe(cams,model,station,strips)` 返回 `zero_height,line0,actual_line0,finite,strip_sha256`。摘要用 `eimmart_image/delivery.py` 的 `identify`。主搜索保持 ±11 km，`eimmart_orbit/support.py` 的稳定 64 px 区间只给独立稀疏旁证，传感器层不读它。原十法、六法主域、压力及所有拒判记录由影像交付模块负责。
- 全过程单线程 CPU。包外保存作业摘要，不把绝对源路径、测高数据、评价程序、真实像元和版本库写入公开凭据。仅完成上述接口验证不能替代资产核准。
