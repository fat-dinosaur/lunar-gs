# E022 影像发放合同

总控在 E022 预案（`e2068af` 的 `06_实验与结果/protocols/E022_实施.md`） 的双臂两组人工检验后另行授权。程序只核对授权和承诺，不产生授权，不复用 E020 实拍作业。旧实验的 0/5 及原保管标记保持不变。这里不触碰实测读数，也没有占用、清除或重置测高交付额度的功能。

## 冻结与新授权

`prediction_stage.py inventory` 在整合仓库核对公开源码和固定元数据。完整 `prediction` 有 88 项，`missing` 为空。70 项固定依赖含 [原解算器](../eimmart_pair/INTERFACE.md) 的 23+10 项和原始双清单、[历史查询](../eimmart_stage/history.py) 及相机交接。另有 [aperture_pair](../aperture_pair/INTERFACE.md) 八项、影像四项、发放五项及单独的 E022 机器协议。新清单必须同时核准 30+10 项和 `upstream_sha256_lf` 的两份原 JSON。缺项不得冻结。只沿用旧相机核清单、跨日时钟、固定网格、传感器和数值支撑，绝不导入旧发放器、旧影像作业、旧准入、旧人工结论或旧预测。

- 机器协议为 `06_实验与结果/protocols/E022.json`，冻结于 `e2068af`，原字节 SHA-256 为 `7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f`。
- 主解输入承诺为两景 CDR、四份 PDS 标签、12 个核及 SpiceyPy 8.4.0 的十个运行文件。`assets_sha256` 为 `sha(encode(inputs(ROOT)))`，值为 `45d1c55b4983410cea2ba8bce99c9a930f1bd85b17338c327a9fd63c9b88da17`。这是白名单摘要，不能代替实际文件核查。
- `06_实验与结果/protocols/E022_sources.json` 由总控独立签发并在包外保留原字节 SHA-256。顶层仅含 `id="E022"`、`prediction`、`assets_sha256`、`gate`、`authorization`，可另含 `scoring`。`prediction` 是完整清单的相对路径到 SHA-256 映射。新授权必须单独明确给出，不从通过状态推定。
- `gate` 只含 `summary`、`summary_sha256`、`prediction_sha256`。前者为 `06_实验与结果/replication/E022_phantoms/report/summary.json` 等公开 E022 专用目录内的总报告；两个摘要分别绑定总报告原字节和两臂联合预测。`authorization` 必须恰含 `id="E022"`、`scope="image_run"`、`approved=true`、`protocol_sha256`、`summary_sha256`，最后两项须与上文相同。缺失、旧编号、数字冒充布尔、路径越界、重复键、协议改变均拒绝。
- 独立信任根是总控包外的冻结摘要和作业摘要。程序不提供数字签名或操作系统权限隔离。不得用待审目录自报的摘要认可自己。人工生成、抽样协议、原预测封盘、资格凭证及发布次序仍由总控独立核准。

## 配对总报告

[paired_gate.py](paired_gate.py) 对接 `6662cdf` 的 `aperture_blind/score.py` 和 `gate.py`，只读总报告。须为 `E022.paired.synthetic.1`，`test`，非诊断，主域 `common6`。逐臂重算去掉自身摘要的规范 JSON 散列，核对 old/new 所属引擎、a/b 各五例、合计十例、危险数、拒判数、扩展损失、分组和总数。核查各层承诺以及 `pairs, matched` 双表摘要字段，逐组、逐例底表与原预测的独立重放由人工盲核负责。

十对原始首峰必须都存在，`chosen` 与 `status` 全相同，任何一臂均无危险例。稀疏旁证一致数只作诊断。按六法、十法两个域分别复算共同格严格增数 ≥9、减少数为零，新臂每组 ≥4/5、合计 ≥9/10。联合通过与否须与报告所有相关布尔字段一致。危险、身份失败或六法任一条件未达均拒绝。十法未通过而六法通过时只准六法正式评价。十法不能补救六法。

## 隔离与下游复核

1. `stage(freeze_digest, *, images, orbit, spice=None)` 先查新授权、协议、源码、成对报告、历史依赖，再访问显式的资产源。目标固定为 `local/external/E022/image_run`，只能新建。链接、未登记文件、主解身份不符或已有目录都停止。复制按文件校验，最后重验发放依据才写 `job.json`。保留失败现场。不得复制旧作业或共用输出。
2. 作业字段为 `schema, freeze_sha256, prediction, assets, gate, authorization, eligibility, environment`。`gate` 只带双摘要。`eligibility.common6` 必须为 true，`eligibility.common` 为独立复算的十法资格。原十法与三域数据结构保留用于审计，十法未过不得解释或交付其正式成绩。副本不带总报告、授权源文件、测高、人工真值、评分端或 Git 仓库。
3. 副本由独立进程核验外持的 job 摘要。`check_stage` 验来源、合同与环境。传感器导入前先绑定相机历史查询，载入时仅 `grail,pds3,v02,v07,cspice`，核池为 0→12→0。实景图带按球面零高投影行就近取偶减 200，完整 400×5064，科学列 [24,5024)，不翻转、不裁改原生列。只由新引擎保留 volume 内完整 400 行，返回局部图仍供平面重投影。±11 km、旁证、首峰、十法、步长与掩膜均不作调整。
4. `verify_release(job, job_sha256, freeze_digest)` 在独立公开仓重新核验发放依据并返回资格。`verify_public.verify(sealed, prediction_sha256, job_sha256, freeze_sha256, pressure_root=None)` 另查 [影像签收](../aperture_image/SCHEMA.md) 和水平支持。它不依赖原件目录。仅核回执不能替代独立审计 364 窗私有数组、掩膜与测高交付权限。
