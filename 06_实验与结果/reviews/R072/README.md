# R072 · E022 三参数内存复算

**仅人工验收通过。** [预登记](PLAN.md) 为 `6f58b2e`，实现为 `0bb464d`，在 `d896914` 的公开合同上完成。没有读取任何实拍回执、实拍像元、测高或私有材料。下表数值均为程序自测，不能用于判断 E022 实际优劣。此次未发现被测评分器的数值硬伤。

## 唯一结算进程如何接入

在交付前将本仓 `06_实验与结果/reviews` 放入模块搜索路径并导入包。无需安装，复算入口仅依赖 Python 3.12 标准库。预加载直接校验 [E022.json](../../protocols/E022.json) 及 [EIMMARTA](../../../04_月球数据/eimmart_region/) 的 centers、spots、edges 四个文件的 SHA-256，之后调用不访问文件。生产进程只需以下五项源码，不导入任何测试驱动。总控应从固定版本独立核对字节。

| 文件 | 实现提交的 SHA-256 |
|---|---|
| [__init__.py](__init__.py) | `ae984c800ab3ee20a4c2c325e043debf953342b7a1934bdf6d02da480cde1cd0` |
| [public.py](public.py) | `cda3a0f64770acb6773750f212b4f566cdcb528762102011929b4f7b12984e74` |
| [readback.py](readback.py) | `a13320437bcbdda5267d96c74844e81244442b3d71f71aa110b4266f27e94a89` |
| [meter.py](meter.py) | `521c2e7d6e639c5bc4d0d2859722aff20fe2c2180910ab6d52abcf7d3794c1a4` |
| [reconcile.py](reconcile.py) | `9cb4bcbd282e851066121865ee3b2f4f497dde32a36b6e78f3c3bdae2662c96f` |

```python
from R072 import recount

# 已通过外部审批、准入、唯一占用及签收。以下对象已在同一进程内。
review = recount(rows, records, files)
if (review["scope"] != ("ten" if extension else "six")
        or review["job_sha256"] != trusted_job
        or review["eligible_sha256"] != trusted_eligibility
        or review["receipts_sha256"] != trusted_receipts
        or review["audit_sha256"] != pinned_audit):
    raise ValueError("R072 external binding")
```

- `rows` 为 `aperture_image.contract.read_seal` 第二项，新臂 364 站原序 list。逐站查 evaluation 绑定、预测方法顺序、支撑域、槽号、两端、固定设计和签收序摘要。回执摘要取各条 E022 缩进 JSON 字节散列组成的有序列表，再取紧凑 JSON 的 SHA-256。资格摘要取原斑序 [键, fixed.point_full] 二元数组列表的紧凑 JSON 散列。均为 UTF-8，紧凑格式无空格、无末尾换行。签收序摘要与预测清单文件摘要是两个量。
- `records` 为 09 的一次性交付原序，3374 条 `window,local_id,relative_mm,reason`。只接受每窗首有效点归零后的整数毫米或合法缺测。兼容与评分器相同的全键映射。首零、键、极差及授权检查不能替代来源审核。调用不用交付器，不另取数。禁止存储、打印、发布、缓存、序列化明细或捕获含局部变量的回溯。
- `files` 为 `aperture_score.evaluate` 原返回对象，七个名称到 bytes 的映射，要求 `settlement`。外层须已独立核实六法准入、十法资格与身份，在同一进程中固定该批文件及摘要，核报后才能统一发布。复算不接收目录、回调、原包、压力数组、贴片或额外授权参数。调用期间三对象须稳定。
- 成功仅返回 JSON 可编码 dict。含 `verified=True`、`scope`、绑定摘要、`eligible_count`、`checks`、原序 `contrasts` 十项、`conclusions` 四结论和 `traditional_flags` 四个定向子项。各对给出可评数、原权覆盖、轨数、两法服务费用、净差、留一范围、双向判据与浮点异判，精确量是分数字符串，单位为米或无量纲。没有逐点、逐边、逐窗、逐轨读数或相对明细散列。只要不一致即抛固定阶段 `ValueError`，不返回部分结果，阶段为 receipts、records、settlement 或 report。无论成败均不可重新领取。外层负责明细生命周期与进程退出，程序没有内存物理擦除保证。

## 独立性与核验口径

[公开设计](public.py) 对两类边分别按轨、窗、帧对、15°箱、箱内成员重算分母，核 26 个原权各为 1/13。把同帧有向边与回执清单逐项对齐。费用引擎先于读取报告数值运行。对于读数可用的斑，逐方法将端点的 binary64 实际值转有理数，再计算 `1000 × 预测米 − 相对毫米`。此数仍是二进分数。每轨对齐其局部二进单位，两端 b 减 a 后得到带符号误差。相同边权分母的项目先分桶累加，用 Fraction 汇合各桶。与原评分器全体共用整数格和第二遍节省额均无共享中间量或评分代码。

每类边对 1、5、20 m 各自截断绝对误差，不可评两法同付上限。固定分母统计含预测缺口和参照缺口。两法费用之差必须等于正负贡献之和及 13 轨归一贡献的平均。每次删轨求余 12 轨均值。硬判据保持原权覆盖至少一半、13 轨均可评、净增益严格超过 1/100 m、所有删轨值严格为正。反向翻转符号。另从浮点端点重走双精度诊断，核是否如实披露异判。

四个结论为同帧 D5 的 common6 上 prior 减 gs 的正、反两向，common 上 p_gs 对六法的联合，及 traditional 分别优于 gs、prior、stereo、p_gs 的联合。后者方向依次为反、正、反、反。十法无准入时两项联合正式值为 null。十法资格来自外层，汇总包仅提供声称的 scope。核验完整 summary.json、contrasts.csv、strata.csv 及 audit.json 的规范字节，另核 report.md 的四结论、十对主表和覆盖损失。含点盘、同跨帧、三域、1,352 行逐轨、120 项费用比较。压力两包和报告其余文字仅核清单绑定，不重新证明通道、位置压力或图像真实性。无外部可信锚时不能识别整批一致替换，有限汇总也不能识别保持全部统计不变的替代输入。

## 人工验收

[人工接线驱动](exercise.py) 单独调用公开人工夹具和被审程序产生待核的 files，随后把三对象直接交给独立复算。**禁止在唯一交付进程导入此驱动或测试。** 首轮逐轨 CSV 重建时审稿侧将 observed 与 service 列序颠倒，已在本目录按原表修正，原评分器未改。重跑四项均通过，含被审程序造包共 101.416 秒。下表时间只含复算入口，随机器负载变化。

| 人工参照 | 六法／十法可评同帧边 | 主净增益 m | 主正、主反、六项、四项 | 复算秒 |
|---|---:|---:|---|---:|
| 整窗序号线性差 | 5648／5648 | 1789/5824 | 是、否、是、否 | 9.060 |
| 偏向局部平面的槽差加扰动，拒一站、缩十法支撑、带缺测与离群值 | 4798／4664 | 1790791/20966400 | 是、否、否、是 | 7.555 |
| 全零参照及临界预测 | 5648／5648 | 3147475707576692399/314747570757669224448 | 是、否、是、否 | 8.767 |
| 全拒判且未准入十法 | 0／0 | 0 | 否、否、空、空 | 1.511 |

临界例精确值略高于 10 mm，浮点路径不通过，异判披露一致。全拒判保留 5648 条同帧边，各法主费用均为 5 m，条件值为空。[反例六项](test_recount.py) 另用 44.342 秒，覆盖等号、缺轨、删轨零、错序、错端点、分母、禁读、私有附加字段、异常回溯、替换参照及改后重签的判据、费用、逐轨表和报告。单独 `python -S` 导入入口成功，未载入项目预测、评分、NumPy 或 SciPy 模块。

在 `06_实验与结果/reviews` 目录的独立 PowerShell 7 进程下可重演人工测试。

```powershell
$env:OMP_THREAD_LIMIT = $env:OMP_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 --no-capture-output python -B -X utf8 -m R072.exercise
& 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 --no-capture-output python -B -X utf8 -m R072.test_recount
```
