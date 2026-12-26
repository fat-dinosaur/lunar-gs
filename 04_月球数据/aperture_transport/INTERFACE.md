# E022 文件交付接口与原目录模板

基线 `c8a0105`，沿用 [aperture_delivery 合同](../aperture_delivery/CONTRACT.md) 和 [51 份运行文本清单](../aperture_delivery/README.md)。工作区发布版本**默认关闭**。不带命令行、环境开关、自动路径探测、隐式授权、补读或重置功能。这里只规定文件交接，批次配额由 E020 与 E022 共享一次。旧 E020 仍失败。

## 两个根与唯一传入路径

下图仅依据 [公开保管说明](../eimmart_rdr/README.md) 和 [原台账程序](../eimmart_rdr/ledger.py) 列出模板。没有对真实目录做过探测。

```text
<公开整合仓根>/                            总控在此取 Git LF 原字节
  04_月球数据/
    eimmart_region/
      spots.csv
      edges.csv
    eimmart_rdr/
      matches.csv
      archive.csv
      archive_plan.csv
    aperture_delivery/                    原冻结组件
    aperture_transport/                   本文件适配器
  <其余 51 个相对路径>                     协议两份、计算依赖、相机依赖、两套源清单

<原保管工作树>/local/eimmart_rdr/           local 参数精确指向本层
  journal.jsonl                            预检单独读取的父层日志
  metadata/                                历史元数据区，不遍历
  scan/                                    历史许可投影区，不遍历
  staging/                                 历史临时区，不读取内容，若有非空暂存则停止
  packets/                                 原件区，须恰有 364 个直属普通文件
    <orbit>-<first_seq>-<frames>.bin        每窗一件，合计 226048 B
  running.lock                             原管线运行时才有，存在即停止
  claimed-<packet_set_sha256>.json         初始必须不存在，正式占用创建一次
```

`local` 是唯一的文件系统路径参数，须为本机绝对 `pathlib.Path`，不能是保管树根、`local/`、`packets/`、日志或公开目录。组件不从自身所在仓推导原件位置，不把示意路径写入代码。`published` 是总控传入的 `dict[str,bytes]`，键为公开整合仓根起算的斜杠相对路径，正好含图中五张 CSV 和原组件要求的 51 份公开文本。既不接收目录也不回退到本地读取。禁传私有文件、包内容、预测原数组或整个工作树。各阶段摘要按 [原合同](../aperture_delivery/CONTRACT.md) 的 `fingerprint` 计算，特指原始文件字节时除外。

## 总控导入约定

将冻结整合树的 `04_月球数据` 置于导入路径。总控入口为直接运行的同一个、无环境开关的受控 Python 主程序。冻结前定好主程序及其可信包外输入核验方式。`trust.py` 中 `CONTROLLER_SHA256` 初值为 `None`，由 **00 单独冻结** 为该主程序文件原字节 SHA-256 后才允许访问。调用方不能通过函数参数设置此值。主程序不得内嵌依赖自身摘要的目标或冻结摘要。它应从总控独立保管的凭证核对并传入下列参数。冻结的源码和父目录由总控保证只读，正式角色和批准者身份仍由总控核准。

```python
from aperture_transport import preflight, location_id
from aperture_delivery import fingerprint

# 唯一一次预检，只核目录、原日志、公开表和资格，不打开包。
ticket = preflight(local, published=published, proof=proof,
                   eligible=eligible, registration=registration,
                   local_sha256=trusted_local_sha256, freeze_sha256=trusted_freeze_sha256)
target = ticket.target
inventory = ticket.inventory               # 仅原名（带 .bin）与长度的副本
snapshot_sha256 = ticket.snapshot_sha256   # 外层独立固定，与 target_sha256 一并复核

# 只在独立审查与逐项批准后，经同一主程序直接调用。中途不得换进程或换树。
rows = ticket.deliver(review=review, approval=approval,
                      target_sha256=trusted_target_sha256,
                      snapshot_sha256=trusted_snapshot_sha256,
                      approval_sha256=trusted_approval_sha256,
                      claim_sha256=trusted_claim_sha256)
```

- `location_id(local)` 只作路径字符串计算，不访问文件。返回 `fingerprint({"local": local.as_posix()})`。总控预先固定精确大小写的规范绝对路径摘要，禁止用待审路径在同一次请求里自认可信。`freeze_sha256` 必须等于 `registration` 中同名值。
- `proof,eligible,registration,review,approval` 完全按原合同。`ticket.target` 返回原组件的整个目标字典副本。`snapshot_sha256` 另绑本地路径摘要、根和子目录身份、全部文件身份、日志及目标，签收方要独立核对，不在目标字典中增加字段。外层先审查精确快照，防止审查后换目录或同名替换。
- `claim_sha256` 在审批后按下式由总控独立计算并核定。适配器自建同样的固定字典核对，不接受外部声称已占用的记录。记录字节为紧凑有序 UTF-8 JSON，无尾换行，原字节摘要等于 `claim_sha256`。索引始终为原 `archive.csv` LF 身份，绝不按目标、试验或范围更名。

```python
claim = dict(trial="E022", target_sha256=trusted_target_sha256,
             approval_sha256=trusted_approval_sha256,
             packet_set_sha256=target["packet_set_sha256"], consumed=True)
expected_claim_sha256 = fingerprint(claim)
```

先核全链和快照，再在原包目录外排他新建占用文件并同步，核准原内存对象绑定后才可读包。任何已有占用、空占用或失败残留一律拒绝。尝试后本实例失效，落盘后任何错误永不撤销占用。只把 3374 行相对毫米与原因码返回给总控。不得保存相对明细或原始字节。上层须固定唯一保管树、阻止并发写者或回滚、关闭旧入口，确保审批和快照来自可信独立来源。Python 同进程检查不构成操作系统隔离。

## 预定人工验收

只使用本目录临时生成并清理的全人工目录、原组件的人工构造器、人工凭证和测试进程内替身。检查默认关闭、错路径与错角色、日志混入、重解析点、硬链接、额外项、末件错误、预核后替换、无效审查与批准、重复占用、失败保留、精确读取次数和相对量。禁止探测任何现有本地封存树或生产输入。
