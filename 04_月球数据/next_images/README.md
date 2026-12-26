# E014 · JACKSONPK01 双右 CDR 封存交接

**两件 v1.9 CDR 均通过标签与整件字节验收，继续隔离。** 本次未解码、显示或统计任何像元，未打开缩略图、地形、测高、原始 RDR 或评分材料。保管记录没有授予后续开发、接入或评价权限。

## 身份和次序

1. 本分支 `d22afe9` 先提交[保管预案](PLAN.md)、程序与离线测试。按 `topic/01-pilot` 上 `3f163ff` 的 `04_月球数据/next_region/{plan.md,exclusion.json}`，读 `4d0dadb` 已交付的 `README.md`、`cameras.csv`、`centers.csv`、`audit.json`、`spots.csv`、`edges.csv` 六个 Git 对象。`a19a6ce` 在首次请求前锁定[核验记录](eligibility.json)。后续 `8b62632` 仅调整曝光数值表示的比较和单测，记录中只更新这两项代码摘要。每次联网前重算，要求分支仍包含原提交、八个文件逐字节相同、保管代码与记录已入库。
2. 按公布的 12 站容量与裁决，唯一恰八轨的 SCHLUTER01 双右有两轨最多只能排 4、6 窗，后者无跨帧边。按原顺序首个全轨通过的是目录第 3 名 JACKSONPK01 双右。重新关联窗、帧、时钟键、槽位和边，两端同窗且无重复。16 轨中轨 876 有 16 窗，其余每轨 28 窗，共 436 窗、1,015 帧、3,148 斑、4,202 条同帧主边、6,547 条跨帧辅边。431 窗有辅边，两类边每轨权重分别恰为 1/16。
3. 以 196.796934°E、22.053589°N 为中心，含界 96 km 整区禁开发。29 条查询命中轨、2 条主轨、4 条关联轨以及 6 次观测的左右两侧均隔离。与已公布旧区 54 轨、18 次观测无交集，本区与旧保护圆的最小净间隔约 51.32°，本区与同批其他站也未见轨号和观测复用。只核已知标识和已交付的水平几何表，未重做源目录发现、未读取原始记录。未知控制来源、未公开暴露和真实成像可用性仍待另行核查。

## 官方依据与封存口径

NASA PDS MCP，`LROLRC_1014/DATA/ESM/2013015/NAC/`。同日 2013-01-15，时刻为 UTC。下列直链只指向 PDS4 标签。原件地址、标签 LIDVID、预滚和起止时钟、原生标签摘要、整件 MD5 与 SHA-256 见[产品清单](products.json)。

| 产品与标签 | 轨号 | 预滚 SCLK | 开始至结束 | 整件字节 |
|---|---:|---|---|---:|
| [M1112885551RC](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1014/DATA/ESM/2013015/NAC/M1112885551RC.xml) | 16254 | `1/379939083:44761` | 10:38:04.621–10:38:51.876 | 528,929,736 |
| [M1112899753RC](https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/LROLRC_1014/DATA/ESM/2013015/NAC/M1112899753RC.xml) | 16256 | `1/379953285:25427` | 14:34:46.327–14:35:33.582 | 528,929,736 |

两景均为右相机、横向合并 1、质量标记 0、5064 列 × 52224 行、带符号小端 16 位。附着 PDS3 头占 5,064 字节，影像指针为第 2 记录。先验证 XML 和附着头前 2,048 字节，再补齐头部。两件标签均通过后，依次从偏移 5,064 开始接收原件剩余字节。`.lbl` 是同一 IMG 的原封头部副本。XML 标识版本与 CDR 处理版本分列。行码 51、曝光码 66、标称曝光 0.900800 ms 仅为标签值，未经推扫模型或外部时钟校正。

**首次停机。** 第一份 XML 已获 13,231 字节，`0.9008000000000002 ms` 与表内 `0.9008 ms` 按十进制严格相等检查失败。当时未请求任何 IMG 字节。保留首次日志与首份 XML，未重取。修订后要求 XML 数值在表值 2 个双精度浮点间距内且按毫秒保留六位小数相同，原生附着标签仍须精确写作 `0.900800 <ms>`。两份 XML 均出现该尾差。起止时间、时钟、身份、尺寸、发布 MD5 均未放宽。

[传输收据](transfer.json)记录 38 次串行 HTTPS 请求、0 次请求失败、1 次本地比较停机。按上次结果到下次预留计算的最小间隔为 1.652747 s。两件 IMG 合计 1,057,859,472 字节，已含 10,128 字节头部。另有 XML 共 26,461 字节，接收写入合计 1,057,885,933 字节。按每次请求区间上限加 65,536 字节预留，累计 1,060,874,128 字节，低于 1,500,000,000 字节限额。这是应用层预算，未做链路流量抓包。

用 Python 对两件离线复验并用 PowerShell `Get-FileHash` 独立核对 IMG 的 MD5 和 SHA-256、附着头和 XML 的 SHA-256，全部一致。十项离线单测通过。另在日志内存副本制造区间缺口、间隔过短、低报预算、散列改动及缺失结束记录，五项均按预期拒绝。实际取档未发生分段中断，续传只在模拟响应上验证。

## 离线复核和接口

本工作树的 `local/next_images/` 存放两组同名前缀的 `.IMG`、`.xml`、`.lbl`、追加日志 `transfer.jsonl` 和本机互斥锁，均由 Git 忽略。请在本工作树根按项目约定使用 PowerShell 7 与 conda 的 `py312`。以下命令全部离线。

```powershell
$dir = '04_月球数据/next_images'
conda run -n py312 python -B -X utf8 "$dir/test_custody.py"
conda run -n py312 python -B -X utf8 "$dir/eligibility.py"
conda run -n py312 python -B -X utf8 "$dir/sealed.py"
conda run -n py312 python -B -X utf8 "$dir/receipt.py"
conda run -n py312 python -B -X utf8 "$dir/test_receipt.py"
```

[资格复算](eligibility.py)依赖本地已提交的 `topic/01-pilot`。只复核两件可直接运行 [sealed.py](sealed.py)，不需要另一分支或请求日志。[本次收据复算](receipt.py)还依赖原保管日志。仅在重新获准联网且需续接时才可显式使用 `acquire.py --fetch`，本次无需重取。断点和预算与原日志绑定，已有完整文件只复验。不跨来源补片。

后续若获授权，把本工作树下 `04_月球数据/next_images/` 加到调用进程的模块查找路径，直接导入 `sealed`。函数只接受上述两个 ID。打开前复核两份标签、头部、整件字节数、发布 MD5 和清单 SHA-256，任何不符抛错。返回经验证的同一只读二进制句柄，退出上下文自动关闭。下例只查句柄状态。

```python
from sealed import PIDS, open_verified

for pid in PIDS:
    with open_verified(pid) as stream:
        assert stream.tell() == 0 and stream.readable() and not stream.writable()
```
