# E020 双右　纯内存身份预核和相对毫米提取

**仅完成接口与人工验收，未进行真实交付。** 由 [PLAN.md](PLAN.md) 先登记，`a92c74d` 初版后随 [RDR 保管阶段](../eimmart_rdr/README.md) 的最终公开摘要固定来源。包内模块没有数据文件路径、Git 命令、环境变量开关、网络、CLI 或授权状态。导入和取得预登记常量均不打开任何清单、原件或回执。不要用这里的测试或预核替代上层的一次性许可。

## 总控接入

[身份核验](registry.py) 只接受 `trial=E020`、`site=EIMMARTA`、`side=RR`。几何提交 `b7c22a4f4682b3cec7603544239b3305ad25b180` 绑定 `spots.csv`、`edges.csv`，保管提交 `5954b7021d2d39a39b1c01fee380a2941a0a0131` 绑定 `matches.csv`、`archive.csv`。四个 LF 字节摘要已固定。拒绝 E014、E014-C、其他站或侧别、不同提交及临时重算的假凭据。`expected_prereg()` 返回一份新的身份字典，只用于核对，不产生授权。

```python
from eimmart_delivery import expected_prereg, prereg

# 领取前。调用方已有独立冻结的身份、四份公开表字节和目录项长度。
if identity != expected_prereg():
    raise ValueError("unexpected E020 registration")
ready = prereg(identity, tables, inventory)

# 仅在上层实际获准并已耐久占用后。此处不包含任何读取或占用操作。
rows = ready.extract(packets, eligible)
```

| 参数 | 严格约定 |
|---|---|
| `identity` | `trial,site,side,geometry_commit,custody_commit,sha256_lf`，最后一项是四张表文件名到 SHA-256 的字典。预登记与实际审批必须分开 |
| `tables` | `dict[str,bytes]`，键精确为以上四个文件名，无路径。以 Git LF 原字节传入。禁止因重序、转码或裁剪而改写 |
| `inventory` | `dict[str,int]`，来自 `packets/` **全部直属项** 的文件名与字节长度。上层先拒绝链接、目录、非普通文件和冲突，再传入整个集合。不可先用 `*.bin` 筛掉额外项 |
| `packets` | `dict[str,bytes]`，键是窗名，**不带 .bin**。364 个完整不可变包。不得把父层日志当作交付项 |
| `eligible` | `dict[str,bool]`，键为全部 3374 个 `local_id`，严格布尔，缺测也占一行，不准删除键 |

这是对 E014 文件名预核失败的处理。`inventory` 应含恰好 364 个带 `.bin` 的文件名，合计 226,048 B，名称和长度须逐项等于冻结表。`journal.jsonl` 位于父层，不纳入目录。错名、改大小写、额外日志、临时件和缺件会在接收任何包字节前失败。预核没有自行枚举目录的能力，无法发现调用方刻意漏报的目录项。上层应在正式领取时核对同一目录项集合，并负责路径、链接、来源、预测掩膜、耐久单次占用及异常停机。没有修改上层程序。

核验后直接用 `ready.extract(packets, eligible)`。也可显式 `extract(packets, eligible, registry=ready)`，二者相同。模块级函数没有隐式登记或进程全局最近一次预核。不要按旧版只导入模块级函数便传入两个参数，也不要把未经核验的对象作为 registry。内存对象可被同一调用程序复用，进程内代码无法强制防重入或阻止恶意替换，上层消耗标志仍然必要。

## 访问顺序与输出

1. [预核](registry.py) 要求每轨 28 窗、全部 13 轨、883 个不重叠连续帧、3374 个时钟键与实号键一一对应。核经纬精度、登记质量和帧内角度一致性。5648 条同帧、8179 条跨帧有向边逐条核对，分别在每轨精确归一到 1/13。
2. [提取](delivery.py) 先核全部资格、包集合、长度及 SHA-256。即使最后一个包不符，也不能先读首包字段。随后对包括失格点在内的所有提名点核 MET、tick、经纬度、FLAG 和离轴角。任一身份错误会阻止全部相对值访问。
3. 只对合格点读指定槽的有符号小端整数。以窗内原行序第一个合格且有效值为零，使用 Python 整数毫米相减。逐条验证同窗有向边 B−A 保持不变。禁止跨窗拼接，缺测端点没有差值。
4. 唯一输出是原序 3374 个字典构成的列表，字段 `window,local_id,relative_mm,reason`。有效值为整数、原因码为空串。失格、缺省 −1、其余非正值分别为 `prediction_missing`、`radius_missing`、`radius_nonpositive`，对应 `relative_mm=None`。不返回绝对原码、零点或成绩。

## 全人工验收

在工作树根使用 PowerShell 7 和 py312。仅依赖 Python 标准库，单线程。以下命令只运行独立的人造替身。

```powershell
Push-Location -LiteralPath '04_月球数据'
try {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m unittest eimmart_delivery.test_delivery -v
    if ($LASTEXITCODE) { throw 'E020 人工交付测试失败' }
} finally {
    Pop-Location
}
```

[9 项测试](test_delivery.py) 全部通过。虚构全部 364 窗、883 帧、3374 点和 13827 条边，测试在进程内仅以人工摘要替身替换四表身份。未替换的正式摘要拒收人工表。检查错误登记、清单和映射完整性、最后一个未合格点的身份错位、稀疏掩膜全部字段读访问、全失格时零次相对值读、单窗独立平移、缺省和整数极端、1 mm 精度、单点与缺窗零点。人工枚举覆盖规格，不能据此推断真实目录的正式领取结果。正式原件与真实观测未用于这些测试。
