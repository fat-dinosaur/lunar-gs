# E014 单次交付的内存接口

本目录只提供下层计算与人工测试，没有正式批次入口。上层负责核准、冻结预测与证据、持久化一次性登记、原件路径、内存隔离和评分。本模块不授予读取权限，不替代一次性登记，不输出绝对半径。仅在上层完成全部门禁后才可调用。当前只用公开表和人工帧测试，没有打开任何真实原件或执行评价。

## 接口

将 `04_月球数据` 设为包搜索根，导入 `from next_delivery import extract`。导入时[固定索引](registry.py)按完整提交及 SHA-256 读取四个公开 Git 对象，核齐 436 窗、1,015 帧、3,148 键和 10,749 条边。提名与边来自 `4d0dadb`，实号、质量和原件摘要来自 `411c75d`。不需要访问数据目录。要求上述 Git 对象在本地完整可用，缺失时停止。公开评分回放不应导入本模块。

[extract(packets, eligible)](delivery.py) 只处理内存，严格要求两个普通字典，键与值均按内置类型检查。

- `packets` 是所有 436 个窗口编号到不可变 `bytes` 的映射。窗口编号取 [archive.csv](../next_rdr/archive.csv) 的 `window`，每窗 256、512 或 768 B。调用者不能指定偏移或摘要。
- `eligible` 使用全部 3,148 个 `local_id`，对应[光斑表](../next_region/spots.csv)的轨号、时序与槽号。仅上层确认 fixed 位置已有预测的点允许为 `True`，其他为 `False`。不接收整数 0 或 1。
- 返回与光斑表同序的 3,148 行普通字典组成的列表。每行仅含 `window`、`local_id`、`relative_mm`、`reason`。前两项为原字符串，缺测保留位置。每窗以原行序首个允许且有效的光斑为零点，返回整数毫米。单个有效光斑为 0，整窗无有效值则全为缺失。任何缺键、多键、类型、长度、摘要、身份、质量或边差核验失败均抛出 `ValueError` 并停止整批，不返回部分结果。

| 条件 | relative_mm | reason |
|---|---|---|
| 无已核准的 fixed 预测，不访问相应半径 | `None` | `prediction_missing` |
| 允许读取且原始码为 −1 | `None` | `radius_missing` |
| 允许读取且为其他非正值 | `None` | `radius_nonpositive` |
| 允许读取且为正值 | 半径减窗内零点，允许零或负数 | 空字符串 |

## 核验顺序与单位

1. 先检查两个键集合及全部字节长度、SHA-256。最后一份摘要失败也不得解码第一帧。
2. 再复核所有提名键，包含无预测者。轨号、时序、实号、窗口和槽号由固定表相互确认。二进制只核对 MET、tick、经纬整数、FLAG 和离轴角原码。经度对 3,600,000,000 取模，纬度按原值比较，单位均为 10⁻⁷ 度。FLAG 与离轴角必须等于[已通过的投影](../next_rdr/matches.csv)，质量掩码 0x4ff 结果为零且离轴角原码 ≤698。任意失败均阻止全批半径读取。
3. 最后仅对 `eligible=True` 的提名槽位读取 `RADIUS_i`。采用 [PDS LOLARDR.FMT](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/label/lolardr.fmt) 的小端有符号 32 位毫米整数。槽号从 1 起，帧内零基偏移 40i+8。依据已提交的[格式断言](../lunokhod_rdr/labels.py)、[格式核验记录](../lunokhod_rdr/audit.json)与 [E014 同摘要收据](../next_rdr/metadata_requests.csv)，格式表为 26,916 B，SHA-256 为 `62855a2463d09e53a198cf06ccb22726d20ca5999a872da02bb93e290688505f`。−1 是格式缺失码，其他非正值沿用[既有防护](../lunokhod_rdr/score_memory.py)。正整数的编码范围为 1 至 2,147,483,647 mm，并不保证所有正值均具月面物理合理性。没有另设实测分布阈值。
4. 使用整数直接相减，避免单精度舍入。对 4,202 条同帧边和 6,547 条跨帧边逐条检查。有两端时核对相对量 B−A 等于原始整数 B−A，任一端缺失时保留缺失状态，不用 0 替代。只返回相对量表，不返回绝对值、边值或分数。

## 人工验证

[8 组测试](test_delivery.py)使用全部公开键与自造帧。仅在测试作用域内固定人工帧的专用摘要，并检查与原件摘要无交集。覆盖无效名册、末窗与末键漂移、解码偏移及顺序、整批无预测、单有效点、零高差、±1 mm、整体平移、全部有向边和无 I/O 约束。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m unittest discover -s '.\04_月球数据\next_delivery' -v
```
