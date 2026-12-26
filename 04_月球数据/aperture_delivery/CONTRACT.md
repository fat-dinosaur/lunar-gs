# E022 与 R063 的资格及单次交付接口

本合同先行固定接缝。E020 仅标记同一批封存材料的来源，原试验已经失败。E022 是唯一可另行申请评分的试验。本文不构成准入、审批或读取许可。

## R063 传递资格

- `eligible` 是内置 `dict[str, bool]`，恰好含 `spots.csv` 全部 3374 个 `local_id`，包括为假的键。不接受 tuple、整数 0/1、字符串或 numpy 布尔量。传入顺序不限，不能按轨号或文本自行重排。缺失预测按事先固定的支撑规则给假，不得漏行。
- 上层及 R063 在审查合同内固定支撑规则、六法或十法范围、完整窗清单、预测与数组摘要。资格由各自独立复核已封存的 364 窗得到。交付组件没有图像和预测数组，不能从布尔值反证计算正确。所有方法与分析只交付这一张预先审定的掩膜，禁止第二次领取。
- `eligible_sha256` 是按冻结的 `spots.csv` **数据行原序**组装二元数组的摘要。字段不用文件名，不带表头、BOM、空格或末尾换行。一个布尔值或一条键的位置改变都会改变摘要。
- R063 可独立按下式计算并与 `prepared.target(eligible, registration)["eligible_sha256"]` 比较。`eligible_count` 为真值个数。资格摘要已经纳入整体 `target_sha256`。不另发与其竞争的 tuple 摘要，也不以计数代替摘要。

```python
import hashlib, json

def reviewed_eligibility(spot_rows, eligible):
    keys = [r["local_id"] for r in spot_rows]
    if not (type(eligible) is dict and len(keys) == len(set(keys)) == 3374
            and eligible.keys() == set(keys)
            and all(type(k) is str and type(v) is bool for k, v in eligible.items())):
        raise ValueError("eligibility")
    payload = [[k, eligible[k]] for k in keys]
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                     allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
```

## 总控对接

```python
from aperture_delivery import expected_prereg, prereg, fingerprint

# 只预核公开表、保管元数据和冻结源，不传原件。
prepared = prereg(proof, tables, inventory, journal=journal, manifest=manifest, files=files)
target = prepared.target(eligible, registration)
# 上层独立审查并持久化批次唯一占用。授权摘要从可信记录独立传入。
ready = prepared.bind(eligible, registration, review=review, approval=approval, claim=claim,
                      approval_sha256=approval_sha256, claim_sha256=claim_sha256)
# 唯一占用完成后，上层才可按另行审批的合同供给整批原件。
rows = ready.extract(packets, eligible)
```

`fingerprint(obj)` 使用与上段相同的 JSON 编码。`target_sha256` 是去掉同名键后对整个目标字典算 `fingerprint`。预检摘要、来源摘要、冻结程序、预测批次、准入证据、审查合同、资格、范围都在目标内。合同在目标之前固定，不能包含事后审查报告或目标自身的摘要。

| 字典 | 精确字段及约定 |
|---|---|
| `registration` | `trial="E022"`、`engine="aperture_pair"`、`scope="six"` 或 `"ten"`、`freeze_sha256`、`gate_sha256`、`prediction_sha256`、`review_contract_sha256`、`cases`。前两项摘要为整体冻结和正式人工准入证据，预测摘要为新引擎全 364 窗的封存身份，`cases` 为十对人工证据的有序投影 |
| `review` | `trial="E022"`、`target_sha256`、`review_contract_sha256`、`report_sha256`、`windows=364`、`accepted=True`。独立报告覆盖所有窗及上述资格复核。`review_contract_sha256` 和 `target_sha256` 必须等于目标内同名值 |
| `approval` | `trial="E022"`、`target_sha256`、`review_sha256=fingerprint(review)`、`packet_set_sha256`、`authorized="one_fixed_relative_delivery"` |
| `claim` | `trial="E022"`、`target_sha256`、`approval_sha256=fingerprint(approval)`、`packet_set_sha256`、`consumed=True`。外层须先原子、耐久、排他占用并核对 `claim_sha256=fingerprint(claim)` |

**占用索引是 `prepared.packet_set_sha256`，等于冻结 `archive.csv` 的 LF 字节 SHA-256。** 不用试验号、范围、目标或程序版本作占用键。两个试验共用上限一次，E020 旧入口须保持关闭。纯内存函数只能核验引用关系和当前实例的一次使用，不能阻止跨进程重建或核发真实批准。外层必须在调用前从独立受控来源验证批准及占用，禁止由同一批待验参数自签。任一异常终止，不回滚占用、不补读。
