# E020 缺口和可选交接接口

目前公开提名 `b7c22a4` 已核齐，详见[提名登记](nomination.md)。仅有 [PDS 格式表收据](format.json)。不能从 `spots.csv` 推出逐光斑 GDS 离轴角，亦不能从 RDR 自己反推作为对照。须在实际查号前交接原来源绑定的 GDS 质量。按查号与元数据合计 30 MB 留额时，整表索引无法同时容纳。[handoff.py](handoff.py) 提供两条按已冻结摘要核验的纯内存接口，供**已有权限的持有方**使用。不扫描目录，不传送源文件，不请求网络。RDR 审查树不会读取其他工作树或其私有缓存。

1. `gds_projection(raw)` 只收 `points4.xy` 已有的八列许可投影，SHA-256 为 `c7a7304c08c8a6412d6c5c34e8a02034f6165dfeb95500c95658ac0328b0e679`。以 MET、亚秒刻度、槽号唯一连接，同时核 UTC 字符串、经纬度和原有质量。返回字典键 `clock_flags.csv`、`clock_proof.json`。表只含 3374 行 `clock_key,flag,off`，顺序与上游完全一致。若用已有生成器，也可按 [E014 的格式](../next_region/clock_check/rebuild.py) 提交带来源、提名和键摘要的公开等价表。
2. `index_projection(raw)` 只收官方 RDR 索引 26,599,300 B，SHA-256 为 `fd25dea6a9f8b4666cc0888d80dc09ae36d5bdb528c117b671a6577c9e4c3e3a`。在完整索引上按每轨全部提名 UTC 要求唯一定位，返回 `locators.csv`、`index_proof.json`，仅 13 行 `orbit,label_url,start,stop` 及来源与摘要。不返回任何原始记录。若元数据预算另计而可容纳官方整表，保管方可直接用锁定整表查号，无须交接此表。

两函数均返回 `dict[str,bytes]`，正文使用 LF。持有方可在其获准位置提交这些派生公开文本，交接相应 Git 修订号。两个函数的真实输入在本次预备阶段均未传入。本接口没有授予其他路径的新权限。
