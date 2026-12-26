# E020 保管前交接

依据 [1daa2c9 交接约定](../eimmart_rdr/handoff.md)，由原保管方用 [handoff.py](../eimmart_rdr/handoff.py) 在内存投影已有的两份逐字锁定资料。核对源长度、列和 SHA-256 后，仅保留以下派生文本。

- `gds_projection` 用 `points4.xy` 的 53,119 行八列受限水平数据，得到 `clock_flags.csv` 与 `clock_proof.json`。只含 3,374 个键的 FLAG 和离轴角，顺序同 [提名](../eimmart_region/spots.csv)。
- `index_projection` 用 [PDS 官方索引](../next_rdr/metadata_requests.csv) 的 26,599,300 字节，得到 `locators.csv` 与 `index_proof.json`。按全部目标时刻唯一定位 13 轨。

公开索引和原水平查询均来自已有副本，本步额外传输零字节，未触及 RDR 记录、影像、相对半径或旧交付包。只准按 [预案](../eimmart_rdr/protocol.md) 绑定并进行查号与字节保管。不得据此作开发、评分或更改窗选。
