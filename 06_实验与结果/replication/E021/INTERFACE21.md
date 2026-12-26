# E021 流程接口登记

基线 `0aa6a25`，正式 32 组、13824 窗，开发只用 `bytes(range(32))` 的前 1–4 组。`HERE` 是本目录，`HOME` 是工作树 `local/04_训练输出/E021`。独立登记后实现，仅做开发小测。本次不产生任何正式种子、正式批或评分。

## 评分方约定

在 `score21.py` 将同目录加入模块路径，使用 `-I -B` 启动。调用方另行实现统计与写分。以下导入和参数名固定。

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from custody21 import HERE, HOME, ROOT, verified_rows, frozen
from common21 import METHODS, intervals, encode, sha, put, require

# folder 形如 HOME/"devA"、HOME/"evaluation" 或 HOME/"replayA"
for key, record, truth in verified_rows(folder, input_pin, seal, dev):
    hulls = intervals(record)
    cert = record["v"]["dual"]
    group, case, arm, m = (truth[k] for k in ("group", "case", "arm", "m"))
```

- `input_pin`、`seal` 是精确 input.json 和 work/prediction.json 的 SHA-256 小写十六进制，`dev` 是 bool。函数核对输入、承诺、封盘、全部 A 重算和 B 证书、两树重放与逐项观测绑定，再按五位 ID 顺序交付。正式须完成公开揭示。评分方应穷尽迭代后才发布结果。
- `record` 顶层恰为 `input_sha256,v`。哈希输入是小端 float64 的 y、z、eps 紧密串。`v` 恰含 `a_inflated,a_pair,a_shared,dual,joint`。前三项按 A.comparisons 原序，`dual` 是 B.certify 默认主法的完整 JSON（含 `mode="affine",interval,inflated,gain,status,cuts,version`），不另跑 B 差分。`joint` 仅取 A 共享与 B 主法闭交，空交报错停止。所有区间均为两个数的 JSON 列表。
- `intervals(record)` 返回有序字典，键顺序 `METHODS=("a_inflated","a_pair","a_shared","b_inflated","b_main","joint")`，其中两条 B 数据分别来自 dual.inflated 与 dual.interval。`truth` 完整沿用 [揭盲接口](../../../04_月球数据/psf_affine_worlds/README.md)，含 group、case、base_case、arm、g、b、level、d、eps、m、17 点数组和 metadata。短窗取 `[8-m:9+m]`。
- `common21.encode(obj)` 返回排序紧凑 ASCII JSON 加 LF 的 bytes，`sha(bytes)` 返回小写十六进制，`put(Path,bytes)` 只写新文件或确认相同内容，`require(condition,message)` 失败抛 ValueError。`custody21.frozen()` 返回完整登记 bytes。

## 命令与门控

所有入口均为 py312 的 `python -I -B` 后接脚本路径和以下参数，线程数 1。总控隔离工作区只带 work，不带父目录的 custody、input.json 或源码库。分片可由总控在同一 work 中调度互斥编号。

1. `custody21.py dev devA 1` 建立 HOME/devA。正式按下列顺序，`custody21.py freeze` 固定源文件与环境到 HERE/freeze.json，缺 `score21.py` 或 `06_实验与结果/protocols/E021_实施.md` 必须失败。`custody21.py commit FREEZE_PIN` 只接受总控已提供的 HOME/draw/seed.bin，写 HERE/commitment.json。先独立固化承诺，再 `custody21.py formal COMMITMENT_PIN`，生成 HOME/evaluation。无抽种命令。
2. 输入阶段生成 folder/input.json 和 folder/work/job.json。正式另写 HERE/input.json，须先固化再预测。input.json 含 `dev,groups,private,image,job,seed_sha256,freeze,commitment`，`job` 为 job.json 摘要。预测只用该 job pin 和隔离 work。
3. `work/code/predict21.py JOB_PIN predict WORKER WORKERS` 按五位 ID 升序切片 `[WORKER::WORKERS]`，0 起、最多 8 片，可续跑。独立调度进程核验匿名请求，只向隔离解算子进程逐条发送 y、z、eps。每条输出在 work/output/ID.json。`work/code/predict21.py JOB_PIN seal` 核对完整人口、A 重算、B 独立验证、闭交与重复请求一致性后生成 work/prediction.json，`predictions` 是 ID 到输出文件 SHA-256 的映射。
4. 正式 `custody21.py publish INPUT_PIN SEAL` 核验后复制封盘到 HERE/prediction.json，先独立固化。`custody21.py reveal INPUT_PIN SEAL` 核验后写 HERE/reveal.json，其中 `seed_hex` 为事前已承诺的 32 字节种子。开发无需发布和揭示命令。评分始终使用上面的 verified_rows。
5. 离线 `custody21.py replay REVEAL_PIN replayA` 只从公开揭示和固定代码在 HOME/replayA 重新生成输入并比对正式登记，不使用原运行目录。按第 3 步重建，封盘必须与原 SHA 相同才允许按 `dev=False` 复验。所有正式登记文件的独立提交与可信 pin 传递交由总控。
