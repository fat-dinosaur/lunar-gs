# E022 双右人工配对接口

基线 `c748176`。仅 E022 人工配对，沿用 [E020 人工盲核](../eimmart_blind/README.md) 的输入数组、相机、首峰、拒判、同帧边和支持口径。冻结及运行由总控负责。不得据此进入实景。总控的 [实施协议](../../06_实验与结果/protocols/E022_实施.md) 合入后如有分歧，以该协议为准，先消除分歧再冻结。

## CLI 契约

以下为从合并后的项目根目录启动的四种独立进程的参数。保管方使用单线程 py312、`python -B` 和全新地址。所有路径均只传给所属角色。示例中 `PKG`、`IMG`、`TRUTH`、`PIN`、`REPORT` 彼此独立。每条命令前加相同的解释器和 `05_算法代码/aperture_blind/` 脚本路径前缀。

~~~text
predict.py test --arm old --images IMG --out PKG/old
predict.py test --arm new --images IMG --out PKG/new
seal.py test --package PKG
seals.py test --package PKG --commitment PIN
score.py test --package PKG --commitment PIN --truth TRUTH --out REPORT
~~~

- `test` 是唯一候选。`IMG/{a,b}/{1,2,3,4,5}/image.npz`，独立 `TRUTH/{a,b}/{1,2,3,4,5}/truth.npz`。按组 a、b 和数字次序核对，不重排。两臂使用同一个 IMG，两个进程互不读取对方的结果。每臂一次相机上下文，先验全部图带，再逐例复核和预测。
- 另可把所有步骤的 `test` 一致替换为 `dev` 或 `legacy`。前者直接在 IMG、TRUTH 下各有一份相应文件，后者仅在 `1..5` 下各有一份。内部组名分别为 `dev` 和 `legacy`。两种诊断均不产生放行结论，不得拼入 test。
- `old` 对应 `eimmart_pair`，`new` 对应 `aperture_pair`。两者都用 `eimmart_orbit.runtime.pair()`，同一主解和旁证。每臂输出 `PKG/臂/组/序号/{receipt.json,maps.npz}`，并在组和臂目录分别生成 `prediction.json`。预测末行是臂级文件 SHA-256。保管方另存，可在 seal.py 同时提供 `--old-commitment OLD_PIN --new-commitment NEW_PIN` 复核。
- `seal.py` 校验双方、封 `PKG/prediction.json`。末行由保管方单独存到包外 PIN，使用 .sha256 或 .txt 文件，单行 64 位小写十六进制，无 BOM。`seals.py` 独立复核整体指纹及两臂全部回执，不接收真值。总控须另核保管账上的文件摘要并确认可揭示后，才能运行 `score.py`。评分再次完整验包才访问 TRUTH，每个标签只读一次，共享给同一键两臂。
- `REPORT/臂/组/` 各有 E020 五表和 `summary.json`。臂各有汇总。`REPORT/pairs.csv` 逐例记录原首峰和面积差等证据。`REPORT/summary.json` 的 schema 为 `E022.paired.synthetic.1`，含 `n, qualified, qualified10, dangerous, proceed, extension_pass, paired_pass, prediction_sha256` 和下级证据摘要。`score.py` 末行是该总评的 SHA-256。只从已验包重算，不读外填汇总，不生成额外放行文件。
- 预测、封盘、盲核和评分均需同一份整合源码，含两套引擎、源码锁和 E020 的 23+10 份依赖，以及 E022 实施协议。无缺项回退。角色目录严格枚举，额外文件、链接、重复、顺序或身份不符均停止，不覆盖、不补抽。保管方独立负责抽样承诺、独立种子、a 后 b 的无重试抽样和历史诊断身份，本程序不接收种子。

## 待验证预案

每组只准 1863、3081、4124、4992、7773、8296 六轨中的五条，五带各一。跨组可复用轨道，不复用窗。两臂按原文件哈希、逐条影像、起行、站心、窗口、次序和稀疏搜索域严格配对。chosen 完整记录和 status 逐对精确比较。六法以 common6 为主，十法以 common 作扩展。每域增格至少 9/10 且无一减少。新臂本域须每组至少 4/5、总计至少 9/10。两臂任一危险原选中峰即停。十法不得补救六法。配对假设失败仍保留原表和全部失败计数。开发只做自造数据、替身相机、边界与损坏回归，不读取正式批或生成任何有效凭证。
