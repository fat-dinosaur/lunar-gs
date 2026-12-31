# R364 · E074 无参考封存与重放

[原预案](../../protocols/E074_冻结场配对.md) · [预测约定](PLAN.md) · [脚本](../../../05_算法代码/ellipsoid_gs/predict74.py) · [独立复核](audit74.py)

## 交接

只传已获准的 A_30 输入包、E073 的 zer 目录、独占的新输出目录。三者下文依次写成 A30、ZER、RUN。输出中不含评分掩膜。指纹以文件完整 SHA-256 为准，`files` 中键相对 RUN，`config.code` 中键相对仓库。不要把外部验收文件写进 RUN，目录内容会校验。首批两个进程必须按顺序分开执行。py312、单线程、NumPy 和 OpenCV 按 [R358](../R358/receipt.json) 的版本。工作目录为仓库根，命令参数替换为本机获准路径。

```text
python -B -X utf8 06_实验与结果/reviews/R364/test74.py
python -B -X utf8 05_算法代码/ellipsoid_gs/predict74.py photo A30 RUN
python -B -X utf8 05_算法代码/ellipsoid_gs/predict74.py field A30 ZER RUN
python -B -X utf8 05_算法代码/ellipsoid_gs/predict74.py replay A30 ZER RUN
python -B -X utf8 06_实验与结果/reviews/R364/audit74.py A30 RUN
```

- `photo` 新建 RUN，输出 `photo.json` 及其绑定的八个文件。首批先将此清单原字节提交到 R364，再允许 `field` 对照它追加输出。`field` 还保留 `field_input/` 的三份 E073 原件和总清单 `predictions.json`，后者原字节提交到 E074。两份清单都含运行时间，新运行不能用来覆盖旧封存。原批验收用后两条命令，均只读。若全新建批，必须另行登记并绑定新照片清单。
- `replay` 重新核对总锁和全部产物，在内存中从头重建照片、候选、斜率和七臂结果，关闭采样观察，与原批核心文件逐字节比对。`audit74.py` 不导入匹配器，复核全图支持、候选来源和逐槽轨迹裁决，另从照片抽查绝对峰、简单斜率及真实采样。未用 R359 静态回放验证连续输出。

## 数据合同

所有密集图均为原裁片 385 行 × 1281 列，不改行列顺序。中心从零起，视差 d = 左列 − 右列，单位 px，未答为 NaN。每臂文件名为名称加 `.npz`，左眼视差统一键 `d`。原件、轨迹与采样值仅在本机。

|文件名主体|含义|
|---|---|
|original|全裁片重新跑的双目解，和历史整幅后裁的双目解分开|
|zer|冻结终态左眼正覆盖正轴深转视差，不强求可投影到右眼|
|photo_zero、photo_simple|纯照片四槽，共用 `photo_bank.npz`。零斜率、裁片双目简单斜率|
|zero、photo、depth、field、ablation|共同五槽，共用 `common_bank.npz`。依次为零、裁片双目、光栅差分、核条件厚度重权、取消该重权|

两份候选文件中 `bank` 和 `usable` 末维是槽，0 为 original，1–3 为绝对峰，4 为 zer（只在共同库出现）。`backup` 是未获胜时使用的原始后备值，无须具备完整 7×7 支持。先原双目，再绝对峰 1，最后才是通过双眼中心投影有效性核验的 zer。不能将 zer 整图与这个后备资格混用。

- 七个重匹配结果另含 `slopes`（归零前、末维为横纵导数、px/px）、`zeroed`（两项共同置零）、`winner`（胜槽或 −1）、`reason`（序号按清单的 `config.reasons`）、`fallback`（仅回退处记 0、1、4，胜出或缺失均记 −1）。`reason` 的 0 至 6 依次是接受、无可用窗、原解无窗、原解无对比、无对比、无合格峰、无足够增益。
- 每臂 `_trace.npz` 的 `mid, peak, estimate, score` 与库同形。依次为中心相关、严格峰资格、试探后的连续视差和罚前相关。不可用槽为 NaN、False、NaN、NaN。已尝试但无充分对比的相关记 −2。按原算法用细化结果判断相对原双目是否跨 1 px，跨峰扣 2/49。同地址按槽序逐次严格比较，不保证简单 argmax 等价。
- 每臂 `_samples.npz` 的 `y, x, slot` 按槽、行、列排序。`xr, right` 的形状为抽中可用槽数 × 4 × 49。原函数计算中心、−1、+1、抛物线试探（不合格时仍复算中心）时记录实际右列坐标及插值后去均值亮度，块内按行优先。仅抽中的槽保存稠密采样明细，表内预算是所有可用槽的实际尝试次数乘以 196。不能由明细倒填候选。
