# 同站双灯的候选选择

[E059 预案](../../06_实验与结果/protocols/E059_同位互补.md) · [实验解释](../../06_实验与结果/records/E059/) · [照片标签](../../06_实验与结果/reviews/R278/)

在项目根用 conda 的 py312（NumPy）运行。公开小表可直接复核计数、误差聚合与判定。完整复验还需要原 NASA Ames POLAR T11 的合法副本，按 E042、E046、E051 复现。输入逐项核对 SHA-256。只对已登记开发场适用。

```powershell
$src = '05_算法代码/paired_light'
conda run -n py312 python -B -X utf8 "$src/check59.py"
conda run -n py312 python -B -X utf8 tools/lunar.py reproduce E059
```

以下路径由调用者绑定，分别为 E042 的 run 目录，E046 的 predictions 目录，E051 的 run 目录与空白本地输出目录的上级。评分时 `$polar` 包含 run 与 eval 两个子目录。

```powershell
conda run -n py312 python -B -X utf8 "$src/trial59.py" "$polar/run" "$e46" "$e51" "$out/run"
conda run -n py312 python -B -X utf8 "$src/score59.py" "$polar" "$out/run" "$out/scores.json"
conda run -n py312 python -B -X utf8 "$src/archive59.py" archive "$out/scores.json" "$out/public"
```

原始登记、预测实现、公布预测散列分别为 `1750afe8`、`6a094be9`、`7ce2994e`。校验在评分前要求发布散列与重跑一致。跨 NumPy 版本或平台可能字节不一致，出现差异先查来源，勿覆盖原锁。

逐项表的 area 为全域 full、双肯定地形 lower、可能地形上界 upper。pair 中 U 按站内并集只计一次，方向指标若需原层，优先 30°，其余两行的原层归各自的灯。U 的原层仅辅助检查，正式方向比较用 30 与 270。M 的并集 MAE 按站等权检查，同时给出逐址合并。方向表按六对等权。汇总中的 q、none、both 等站内机会数只读 union 分支，pair 分支重复计数。

raw、pc 为各起点的原始及单灯平面精修，best 是按参考择优。L、R 依次优先两灯。b、s、g、r、w 按亮度、对比度、水平差分、相关、差分乘非负相关平方选灯。前缀 p 表示选中后用原 PC。M 对 pw 的近解平均。F、H 继承 E046。Xm、Xp、Ym、Yp 表示第二灯整份输入在像平面左、右、上、下移一格，back 为边缘或两灯失解处回退次数。y 方向只用当前带的中间 64 行，不借带外估计。

## E060 原生双灯对照

[预案](../../06_实验与结果/protocols/E060_多灯立体.md) · [结果](../../06_实验与结果/records/E060/) · [R288 十路接口](../../06_实验与结果/reviews/R288/CPU.md)。增加 OpenCV，单线程。先运行 check60.py 检查方向和输入，使用未占用的输出目录。

```powershell
conda run -n py312 python -B -X utf8 "$src/check60.py"
conda run -n py312 python -B -X utf8 tools/lunar.py reproduce E060 --out local/e60/replay1
conda run -n py312 python -B -X utf8 "$src/trial60.py" "$polar/run" "$e46" "$out/run" "$out60/run"
conda run -n py312 python -B -X utf8 "$src/measure60.py" "$polar" "$out/run" "$out60/run" "$out60/scores.json"
conda run -n py312 python -B -X utf8 "$src/archive60.py" archive "$out60/scores.json" "$out60/public"
```

N、D 取两灯精修值中近、远者。N0 取原始视差大的，N1 至 N96 仅在两灯精修视差差大于对应数值时才选近，其余用 M。D4 反向选，edge 见预案。R288 的 post、late 另在 PC 候选上运行得到 pcpost、pclate。原生的拒答保持可查，三套评分共用站内并集。标有 `native_` 的指标只看各自原生有值处，`common_` 是 22 法交集。列名中 edge 的计数只由原视差是否有一个在 64 至 65 px 决定。small、mid、severe 的分组是改后轴深误差的三档，delta 为相对单灯 PC 的 MAE 贡献量，单位 mm。


## E061　双目到秩二面元

两灯独立匹配后合并，只需 E042 影像与标定。评分才加载 E059、E060 既定对照和扫描。下列 $out61 是未使用过的新目录。预测需与封存逐项一致才能评分。轻量复算使用已经公布的表，不执行 GPU。

```powershell
conda run -n py312 python -B -X utf8 "$src/trial61.py" "$polar/run" "$out61/run"
conda run -n py312 python -B -X utf8 "$src/score61.py" "$polar" "$out/run" "$out60/run" "$out61/run" "$out61/scores.json"
conda run -n py312 python -B -X utf8 "$src/archive61.py" archive "$out61/scores.json" "$out61/public"
conda run -n py312 python -B -X utf8 tools/lunar.py reproduce E061 --out local/e61/replay1
```
