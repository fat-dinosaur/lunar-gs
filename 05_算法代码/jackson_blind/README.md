# E014 · JACKSONPK01 双右人工五例门禁

本目录负责匿名预测、封包复验和独立准入判定。**当前可运行的是纯构造测试。** 后面的接入命令供 00 完成合并、冻结和分阶段授权后使用。本文未生成或运行开发例、五个保留例，也未读取真实观测或评分。五例仅检查软件流程，不能据此推断真实测高精度。

## 已核接口与待接入项

| 来源 | 已核对的约定 | 接入前还需确认 |
|---|---|---|
| 01 组 `5fe77df` 的 `04_月球数据/next_sim/API.md`、`handoff.py` 和 `simulate.py` | 每例只交 `image.npz` 给预测。原生右相机按 M1112885551RC、M1112899753RC 排列 | 此版本生成器只开放开发例。五例需 00 单独批准、审计并封存生成版本、抽取和编号对应关系 |
| 05 组 `f1bbcf1` 的 `05_算法代码/jackson_pair/INTERFACE.md`、`solver.py` 和 `sources.json` | 无参 `jp.rt.pair()` 内调用 `jp.solve_pair(cams, lon, lat, strips)`。额外调用 `independent_route(..., result, bounds=...)`，旁证不得改写密集结果 | 此版本缺 `jackson_pair/target.py` 的生产绑定，且 `Identity.check()` 仍调用 `sp.ktotal("ALL")`。接入前须由 05 组适配直接读取器并核实 `load()` 与相机身份 |
| 12 组 `56b2a3b` 的 `04_月球数据/next_orbit/SUPPORT.md`、`support.py` 和 `station_windows.csv` 表头 | `read_windows()` 返回按 `site` 索引的 436 窗字典，匹配 `next_region` 的 `window`、轨号和经纬度 | `2e15aaf` 已提供 `runtime.py`，未改变该表和读取器。主解为 GRAIL、PDS3、v02、`direct`。需同树核文件及上游指定的 Git 历史对象 |

**接入阻断项。** 12 组 `2e15aaf` 的默认 `Direct` 没有 `ktotal()`。已用人工相机复现 05 组 `f1bbcf1` 的 `Identity.check()` 在此处抛出 `AttributeError`。本目录按 `pair()` 实际生命周期检查工作时的双景扫描段及天体数据，退出时确认相机字典、`scan`、`body` 均已清空。05 组的检查也需适配，不能用假计数、切换后端或跳过身份校验解决。12 组另列的 CSPICE 独立核验仍未完成，不能把本目录的接口自检当作该核验。

在同一份合并后的仓库根用 PowerShell 7 运行。不要把不同工作树的包拼到模块搜索路径中。下面的函数使用已激活的 py312 或 `CONDA_EXE` 指定的 conda。如当前终端两者都没有，把 `$conda` 赋值改为本机已安装的 conda 可执行文件路径。

```powershell
$ErrorActionPreference = 'Stop'
$job = '05_算法代码/jackson_blind'
$conda = $env:CONDA_EXE
function Invoke-JacksonPy {
    if ($env:CONDA_DEFAULT_ENV -eq 'py312') {
        & python -B @args
    } elseif ($conda) {
        & $conda run -n py312 --no-capture-output python -B @args
    } else {
        throw '请先指定 conda 可执行文件'
    }
    if ($LASTEXITCODE -ne 0) { throw '阶段失败，请保留现场并停止' }
}
Invoke-JacksonPy "$job/test_synthetic.py"
```

[合成测试](test_synthetic.py)使用构造的平面、坐标、布尔掩膜、相机替身和临时目录。10 项测试覆盖首峰边界、拒判、轨号、同帧盘、十法扩展、图带字段、五例顺序、整包复验与末包损坏。另用人工数组核对过上述版本的 `handoff.inputs`、`solver._extend` 和 `support.Window`。另以替身内核检查了 `2e15aaf` 的 `pair()` 清理流程。19 项求解器源码摘要在当前基线上匹配。尚未联调生产相机、实际窗口表内容、上游生成器或评分流程。

## 放行前冻结

1. 00 记录合并提交、干净工作树、py312 依赖版本、相机核及清单摘要，固定一个 CPU 进程和单线程，禁用 GPU。先复查 01、05、12 的最终提交，不能把上表的接口版本直接当作可运行的整套版本。
2. 在预测前单独保管输入及编号摘要。固定五个互异轨道、排除开发轨、每个纬带的抽取规则和图带与真值的一一对应。预测程序校验坐标、轨号、目录、内容摘要及重复图带对，不能证明抽取无偏、影像朝向或私账正确。开发窗口 `10079-594-3` 只用于 `dev`。
3. [封包程序](seals.py)将本目录五个执行模块、十法包及其锁定源码、相机代码和清单（含 `lock.json`、`inputs.csv`、`index.csv`）、窗口表、三张水平几何表、盘积分代码的 LF 规范化 SHA-256 写入 `prediction.json`。下方预检在依赖齐全后打印源码清单摘要，供 00 独立留存。这个摘要与后续预测包摘要用途不同。未通过即停止，禁止修改清单绕过检查。
4. 固定 [E008 原判据](../double_right_blind/PROTOCOL.md)和[本轮判定代码](gate.py)。全部 5 例一次提交，禁止替换、换峰、补洞、择优复算或按缺测删除失败。程序或身份错误使整包停止。算法拒判有记录、无表面，保留分母。

```powershell
git rev-parse --show-toplevel
git rev-parse HEAD
git status --short
Invoke-JacksonPy -c "import sys; sys.path.insert(0, r'$job'); import seals as s; print(s.sha(s.encode(s.sources())))"
```

## 分阶段命令

各角色在隔离目录中分别执行上面的共同准备，再使用下面的相对路径。`runs/` 已忽略。每个角色只接收其所需文件。例中 `test` 固定为 1 到 5 五个子目录，每个影像目录内只有 `image.npz`，每个真值目录内只有 `truth.npz`，不混入 `checks.json`。`dev` 改为直接指向单例文件所在目录，并另用全新的包、承诺和报告路径，`proceed` 与 `extension_pass` 均为空。

**预测方**在 00 放行输入后执行。`pred` 必须尚不存在。标准输出末行是 `prediction.json` 原始字节的 SHA-256。交付完整预测包，00 在独立位置保管这行摘要，不能用待验包自算值替换承诺。

```powershell
$r = "$job/runs/E014"
Invoke-JacksonPy "$job/predict.py" test --images "$r/images" --out "$r/pred"
```

**验收方**只需要预测包、同版本代码和 00 独立交付的 `prediction.sha256`。摘要文件仅一行 64 位小写十六进制，ASCII 或 UTF-8 无 BOM。读取所有回执和数组，重建支持并重放名义积分，需返回相同摘要和 `verified=5`。该步骤不需要真值或相机运行。

```powershell
$r = "$job/runs/E014"
Invoke-JacksonPy "$job/seals.py" test --package "$r/pred" --commitment "$r/prediction.sha256"
```

**独立评分方**仅在验收完成且 00 另行批准后执行。评分器先重新核验全部预测，再解析真值目录。输出目录必须尚不存在。归档 `summary.json` 及打印的摘要，并保存其绑定的 `cases.csv`、`methods.csv`、`sectors.csv`、`bearings.csv`、`edges.csv`。

```powershell
$r = "$job/runs/E014"
Invoke-JacksonPy "$job/score.py" test --package "$r/pred" --commitment "$r/prediction.sha256" --truth "$r/truth" --out "$r/report"
```

## 输入与判读

- 影像仅有 `if_image`（float32，2×400×5064）、`pid`（两个 Unicode 字符串）、`line0`（两个 int32，零基 0–51824）和 `lon_E, lat_N`（float64 标量）。列 [24,5024) 全有限，其他列为 NaN。第二景行偏为实测减名义。真值只含同一经纬度及 `height_m, spacing_m, row_bias_px`，均为 float64。高程格网 129×129、列东行南、格距 1.5 m、中心 [64,64]，相对半径 1,737,400 m 的参考球。
- `stable_64` 成立才把中心 `windows_64_m` 传给稀疏旁证，否则传空列表。回执 `binding.sparse_geometry` 保留所传区间与 `interpolated`。后者非 `checked` 时四角插值仍属未核，不删除样本。中心区间不证明连续整窗可见，旁证不改变密集搜索、共同域或资格。
- 方法顺序固定为 `plane stereo prior gs inverse joint traditional p_direct p_gs p_inverse`。`fixed` 只作初始支持诊断。`common6` 取有限立体初值、四路更新可用性和原五路非平面定向检查的交集。十法 `common` 再交四个新增高度的有限性与定向有效性。`result.counts.common` 是十法计数，原六法数由 `maps["common6"]` 独立统计。新增高度相对立体初值偏离超过 2.501 m 属接口错误。
- 单例正式合格要求 `status=ok`、存在原选中首峰 `chosen`、首峰中心高程绝对误差 ≤20 m、行偏绝对误差 ≤1 行、`common6` 至少 13,313 格且中心与全部同帧边端点有完整 5 m 名义盘支持。已选首峰误差 >40 m 或 >4 行计危险，后续拒判也保留。**至少 4/5 合格且危险为零**才令 `proceed=true`。十法还需 `common` 达到相同格数和盘支持，单列 `qualified10`、`extension_losses` 与 `extension_pass`，不改变正式判定。
