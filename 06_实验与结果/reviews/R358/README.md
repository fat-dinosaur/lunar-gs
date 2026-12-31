# R358　同一套绝对候选，换入不同视差斜率

[原方案](PLAN.md) · [实现锁](LOCK.md) · [匹配器](../../../05_算法代码/ellipsoid_gs/match74.py) · [全图入口](pilot.py) · [人工例](synthetic.json)

这个前测回答两个工程问题。能否让纯照片法、冻结场的简单读出和外来斜率共享足够强的候选？能否让它们在相同取样次数下出全图结果？实拍阶段没有几何参考，也不选评价区或重训。准确性和高斯贡献留待独立验收。

## 给 E074 的接口

从根目录把 `05_算法代码/ellipsoid_gs` 和本目录加入当前进程的模块搜索路径。`image` 和 `view` 为获准的 E073 A_30 输入包及 zer 终场 `adaptive/final_view.npz`。`external` 为外部斜率数组。仅调用照片法时，在读取场之前结束即可。

```python
import cv2
import match74 as m
from pilot import photo_pair, frozen

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
inputs, fb = photo_pair(image)
photo = m.photo_candidates(*inputs)
d0 = photo.candidates[..., 0]
s0 = m.robust_slopes(d0)
photo_zero = m.match(photo)
photo_simple = m.match(photo, s0)

g = frozen(view, fb)
bank = m.with_field(photo, g)
common_zero = m.match(bank)
common_photo = m.match(bank, s0)
common_simple = m.match(bank, m.robust_slopes(g))
result = m.match(bank, external, details=True)
d, counts = result.disparity, result.counts
```

- 灰度和视差均为 H×W。左右同一校正行，列 u 向右、行 v 向下，像素中心从 0 起。实拍 H=385、W=1281，对应原满幅数组 `[408:793,326:1607]`。亮度为 12 位 DN 除 4095 再开方。只使用相机有效标志。原双目是裁片内按旧参数计算的 SGBM，无效为 NaN。原流程整幅匹配后裁切会多用片外照片，二者不能直接等同。若主控已有统一合法的原双目，可用 `photo_candidates(*inputs, original=d0)`，这会改变试验输入，须全臂重新封存。
- 视差 `d=uL−uR`，单位 px。合成图是左相机轴深 Z，换算 `fb/Z`。仅取有限正深度、0<α≤1。`field_disparity(z, fb, alpha)` 和 `robust_slopes(d)` 可单独使用。斜率数组按 `[v,u,0:2]` 顺序给 ∂d/∂u、∂d/∂v，单位 px/px。无效应两项同时 NaN，检测到任一非有限或绝对值和超 0.75 时整对置零。`zeroed` 逐点标出回退，显式零斜率不算回退。
- 纯照片库前四列依次是原双目和三个相隔至少 3 px 的正相关峰。共同库只追加冻结场视差，不能改前四列。`candidates` 保留所有原值，`usable` 是各槽与斜率无关的采样许可，`backup` 是未通过更新时的统一全图读出。重复中心仍按原槽计费，平手取先到槽。第五列不决定其他候选的搜索区间。
- `match` 默认返回 H×W float64 全图，未答为 NaN。`details=True` 时另含 `winner`（从 0 起，−1 表示退回 backup）、`reason`（与模块 `REASONS` 顺序对应）、`zeroed` 和计数。若原双目有效，退回即原值；缺失时先用第一绝对峰，再用可投影的场原解。计数中的 filled 包含后备补答，不能解释为可靠的新对应。

## 几何、预算与原解保护

在横纵各取 9 条对称截线上，用端点均值一致性检验和中位绝对偏差筛掉跨层或互相矛盾的差分，详见[锁定参数](LOCK.md)。该估计可直接用于照片视差或合成深度换算的视差。没有把高斯尺度当作误差条。

在视差 D 处，左窗 (i,j) 对应右图 `(u−D+(1−du)i−dv·j,v+j)`。各槽完整左窗加共同右窗包络，故换斜率不改变参与匹配的地址。越界即保守禁用该槽，不能通过临时删除低分邻点提高相关。每可采样槽固定 49 点 × 4 次，先采中心与 ±1，再用严格峰的抛物线顶点复算，无峰仍按中心复算计费。若原解存在但中心窗不完整或方差不足，保原。与原解差超过 1 px 时减去 2/49，再与原中心相关及其他候选比较。这条保护规则可能保住错误原解，不能保证正确点不受损。支路内仅匹配预算相等，前端生成、斜率计算和外部模型成本另计。

## 预报和实测

**人工斜面推翻了主预报。** [解析夹具](fixtures.py)直接在左右射线处计算连续灰度，生成时不调用匹配器。预定内部 25,536 个点，原双目答 9,728，缺 15,808。缺失较多与合成图宽 512、SGBM 保留起算边界有关。下表的绝对召回只看三个照片峰能否在 1 px 内命中，未借原双目或场解。人工提供的准确斜率只作机制测试。

|固定输入|绝对召回|零斜率 MAE px|准确斜率 MAE px|准确斜率超 1 px|
|---|---:|---:|---:|---:|
|平移 100.25 px|100%|0.03874|0.03874|0|
|斜率 (0.12,−0.08)|100%|0.12113|3.30351|1,134|

[事后逐槽核验](diagnose.py)在同一斜面的相同地址复查，几何和输入未改。这 1,134 个错误全部在原缺失集。每个位置都有可采的 1 px 内候选，但经整形、严格峰判定与亚像素读出后，落在 1 px 内的合格峰为零。三槽分别被错选 36、821、277 次，均非后备值。原峰是在不整形窗口上选取，斜率改变了邻近代价曲线。当好候选不再位于局部峰顶，只要别处出现合格峰，它就可能被远峰替换。**保留候选不等于保留其竞争资格。** 错误常量场追加后 MAE 为 3.30779 px，原照片槽仍全部一致。边界、掩膜洞、周期等峰、非有限和越限斜率、候选暴力复算与分块一致性均通过。[测试程序](test74.py)将预报失败记入结果，不会据此另选参数。

**实拍只检查接口。** 先于输入读取固定 `1b1b1e4d` 假设、`63a587f6` 细则、`df6f30cf` 模块与人工结果、`3b5b2469` 全图程序。Windows 峰值计量空载自检发现句柄截断，`fefe711e` 修复后才读照片。一次预测，见[存证](receipt.json)。分别保存原双目、照片候选和斜率、场原值和斜率及五张重匹配结果，八个文件在本机，保留全 493,185 格。单进程峰值工作集 355.04 MiB，绝对候选约 2.34 秒，照片和场梯度分别 1.77 和 1.24 秒。计时不含导入和文件写入，单机一次，无测速结论。

|臂|作答|原缺失补答|原答发生数值变化|斜率归零|匹配秒|
|---|---:|---:|---:|---:|---:|
|photo_zero|462,954|166,311|258,760|0|12.44|
|photo_simple|462,954|166,311|255,496|231,807|11.74|
|common_zero|464,937|168,294|259,339|0|15.31|
|common_photo|464,937|168,294|256,503|231,807|18.81|
|common_simple|464,937|168,294|247,922|124,005|15.62|

纯照片两臂各采样 319,321,436 对，共同三臂各 401,556,764 对。原双目 296,643 个已答点都仍有解。共同支路还有 28,248 格未答。场简单斜率臂有 5,862 个原答地址因共同包络不足保原，9,624 个因无严格峰回退。归零含无视差、弱支撑、跨层、分歧或越限，覆盖包括后备解。这里没有实拍召回率或正确率。后续请在固定地址上单列原答保护、原错纠正及补答风险，尤其复核有近候选却无有效峰的情形。不能据合成反例推断实拍优劣。

## 复算

在本树根运行，`$py` 指向获准的 conda，`$photo`、`$view` 分别指向上述两个已核文件，`$out` 为受忽略的本地新目录。无须网络和显卡。原接收包可只运行 check，并将本地清单与仓库 receipt.json 的文件散列逐项比对。跨环境时耗和内存可能有差别。

```powershell
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENCV_OPENCL_RUNTIME='disabled'
$r='06_实验与结果/reviews/R358'
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/test74.py"
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/diagnose.py"
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/pilot.py" predict $photo $view $out
& $py run --no-capture-output -n py312 python -B -X utf8 "$r/pilot.py" check $out
```
