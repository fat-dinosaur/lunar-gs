# R406　只读转接与复算合同

**先查封存状态。** [封存清单](manifest.json) 对应 54 个工件，另有清单自身。十臂都在同一交接目录。先核文件和 [freeze](freeze.json)，再从保存的八字段读入。算法输入只取 R401 的两份基线、相机、原生表、两眼基线重读及 R384 inputs 的 gray8、rig、core、origins。没有从峰表重做选择。两份基线都在写回后用原 .30 px² 规则重画，对照各自 R401 的四数组逐值相等。深度代理和光度不作为几何真值。

## 调用

在仓库根，以 PowerShell 7 执行。`$CondaExe` 为约定的 conda 可执行文件，`$Export` 为保管者提供的本机 R406 衍生包目录。第一行只读验收，不重启生成。后两行只用人工夹具，不带输出路径。

```powershell
$r='06_实验与结果/reviews/R406'
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/verify.py" $Export
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/synthetic.py"
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/full.py"
```

实际生成机会已使用，禁止清空或重跑。核验由 work82 设当前进程 CPU 亲和与计算线程。实物转接总计 110.48 s，写清单前峰值 482586624 字节，当前进程约 460.23 MiB。一次共享反事实代价 21.44 s，左、右候选联合支撑分别访问 3046516、4457663 个可变核像素对。各臂读写与核验约 7.87 至 9.55 s。哈希为 SHA-256 内容一致性检查，无公钥签名。输出只读，后续运行另建目录。

## 内容和单位

- `camera.json`、`native.npz` 是 R401 原字节。核心为带内 [1184,1696)×[34,418)，核心行列由 `divmod(id,512)` 给出，带内行号加 768 为原图行号。内参和左世界与 R401 完全相同。X 右、Y 下、Z 前，m。原生右列等于左列加 209.059 再减 D。D 是修正视差 px。O 为 native 中 D 有限，H 为其补。右眼固定范围 [18,1905)×[34,418)。不以质量、alpha 或预测稀疏性替换固定域。
- `<role>/seed.npz` 包含 xyz、scale、quat、alpha、gray、id、parent、born。前三者为左相机 XYZ、米制正三轴标准差、局部到相机的主动 wxyz。前五项 float64，后三项 int64。parent 为 −1，born 0/1 指 O/H。全体稠密共 196608 核。`<role>/direct.npz` 的 D、z、source 对各自基线逐值保持，z 为直接中心轴深。sx、sy、slope、tau 是所导出核的条件矩，不是后续训练约束。不要重新调用 pack、改变 O、截视差或把新 slope 强制截到旧初始化范围。
- `widths.npz` 记录 dual、left、tied 的每槽 l、b、t 以 px 计。O 在该文件中是计算占位，必须以 seed 的原行和 direct 的实际值为准。bridge 的 H 用固定 (.08,.90,.08)。`<role>/main_left.npz`、`main_right.npz` 固定为 image、alpha、z 的全带数组及按核号的 mass。仅 alpha>10⁻⁶ 的格有读数，其他 z=0。`check.json` 是审计和诊断，`outcome.json` 汇总所有角色。`shape.quat_rep_deg_mean` 仅用于检查存储表示，不能解释为物理法向转角，主轴的符号和排列可变。
- 在项目代码根已加入导入路径时，用下例读取。独立原生校验通过后才能另行评估设备端。这里没有调用 GPU、模型优化或设备第零步。

```python
import json
from ellipsoid_gs import field, stereo78
k = stereo78.Stereo(**json.loads((root/'camera.json').read_text(encoding='utf8'))['camera'])
state = field.read(root/role/'seed.npz')
k.inspect(state)
p = k.chart(state['xyz'])
```

## 给独立评价者

主比较仅在同一 free 中心族内。free、pin、narrow、edge、bridge、left、tied、dual 的 D、z、xyz、alpha、gray、id、born、parent 均一致。O 还要求 scale、quat 一致。另族 no_anchor 和 no_anchor_narrow 应配对第二份直接表。不得把跨族差解释成形状贡献。两份 `direct.z` 分别作为零渲染成本的几何对手，保留已有正常数与直接中心在同一口径的比较，不从 CPU 重读反算中心。

按[预案](PLAN.md)在既定左域另行检查 H∩R 的 10 mm 命中、未答、O 与整体误差和细节边。评估者用独立的授权和数据口径。需要训练时，另行核对同场编码和原生重启波动，先查对应臂起点是否等价。该交付没有参考掩膜、测量深度、优化器或后续样本。
