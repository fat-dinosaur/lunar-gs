# EB01　调用契约

[评分函数](bounds.py) 只使用 Python 标准库，可直接按路径加载。函数本身不读写文件、不修改输入、不依赖全局实验状态。其内嵌键权表由 [几何核对脚本](geometry.py) 与事前指定的两个公开 Git 对象逐边校验。**只供已获授权且遵守盲态顺序的评分程序调用。** 以下示例完全使用人工常数。

~~~python
import importlib.util
import json
from pathlib import Path

path = Path("01_基础知识/edge_bounds/bounds.py")
spec = importlib.util.spec_from_file_location("eb01", path)
eb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eb)
b = dict.fromkeys(eb.KEYS, 0.0)
gs = dict.fromkeys(eb.KEYS, 0.0)
ref = dict.fromkeys(eb.KEYS, None)
report = eb.edge_bounds(b, gs, ref)
result = report["all"]["caps"]["5"]["service"]
assert result["gain"] == [0.0, 0.0]
assert result["gs"] == [0.0, 5.0]
js = json.dumps(report, allow_nan=False)
~~~

## 输入

三个参数类型均为 dict，恰好覆盖 KEYS 的 1266 个字符串键，例如 8155/81291/3。数值单位米。每项只接受内置 int、有限 float 或 None。拒绝 bool、数值字符串、NaN、无穷、键缺失或多余。两法同一键同时给值或同时 None，参考独立允许 None。空值只表示未交付或参考不可用。调用前上游须自行拒绝 JSON 重复键，普通 dict 已无法恢复解析时被覆盖的项。

## 输出

顶层 schema 为 EB01，unit 为 m，direction 为 b_minus_gs。正增益有利于 gs。all 用原冻结权重，orbits 下以字符串轨号如 8155 为键，组内按本轨原权重和 1/8 归一。每组均含下列字段。

| 字段 | 含义 |
|---|---|
| points、delivered_points、known_ref_points | 点总数、共同交付点数、参考已知点数 |
| frames、edges | 原帧数、同帧原边数 |
| coverage | delivered_known、delivered_unknown、refused_known、refused_unknown 四格，每格有边 count 和原分母下的 weight。两端均交付才算交付，两个参考都有值才算已知 |
| caps | 字符串键 1、5、20 代表绝对高差误差的截断米数。每个阈值内有 service、latent、latent_point 三个模型 |

service 对双方共同拒判的边各计损失 C。latent 对拒判边每方法潜在损失允许在 [0,C] 自由补全。latent_point 要求每法每个拒判键仅补一个有限实数，所有相邻边复用该值。三者对有交付的未知参考键都要求两法和每条相关边共用一个实数。各模型包含下列字段。

| 字段 | 含义 |
|---|---|
| b、gs | 两法各自的风险范围 [下端, 上端]，各自端点未必同时可达 |
| gain | 共同参考下配对增益的锐界。两端均可达，允许集合如上 |
| edgewise_gain | 放开不同边之间的缺测耦合所给的配对增益外包。对 latent_point 也放开拒判键的跨边一致性 |
| one_bad_frame | 每轨至多一帧参考可全部自由变化，保留预测、支持和原分母，重新对配对增益求锐界 |
| one_bad_frame_free | 进一步允许每轨至多一帧所有边的配对增益任取 [−C,C]，包括原拒判边。用于整帧损失都不可信的较宽情景 |
| identified_gain | 精确增益只含一点时返回最近浮点数，其余为 None |
| strict_sign、one_bad_frame_sign | 对 gain 和 one_bad_frame 的精确符号分类。gs 表示下端严格正，b 表示上端严格负，tie 表示两端均为零，其余为 undetermined |

边权使用整数倒数与共同分母 92736。按传入 float 的真实二进制值精确计算，无法补回上游舍入掉的十进制位。风险与增益端点以 binary64 向外舍入，覆盖率用最近浮点数。即便精确增益只有一点，报告的上下端仍可能相邻。**用 identified_gain 是否为 None 判识别，用符号字段判严格排序。** 极小非零值可能在最近浮点表示中变为零。
