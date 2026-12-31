# 通用立体验证 · Middlebury 2014 固定两图输入

[实验边界与实测](../../06_实验与结果/reviews/R366/README.md) · [来源和使用条件](../../06_实验与结果/reviews/R366/EVIDENCE.md) · [像素原点的证据](../../06_实验与结果/reviews/R366/ORIGIN.md)

这里只提供受限照片入口、相机变换和支持掩膜。只有 `Adirondack-perfect` 可解码。`Pipes-perfect` 和 `Motorcycle-perfect` 仅允许核对几何、散列和 PNG 结构，等待另行冻结。输入不含真值、不接受任意网址。导入和本地验算不会发起网络请求。

## 先使用已有缓存

在仓库根目录，以下 PowerShell 7 例子用 `$cache` 表示调用方获准使用的 MB14 目录，`$conda` 表示本机 conda 可执行文件。请先为这两个变量赋值。本工作树和缓存不必在同一根目录。

```powershell
$m = '04_月球数据/通用立体验证'
$r = '06_实验与结果/reviews/R366'
& $conda run --no-capture-output -n py312 python -B -m unittest discover -s $m -p 'test_*.py' -v
& $conda run --no-capture-output -n py312 python -B "$m/access.py" verify "$cache"
& $conda run --no-capture-output -n py312 python -B "$r/preflight.py" "$cache" --show
```

首条只用合成数据，包含既有 [Rig](../../05_算法代码/ellipsoid_gs/field.py) 的纯几何回环。第二条核对整件与六字段副本。第三条对照已发布的预检摘要，仅第一对会生成中心与宽画布数组。依赖 NumPy、Pillow，Rig 验收需要 SciPy，单独获取才需要 requests。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("04_月球数据").resolve()))
import 通用立体验证 as mb

def read_first(cache):
    pair = mb.load_development(cache)       # 默认宽画布
    rig_kwargs = pair.layout.rig()          # 直接传给 Rig(**rig_kwargs)，长度单位 m
    rows, cols = pair.core                 # 左图名义计数域，切片前务必保留原点
    rgb_core = pair.rgb[:, rows, cols]      # 仅供读入检查，匹配时保留画布上下文
    return pair, rig_kwargs, rgb_core
```

`pair.rgb` 为 `[2,H,W,3]` 的 float32，顺序左、右，RGB 码值沿用 0–255，域外为 NaN。`pair.valid` 为 `[2,H,W]` 的布尔采样支持。没有增强、灰度化、筛点、光度标定或匹配。有效仅表示相应插值所需的源像元存在，不能说明没有遮挡、饱和、反射或弱纹理。若下游算子不能接收 NaN，应在运算前显式传递支持掩膜，不能把填零当成可用照片。

## 图像和三维坐标

1. 校正左光心为原点，x 向右，y 向下，z 向前，右光心为 `(B,0,0)`。B 为基线，源文件用 mm。发布主点保留在 `Camera.cx0/cx1/cy`，`Camera.principal(eye)` 转成数组整数中心坐标。按 cvkit 默认解释给文件主点减 0.5，两眼一起改，来自源码复核，尚未独立证实采集端的像素原点。
2. 对整数中心轴，`uL=f X/Z+cL`，`uR=f (X−B)/Z+cR`。原生左视差 `d=uL−uR`，`δ=cR−cL=doffs`，`D=d+δ=fB/Z`。仅 D 有限且大于零才能恢复有限前方深度。`depth_m(camera,d)` 返回 Z 的米值，不是斜距。文件的主点差与 doffs 在读入时容许 0.002 px 的十进制打印差，计算统一用矩阵之差。发布场景按设计使有效 d 为正，但推广或另裁切后不能据 d 的符号拒判。
3. 对任一眼，先取原生裁切起点 `(a,b)`，再按半像素边界对齐的缩放变换 `u′=sx(u−a+0.5)−0.5`，反变换 `u=a+(u′+0.5)/sx−0.5`，v 同理。起点指缩放前第一个中心，可带小数。主点同变换，焦距乘相应倍率。`Warp.forward/inverse/intrinsics` 支持不等横纵倍率。`PairGrid` 要求两眼倍率一致，不同倍率先把两眼坐标分别反变换。
4. 左右起点为 `aL,aR` 时，`d′=sx(d+aR−aL)`，`δ′=sx(δ+aL−aR)`，故 `d′+δ′=sx D`。行差为 `sy(bR−bL)`。`PairGrid.to_output_d/to_native_d` 变换带符号视差，`project_m/unproject_m` 接受末维 3 或 2 的浮点坐标，后者另需输出轴左视差 d′。不得把两眼同时缩小后的 d′ 与原焦距混用。
5. 给相同主点的正视差程序取 `aR=aL+δ`，`bR=bL`，于是 `δ′=0`，`d′=sx D`。这等价于向右取右原图的采样位置，把右图内容向左移 δ。正号指主点差为正时。输出 d′ 换回原生 d 要先除 sx 再减 δ。`rig()` 已换算基线为 m，不能再把毫米值传入。坐标可逆不代表缩小、平移后图像无损可逆。

## 必须留给右眼的区域

默认左图中心域宽 512、高 384，原图起点 `(⌊(W−512)/2⌋,⌊(H−384)/2⌋)`。左右裁片共享同一左相机方向坐标，不意味着两幅裁片同一列对应同一有限深度点。`center(camera, scale=1, dmax=None, radius=0)` 总在缩放前取上述域，要求缩放后的核心宽高为整数。`core` 记画布内左闭右开 `(x0,y0,x1,y1)`。`pair.core` 返回等价的行列切片。左右各从原图双线性采样一次，不含缩小时的额外抗混叠滤波。

- **优先保留宽画布。** 默认横向包含两眼在共主点轴上的视场并集。左图有时需要左侧无效填充，右图有时需要右侧无效填充。禁止改动右眼原点来塞满数组。先在宽画布上保留候选，再按左图核心计数。主点平移可能使右图最右列失去原图支持。正视差又会使左图靠左点在右眼查询更靠左。两个边界须分别处理。
- **有限预算时。** 只允许使用提前指定的物理近界或算力预算，不采用文件中任何视差范围。若近界为 Zmin 米，则可在模型适用时取 `dmax=sx f B米/Zmin`，近于假设者须单列。给定正视差上限和整数局部支持半径 r（均在输出轴），左添 `ceil(dmax)+r` 列，右添 r 列，上下各 r 行。所需范围来自 `[floor(x0−dmax), ceil(x1−1)]` 再向外扩 r。`dmax=0` 仅用于取得紧凑中心图，不保证所有匹配留在裁片内。该选项只决定画布，不代替候选范围检查。
- **逐点区分三种支持。** `layout.right_support(uv_left,D)` 的 D 为输出共主点正视差，返回 `native`（原图直接采样）、`canvas`（目标在画布内）、`via_canvas`（二次插值依赖的所有正权邻点可用）。不含描述子窗口、遮挡和左眼检查。`layout.right_native(uv_left,D)` 提供单次直接取样的右原图坐标。原图无物理支持不能补救，画布截断则可扩上下文或按原图查询。未答仍留在后续分母。
- **人工反例。** 原图宽 8，左起点 2、宽 5，主点差 1.25。按正确几何，右起点 3.25，右末列需要 7.25，原图最大中心仅 7。左图局部列 4、D=0.5 对应原图右列 6.75，可直接插值。若先做虚拟右图再取列 3.5，会跨入无效的第 4 列。若把右起点夹回 3 又假设同主点，实际 d′=0.25，遗漏 δ′=0.25，深度将变为二倍。见 [test_geometry.py](test_geometry.py)。

## 重新获取的条件

已有缓存直接离线核验，不重取。只有在同范围获准、目标为全新且被 Git 忽略的 MB14 缓存时才用 `access.py fetch "$cache"`。首对通过后，`access.py fetch "$cache" --remaining` 只取其余两对。`--retry-timeouts` 是首次九件结束后的一次有条件补取，见[规程](../../06_实验与结果/reviews/R366/RECOVERY.md)。每次将经过白名单核对的状态追加到缓存里的 `access.jsonl`。图像保留原始字节，标定只保存 `calib.geometry.txt`，禁止把它冒充官方整件。网络请求不跟随重定向，不接受含参考的压缩包，缓存不入库。
