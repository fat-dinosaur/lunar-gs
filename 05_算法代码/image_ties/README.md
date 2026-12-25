# E007 局部影像对应和相对行偏差

适用对象为预先粗对准的局部正射图。输出逐点对应和相对行偏差诊断。**整块重复纹理即使通过反向检查，也能产生整行假峰**。未用实景和测高数据，不能直接写回相机姿态。

## 调用

将仓库内 `05_算法代码` 加到 Python 搜索路径。示例中 `lines` 为右图各粗预测的原生行号。

```python
from image_ties import match_pair, line_offset

ties = match_pair(reference, target, centers_xy=centers, initial_xy=guess,
                  parallax_xy=parallax, line_xy=line_motion,
                  radius=9, search=(6, 4), method="affine")
fit = line_offset(ties, line_coord=lines, at_line=lines.mean(), trend=True)
if fit["accepted"]:
    bias = fit["offset_px"] + fit["slope"] * (lines-fit["at_line"])
    predicted_xy = centers + guess + bias[:, None]*line_motion
```

- 两图为二维线性灰度数组，最短边至少 8，缺测编码为 NaN。窗口含缺测、越界即拒绝。位置按 0 起算像素中心，x 为右向列，y 为下向行。中心形状为 (N,2)，默认自动布点、步长 16。其余向量可为 (2,) 或 (N,2)。`initial_xy` 是目标减参考的粗位移，搜索半宽以它为中心按列、行给出。
- 主视差单位向量 e 由 `parallax_xy` 归一化。l = `line_xy` 为右图原生行号增加一行时在工作图上的带符号位移，保留尺度。n=(−e_y,e_x)，r=`delta_xy`−`initial_xy`。返回 `target_xy`、`delta_xy`、`parallel_px`=e·r、`cross_px`=n·r、`line_gain`=n·l 和 `line_px`=(n·r)/(n·l)。若 ‖l‖≤1e−10 或 |n·l|<0.25‖l‖，可保留对应但行偏差不可用。主方向角误差 θ 会将沿轴位移 d 泄漏约 d sin θ 到正交分量。
- 先查 `accepted`、`reason` 和 `line_available`。无效位移为 NaN。`confidence` 用峰值、峰差和可用的往返、曲率信息排序。`cross_sd_px` 由局部法方程逆阵及残差估算。两者均未经概率校准。
- `line_offset` 用 Cauchy 权重拟合常数，或在 `trend=True` 时拟合一次变化。默认横坐标为参考 y，处理推扫图时应传右图原生行号。默认至少 5 点，趋势至少跨 6 行、有 3 种行号，内点至少 60%，MAD 换算散度不高于 0.25 行。输出检查 `accepted` 后使用。正偏差加到右图采样预测，改正观测右图坐标则减去对应量。两图共同存在姿态误差时无法单独归因。示例只示范预测项，未利用对应点反演高程。

## 方法和复核

`zncc` 对整数零均值归一化相关峰做分轴抛物线修正。`gated` 拒绝边界、峰值 <0.62 和距峰至少 2 格的候选与主峰分差 <0.060 的情况。`translation` 在同一粗峰上迭代求位移和局部灰度比例、偏置。`affine` 再加入沿 e 的局部位移梯度，使窗口内坡度引起的线性形变能被单独估计。采用双侧同样的无预滤波三次 B 样条平滑采样、中心衰减权及 Cauchy 残差权。拒绝法矩阵病态、显著变形和往返误差 >0.4 px 的点。详细阈值见 [实现](ties.py)。

[协议](PROTOCOL.md) 7fafae5 → 代码 35009de → [开发 3](develop.json) d12d2c8 → [复核 9](verify.json) 72fc075。解析纹理含平移、平滑形变、行漂移、移动暗区及负例。2×2 子像元平均后用 σ=0.65 px 高斯模糊，非平坦场景加 σ=0.0075 的独立噪声。复核 9 的 269 个有效点统计如下，误差单位为工作像素，常规负例共 288 点，暗区中心 19 点。单块内相邻点相关。

| 方法 | 受理 | 端点平均 / P90 | 正交 / 沿轴绝对均值 | 端点 >0.5 | 暗区受理 | 负例受理 | 行误差达标组 / 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zncc | 269 | .2157 / .4011 | .0936 / .1716 | 8 | 19 | 216 | 5 |
| gated | 257 | .2047 / .3673 | .0901 / .1610 | 4 | 2 | 0 | 5 |
| translation | 257 | .0915 / .2315 | .0255 / .0835 | 0 | 0 | 0 | 6 |
| affine | 257 | .0646 / .1577 | .0103 / .0624 | 0 | 0 | 0 | 6 |

两组均达事先门槛。完整法与 gated 共同受理 257 点，正交绝对平均误差在开发中为 .01030 对 .06010，复核为 .01032 对 .09012。完整法复核中置信度最低、最高四分位端点均值分别为 .09497、.00966。常规负例没有触发任何方法的整图行偏差输出。

单列的反例让纹理每 13 行重复、真实偏差 13.42 行，局部搜索只到 ±4 行。复核两方向分别输出约 .421、.423 行，每块 36 点均受理，散度不到 .01 行，实际错约 13 行。相干错峰无法靠聚合这些单峰或局部散度发现。需要另行保留跨窗候选和独立区域证据。

单 CPU 线程，NumPy 1.26.4、SciPy 1.17.1。开发与复核用时约 6.68、7.59 秒。复核后新增接口测试发现小图自动布点可能报负维错误，改为返回空点集。试验始终显式布点。下列命令运行 6 项测试，并用 [回放脚本](audit.py) 核验源文件摘要以及除时间、版本外全部结果，浮点绝对容限 1e−8。已回放通过。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -m pytest -q -p no:cacheprovider '05_算法代码/image_ties/test_ties.py'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python '05_算法代码/image_ties/audit.py'
```
