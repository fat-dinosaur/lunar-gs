# E048　只预置 POLAR 照片与传统初值

[用途登记](../../06_实验与结果/protocols/E048_POLAR.md) · [来源与三份签名表](../../04_月球数据/polar_transfer/README.md) · [E042 接口](../polar/README.md)

## 离线验收

在包含预置文件的工作树根目录运行。首条只用公开元数据与模拟响应，第二条按清单重算文件大小与 SHA-256，不解码照片或数组。未复制本地缓存的克隆只能先做首条检查。

~~~powershell
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$code = '05_算法代码/polar_transfer'
function Invoke-PolarStage {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run -n py312 python -B @args
    if ($LASTEXITCODE -ne 0) { throw 'E048 command failed' }
}
Invoke-PolarStage "$code/test_stage.py"
Invoke-PolarStage "$code/stage.py" verify
~~~

## 从来源复算

限预置，沿用上段变量，使用没有 local/polar_transfer 的新工作树。Windows，Python 3.12.13、requests 2.34.2、NumPy 1.26.4、OpenCV 4.13.0。程序将 BLAS、OpenMP 与 OpenCV 设为单线程，禁用 OpenCL 和 CUDA，沿用 E042 的种子 42。离线测试覆盖白名单、无关成员拒收、错误区间或整包响应、解压长度与 CRC。复算顺序如下。

~~~powershell
Invoke-PolarStage "$code/ranges.py"
Invoke-PolarStage "$code/stage.py" fetch
Invoke-PolarStage "$code/stage.py" prepare
Invoke-PolarStage "$code/stage.py" verify
~~~

[ranges.py](ranges.py) 只检查目录与指定本地头，核对已签入区间表。[stage.py](stage.py) 校验区间表和 E042 原代码散列。fetch 每次只取单个目标流，核对版本、区间、长度、CRC32 与原件签名。HTTP 非 206 或来源不符即中止，无整包回退。prepare 对原件重验签，逐地形独立执行，已有 run 目录时停止，禁止覆盖。不同环境如出现异签应保留差异并停止使用。有缓存时只需离线验收。

## 后续获准采用时的路径

原件在 local/polar_transfer/T12/raw、T05/raw、T06/raw，各目录含 stereo.calibration 和 A_30_L.png、A_30_R.png、A_270_L.png、A_270_R.png。原件目录不交给训练程序。以 local/polar_transfer/T12/run 为例，T05、T06 替换对应目录。已开发 T11 沿用 E042 的 local/polar/run 中下列四个相对路径，无须读其他站。各组独立，文件名相同，不能展平路径。

| 文件 | 约定 |
|---|---|
| inputs/A_30.npz、inputs/A_270.npz | left、right 为 1216 × 1936 的 uint16 校正灰度。valid_left、valid_right 为双线性支撑，roi 为左目固定矩形。K 是 3 × 3 共用针孔内参，baseline_m 是标量基线，单位 m。 |
| predictions/A_30.npz、predictions/A_270.npz | 与对应输入同名。disparity_px 为左减右视差，depth_m 为左目光轴深度。两者 float32，缺失 NaN，不补洞。 |

左相机 x 向右、y 向下、z 向前，像素整数中心 (u,v)，下标 [v,u]。右眼中心 (b,0,0)，z = fₓ b / d。沿用 [E042 固定方案](../../06_实验与结果/protocols/E042_POLAR.md) 的零视差校正、硬件格式检查、灰度映射与 SGBM。仅调用 rig_from_file、rectify、roi、gray8、predict，逐对写包。未运行完整 run、特征统计、跨站位姿或评分。没有 predictions.json 或 eval 目录。下游按 [packs.json](../../04_月球数据/polar_transfer/packs.json) 的地形相对路径验签，不得套用 T11 的散列或硬编码站列表。每盏灯的初值只用本灯照片。若未来方案留出某灯，其输入与初值应一并隔离。封存是流程约定，文件未加密。
