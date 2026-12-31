# 接口、复算与成本

## 一次写回

只交付人工验证过的 CPU 入口。可被后续获授权的集成程序调用。调用方先将 `05_算法代码/ellipsoid_gs` 加到本进程的导入路径。`field.Rig` 要求校正后的共同内参、正基线、左光心坐标，长度 m，视差 d=uL−uR，单位 px。双目灰度须与旧场同亮度域、同曝光假设、同一有效整幅画布、完全可用且在 [0,1]。不支持把无效处填成零后当实测。这里没有实拍预处理、独立曝光参数或允许使用真实资料的授权。

```python
import field
import numpy as np
import permit81_birth as birth
from pathlib import Path

def once(k, left, right, initial, fresh_npz, limits, birth_step, next_id):
    updated, report = birth.insert(
        k, np.stack((left, right)), initial, limits=limits, method="permit",
        budget=4, point=.040, edge=.020,
        step_number=birth_step, first_id=next_id)
    with Path(fresh_npz).open("xb") as f:
        np.savez(f, **updated)
    disk = field.read(fresh_npz)
    for name in field.KEYS:
        assert updated[name].dtype == disk[name].dtype
        assert updated[name].tobytes() == disk[name].tobytes()
    return disk, report
```

- `initial` 是 `field.read` 所得非空八字段，其中浮点数组为 float32。XYZ 在左相机系，三轴为标准差，主动旋转 wxyz。新增行按批准顺序接在旧行后，parent=−1。step_number 和 first_id 缺省为当前最大值加一，有剪枝历史须由调用方提供全局未用编号与出生步。
- `limits` 由相机先给定。小盲样用 (48.,88.)，人工大场用 (48.,396.)。锚与预算是本次调用的共同起点，所有已接纳动作相对它保护。**再次调用会建立新起点**，不能串接多次调用并宣称仍保护第一次的承诺。旧色动作只存在于 retint 对照。返回日志中的 `reason=birth` 和 `uid` 才是新核，弱证据拒绝仍保留提名信息。
- 本接口输出几何、材质和谱系，没有优化器、梯度或 DGR 场。要接训练器，需要另建新增参数状态，检查编码前后、裁剪阈值和两眼读数，独立比较同起点重启。没有执行 GPU、真实训练或几何外部验证。

## 复算

仓库根目录 PowerShell 7，`$CondaExe` 为指定 conda。第一行运行独立端点与大键测试、双峰例及固定盲清单。其内部用同一解释器顺序启动生成、预测、计分进程，在 R394 临时目录复算并核对原指纹，不改旧产物。第二行单测人工大场，时间与峰值不要求逐字节相同。

```powershell
$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$r='06_实验与结果/reviews/R394'
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/replay.py"
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/stress.py"
```

需要保留场时，使用三个未存在的人工目录。预测不接收真场路径。只有锁与提交版本相符才计分。若环境改变，源码行尾、线性代数和 NPZ 字节可能改变，不能覆写锁来消除差异。

```powershell
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/blind/make.py" $generated
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/predict.py" "$generated/inputs" $pred
& $CondaExe run --no-capture-output -n py312 python -B -X utf8 "$r/score.py" $generated $pred $reports
```

`$pred/02_permit.npz` 等是完整八字段，`*_log.npz` 的 trace 为 JSON 的 UTF-8 字节，不用 pickle。全批 80 份场、日志、硬例和五份数值表在本机逐字节重放一致。

## 单线程实际预算

[八例记录](lock/cost.json)中 permit 共 3.44 s、post 2.07 s、prefix 3.48 s、grid 3.57 s、flat 3.65 s、ncc 1.34 s。峰值 72.82 MiB，时间含各自重复获取公共锚与整场重验，不含落盘。prefix 为归因仍计算完整允许集，只用第一段，不据此推断优化过的单段程序耗时。各臂候选机会相同，计算量不同。

[压力测试](stress.py)实际运行 13,580 个合成窄核、1281×385 双眼、2 个锚、3,972 个合法候选。主臂 9.35 s，两项都因四组证据弱拒绝。另在晚像素、存量同深、多核非空处强制试加，亮度、W 和共同有效矩的两眼增量与独立全场最大差均小于 10⁻¹⁴。[峰值 218.79 MiB](stress.json) 包括生成与独立渲染，不能据此估计大场已成功增核或密集宽核性能。重放还检查 158124 与 158125 一带、跨眼、最大名次和溢出异常。

设 P 为双眼像素，N 为旧核数，A 为一个锚全部候选足迹命中数。对旧核两次有序流扫，按候选深度记录即时透射与后景，空间随 P、N 和 A 增长，不存旧场逐像素全部事件。当前单锚 A 上限 200 万，越界抛异常，未自动减少菜单。逐锚重新排序和全图逐个撤核的成本随接纳数增长，先验证较小预算。该代理没有验证大量同时接纳的吞吐。
