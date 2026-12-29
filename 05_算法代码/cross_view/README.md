# 从另一站验证同一条光线上的两个深度

[实验协议](../../06_实验与结果/protocols/E057_异站选择.md) · [逐组结果](../../06_实验与结果/records/E057/) · [共同带宽的动机与限制](../../06_实验与结果/reviews/R266/)

`trial57.py` 加载前序影像及预测，不接收评分。用另一灯的 E042 位姿把各站候选投到对面。每个像素保存原值、T 和 P 备选及三个几何状态。两池的共同模糊依赖该池的两个假设，原值在两池内的相关系数可以不同。`patch57.py` 将同一中心的源相机 X、Y 轴偏移投到两个像面。`patch57.cpp` 在物理平面上取 49 个点，投影是精确透视，模糊核只按中心线性化。设候选中心投影为 u，J 为其 2×2 导数，h 为深度对平面偏移的导数除以中心轴深。切面位移 s 的像点为 u + Js/(1+hᵀs)。插值的四邻均须有效。

高斯协方差用对称半正定平方根 L。对标准正态，每轴取 0 与 ±√3，权重依次为 2/3 与各 1/6。把九对节点经 L 映到像面，相加估计补偿后的灰度。求和节点有限，共同带宽限于模型二阶矩，不等于实测光学分辨率，也没有三维高斯场景的必要性。单测用独立的三维显式坐标、特征分解与 SciPy 线性插值复核 100 个相关值，最大差 2.87×10⁻¹¹ 以内，另测缺测和冲突方向。连续点位上最近格取 floor(x+0.5)。

## 复算

在项目根目录的 py312 环境执行 `python tools/lunar.py reproduce E057 --out local/replay57` 核对公开统计。稠密重跑另需原片与各版本输入，不随库分发。用 MSVC 和 Windows SDK 编译，py312、NumPy 和 SciPy。下例在本目录执行，预先激活 py312。变量指向锁定的 POLAR 11 工作区、E044 的 photo 预测、E049 初始化、E056 双候选，以及新的输出位置。计分前必须封存预测。

```powershell
pwsh -NoProfile -File ./build57.ps1 -Output $build
$lib = Join-Path $build 'patch57.dll'
python check57.py $lib
python trial57.py $lib "$polar/run" $photo $e56 $run
# 核对本地预测锁，记录差异后再进入评分
python score57.py $polar $photo $e49 $run $scores
python archive57.py archive $scores $public
```

重编库可能改变二进制指纹。不同环境的新运行应另行封存，不覆盖本实验锁。原预测只允许从没有完成的分块用 `--resume` 续接。
