# 校正双目局部平面匹配对照

C++17 单线程内核，Python 3.12 + NumPy 负责输入与条件循环。E050 的模拟数据还需 SciPy。只接受可信本机编译出的动态库。与外部高斯渲染器无依赖。该对照在[独立高斯包](../terrain_splat/)之外，便于核实哪些改进来自匹配本身。

## E055　冻结面元的局部读出

见[预案](../../06_实验与结果/protocols/E055_邻面选择.md)和[结果](../../06_实验与结果/records/E055/)。在本目录用 py312 运行 `python check55.py -v` 核对窗口、候选、已知平移、单格平票及退化场。重跑需 E042 共同输入、E049、E051、E054 已锁定的稠密文件。下面以变量表示相应路径。输出目录须全新。

```powershell
python trial55.py "$polar/run" $e54 $run
# 独立核对输出 predictions.json 与公开签名后，方可加入扫描
python score55.py $polar $e49 $e51 $e54 $run $scores
python archive55.py archive $scores $public
```

只读取当前 T11 双目对。对应的旧锁须逐字节匹配。重新实现或换平台后如文件指纹改变，应作为新分支登记并单独核对数值，勿覆盖历史记录。全局相机几何和三维面元构造沿用 E054。

## 局部计算

以校正后的左目像素为中心。正视差 d 指向右图横坐标 u−d。用灰度已缩放到 0 至 1 的有效双目和以 px 表示的起始视差。窗口平面参数按半径归一，外层接口的 sx、sy 为对水平和垂直像素的导数，P 表整个面，D 表加性变化，U 二者为零。失效窗口保留原值并标原因。

见[几何和光度模式](../../06_实验与结果/protocols/E050_平面.md)及[数值设置](../../06_实验与结果/protocols/E050_数值.md)。F 对右眼与左眼作差，B 先用左眼预测右眼并精确消去线性系数，C 将左右两向量分别减均值、归一。在没有增益限幅时，B 的内层残差是右向量投到常数和左向量的正交补，分母固定才可与平方相关联。C 的加权残差平方是 2−2ρ，ρ 是同权相关系数。二者空间均值和方差全用固定权重。导数中右眼采样的水平导数带负号，B 的内部增益要投影，C 的标准差也要求导。

## 从源码复核

从仓库根运行。示例用已激活的 py312 和 PowerShell 7，编译器目录可通过 build.ps1 的 VC、SDK 和 KitVersion 参数提供。脚本只在子进程内改编译环境。Linux 等环境可将 plane.cpp 用支持 C++17 的编译器编为共享库，改传实际路径，注意浮点差异。

```powershell
pwsh -NoProfile -File 05_算法代码/local_plane/build.ps1 -Output local/e50/localbuild
$env:PLANE_LIB=(Resolve-Path local/e50/localbuild/plane.dll).Path
python -B 05_算法代码/local_plane/check_plane.py -v
python -B 05_算法代码/local_plane/trial50.py $env:PLANE_LIB local/e50/newrun
python -B 05_算法代码/local_plane/archive50.py archive local/e50/newrun local/e50/newtables
```

E051 的命令为 `trial51.py LIB E042/run E044/run/predictions FRESH_DIR --threads 3`。线程只并行独立方法。预测锁定后评分与训练分进程。不要用替换归档哈希的方式让另一次实验通过。工作区各自选择新的本地目录，不发布动态库、原数据或逐像素状态。

E052 的程序沿用 E051 原双目起点。编译用 `pwsh -NoProfile -File 05_算法代码/local_plane/build52.ps1 -Output local/e52/localbuild`。接着按下列顺序，预测完成先把指纹保存并锁定，才运行评分。E042_ROOT 下已有 run、eval 等目录。评分器核对冻结指纹，在不同编译器上请独立建档对比。

```text
trial52.py local/e52/localbuild/bounded.dll E042_ROOT/run E052_TRAIN --threads 3
score52.py E042_ROOT E049_TRAIN E052_TRAIN FRESH_SCORES
archive52.py archive FRESH_SCORES FRESH_DIR
```

[E053](../../06_实验与结果/records/E053/) 使用 E051 同一库。用 SciPy 搜索锚点，用 OpenCV 计算反向 SGBM。先跑 `check53.py` 和 `check_sweep53.py` 核对规则，预测完全封存、代码与依赖指纹确认后，再将参考交给独立评分进程。最后一步重新归档前须核对本地事后搜索与原始记录的一致性。新数据另行登记，不能覆盖原研究。以下脚本均在本目录。

```text
trial53.py LIB E042_ROOT/run E044_PREDICTIONS E053_TRAIN --threads 3
score53.py E042_ROOT E044_PREDICTIONS E049_TRAIN E053_TRAIN FRESH_SCORES
archive53.py archive FRESH_SCORES FRESH_DIR
```

## 上游面元实验

[E054](../../06_实验与结果/records/E054/) 复用锁定的平面光度评价器。先在已有 py312、NumPy 环境中完成下述测试和预测，将输出指纹独立提交后再单独评分。示例从研究仓库根目录运行。最后两步要有本地参考。命令中的 E042_ROOT 等为输入目录，替换成实际位置。相机参数和逐格几何按实验留在本地，不提交动态库或稠密原件。

```powershell
pwsh -NoProfile -File 05_算法代码/local_plane/build54.ps1 -Output local/e54/build
$env:PLANE_LIB=(Resolve-Path local/e50/localbuild/plane.dll).Path
$env:SURFACE_LIB=(Resolve-Path local/e54/build/surface54.dll).Path
python -B -m unittest discover -s 05_算法代码/local_plane -p '*54.py' -v
python -B 05_算法代码/local_plane/trial54.py $env:SURFACE_LIB E042_ROOT/run FRESH_TRAIN --threads 3
python -B 05_算法代码/local_plane/score54.py E042_ROOT E049_TRAIN E051_TRAIN FRESH_TRAIN NEW_SCORES
python -B 05_算法代码/local_plane/archive54.py archive NEW_SCORES NEW_DIR
```
