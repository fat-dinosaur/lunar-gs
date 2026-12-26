# E012　官方 3DGS CUDA 的单像素高度响应

[预案](protocol.md) · [数值证据](evidence.json) · [原始版本锁](lock.json) · [独立显式方程](../ordered_splats/ordered.py) · [物理模型和推导](../../03_参考文献/显式泼溅复核/结果与复核.md)

本机实测的是 **GraphDeco 官方扩展**。采用原版 Python 包、原版 PyBind 接口和三个原版 CUDA 单元。一个事先选定、已知显式模型预测的人工开发点通过 [2b15a25 的准则](protocol.md)。理想扫描线的高度导数为 0，官方渲染的导数为 **0.04887518**，与官方前向同序差商及显式 PyTorch 反传一致。即使去除背景和总覆盖，导数仍有 **0.05536898**。这个差异出现在给定合成模型与物理参照之间。该测试没有测量地形误差、优化结果或真实传感器响应。

## 结果

零点使用 82 个椭球、两排固定颜色、0.3 px² 低通、AA 关，正排 41 个 z 坐标共同增加 δ。横轴是视差方向。相机右、向下、前向三基底的行列式为 −1。理想扫描线只取 v=0 的光，每条射线与表面的交点都保持在 y=0。按指定固定出射亮度场，物理 C=0.55。官方椭球则混合 y=±0.5 的离散样本。单位为线性亮度或覆盖率，带 d 的列表示每个一致长度单位的变化率。

| 路径 | C | A | N | dC | dA | dN |
|---|---:|---:|---:|---:|---:|---:|
| 官方 CUDA FP32 | 0.53034651 | 0.88641608 | 0.59189734 | 0.04887518 | −0.00037788 | 0.05536898 |
| 显式 CUDA FP32 | 0.53034651 | 0.88641608 | 0.59189734 | 0.04887521 | −0.00037788 | 0.05536900 |
| 显式 CPU FP64 | 0.53034648 | 0.88641598 | 0.59189736 | 0.04887515 | −0.00037791 | 0.05536896 |

[probe.py](probe.py) 把官方 `GaussianRasterizer` 返回的中心红通道直接交给 `torch.autograd.grad`。三行都先取逐核梯度，再用 FP64 求和。若连求和也用 FP32，官方 dC 为 0.0488751866。A、N 及其导数由三个背景的结果恢复。官方与显式双精度六项最大绝对差 9.68×10⁻⁸。背景合成闭合残差分别为 −5.96×10⁻⁹ 和 4.40×10⁻¹⁰。

**分支核验。** 主点官方整幅图分配 240 个核与图块的组合，中心所在图块有 57 个候选，最小相邻中心深度差为 0.00399780。读取反传保存的 [BinningState、GeometryState 和 ImageState](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/rasterizer_impl.cu#L155-L194) 中已写入的区域。中心红色对各核预计算红色的偏导为合成权重，正权重共 28 项。最后有效项在图块序列中位次为 29。记录的透射率 0.1135839298 与双背景之差相差 7.45×10⁻⁹。半径、图块顺序和参与项逐个对照。

| 中心差商步长 | 官方差商 | 相对反传的有符号差 | 正端次序 |
|---:|---:|---:|---|
| 0.004 | 0.04885346 | −2.17×10⁻⁵ | 同序 |
| 0.002 | 0.04895031 | +7.51×10⁻⁵ | 同序 |
| 0.001 | 0.04875660 | −1.19×10⁻⁴ | 同序 |
| 0.0005 | 0.04881620 | −5.90×10⁻⁵ | 同序 |
| 0.006 | 2.72479157 | 跨事件 | 换序 |
| 0.010 | 1.65316761 | 跨事件 | 换序 |

正排第 j 个中心相对负排前一个的深度差为 0.6×0.5−0.8×(0.37+δ)=0.004−0.8δ。第一次正向相交在 δ=0.005。主差商用前两档，较小步长受到 FP32 消减误差影响。所有端点 28 项身份相同，最后两档只有正端改变先后次序。该事实区分纯顺序变化与核进出，跨事件差商不能校验局部导数。中心深度的相交位置由解析式给出，图块和门限只核查离散测试点。

## 诊断与限制

- 仅把世界对角协方差改用尺度加单位四元数传入时，官方六项一致。同色时 dC=−0.00032116 而 dN=3.87×10⁻⁸。两排共同抬升时 dC=0.00046074、dN=0.00136879。说明异色权重变化对主例有贡献，不能仅用总覆盖变化解释结果。
- 中心列第 31、33 行的 C 分别为 0.38238484、0.58987361。翻转 Y 基后交换读出行，亮度差不超过 5.97×10⁻⁸，有效核顺序相同。横纵位置从 0 计。
- 单核位于光心射线，黑背景、白色。FP32 的 1/255 及其相邻值从小到大依次跳过、接受、接受，符合[前向分支](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/forward.cu#L354-L388)。后两者最终透射率在 FP32 下相同，亮度和颜色权重仍能区分。这里没有求门限事件上的高度导数。
- 仅针对固定相机、默认协方差、一次单像素损失以及少量区分机制的控制条件。没有遍历全部分支，未外推到 2DGS、球谐、曝光、有限视场积分或真实月面。没有检验学习过程中高度是否偏移。

## 核验与复现

从项目根用 PowerShell 7。若只审阅数值，标准库即可核查黑白灰闭合、差商、排序和主阈值。离线脚本不依赖 torch，不触发网络、编译或 CUDA。它核查记录自洽性，不能替代重跑。

```powershell
$base = '05_算法代码/official_probe'
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
& $conda run --no-capture-output -n py312 python -B -I -S -X utf8 "$base/audit.py"
```

若需在相同环境重建，先查阅下列许可及环境限制。所有下载、工作副本和编译输出限定在 Git 忽略的 `local/official_probe/`。只使用 [官方主库锁定的光栅器](https://api.github.com/repos/graphdeco-inria/gaussian-splatting/git/trees/54c035f7834b564019656c3e3fcc3646292f727d?recursive=1) 及其 [GLM 子模块](https://api.github.com/repos/graphdeco-inria/diff-gaussian-rasterization/git/trees/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0?recursive=1)。[GraphDeco 许可](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/LICENSE.md) 限制为非商业研究或评估，保留全部本地声明。[GLM](https://github.com/g-truc/glm/blob/5c46b9c07008ae65cb81ab79cd677ecc1934b903/copying.txt) 取 MIT 选项。论文归属见 [Kerbl 等的项目页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)。这里仅提供原创核验脚本和数值，未附来源代码副本、工具或编译产物。

```powershell
# 仅新前缀需要显式抓取。已有本机缓存者从设置 PYTHONPATH 开始。
pwsh -NoProfile -File "$base/prepare.ps1" -Fetch
$env:PYTHONPATH = (Resolve-Path 'local/runtime/verified-gpu').Path
pwsh -NoProfile -File "$base/build.ps1"
pwsh -NoProfile -File "$base/run.ps1" -Name reproduction
& $conda run --no-capture-output -n py312 python -B -I -S -X utf8 "$base/audit.py" 'local/official_probe/reproduction.json'
```

需存在 `46daf5a` Git 对象、py312、验证过的 torch 运行库、下述同版 MSVC 与 SDK、SM 8.9 设备。复跑需换新的英文字母开头的小写名称。离线构建会检查源码压缩包、Git 树和工具链摘要。不要将忽略目录带入 Git。命令中的 `prepare.ps1 -Fetch` 汇总本机实际用过的顺序下载与 Conda 显式包安装步骤，默认关闭。已验证 PowerShell 语法与默认关闭路径，未在第二个空前缀重复下载。已从本地校验缓存完整重编并独立重跑。

## 构建和资源记录

1. Windows x64，RTX 4060 Laptop，驱动 576.28，Python 3.12.13，torch 2.5.1+cu124，VS 2022 中的 MSVC 14.44.35207（cl 19.44.35227），Windows SDK 10.0.26100.0。单进程单路编译，输入为人工构造。
2. 官方 NVIDIA Conda 渠道 cuda-12.6.3 的通用求解遇到依赖冲突。改为锁定 6 个实际编译组件，按官方 repodata 中的 URL 和 SHA256 显式提取，不安装系统 CUDA。逐项核查了光栅器 20 个、GLM 1,529 个 Git blob 和 1,699 个工具链文件。NVCC 等工具未见 Authenticode 签名，本次来源依据为官方 HTTPS、包摘要及逐文件清单。[CUDA Windows 文档](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-installation-guide-microsoft-windows/index.html) 的 VS 2022 表项列出 193x，本机 1944 通过该包自带头文件的 1910≤MSC_VER<1950 检查。没有关闭编译器版本检查。
3. [上游五个单元](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/setup.py) 均未改动。三个 CUDA 单元交 NVCC 12.6.85，架构 sm_89，C++17，默认浮点设置。ext.cpp 和只有主机调用的 rasterize_points.cu 均交 MSVC /TP。保留原版 Python 封装。这里手动编译，不执行 setup.py 的构建流程。CUDA 编译器遇含中文的绝对临时路径曾返回 1，改为在隔离根使用相对 tmp 后成功。首次链接提示 LNK4098，核查五个对象均要求 MSVCRT 后指定 /NODEFAULTLIB:LIBCMT 并重新链接，所有数值均取修正版。仍有 Windows 头文件、未用变量、字符集和整数窄化编译警告。扩展静态链接 12.6 的 CUDA 运行库，与 torch 所带 12.4 共用同一驱动和张量。结论限定于这组实测组合。
4. 进程组提交内存由独立 Windows Job 限制在 2,900,000,000 字节。重编峰值 1,009,491,968 字节，两个最终跑次的较大峰值 1,959,845,888 字节。PyTorch 分配器上限 96 MiB，实测分配峰值 17,283,072 字节，预留峰值 23,068,672 字节。结束时该进程 WDDM 专用 149,737,472 字节，共享 81,788,928 字节，合计快照 231,526,400 字节。此为快照，未量出包含驱动的全程显存峰值。本地目录文件长度合计约 632 MB，含下载、工具链和构建缓存。
5. 预案先于官方数值验证提交。重编后扩展 SHA256 均为 `aa4f5dc922bcd336bea08234e1735ffdb7e09d3e8bc1fdf208ee4fc5458bec67`。初次及重编后的数值记录相同，SHA256 为 `bd48921b492069f8c8413bec920390747e3eca186147f513832ca11f7c9943c2`。随后补记跨事件的成员和顺序区别及 WDDM 旁证，未变更判断规则。两份补充记录完全相同，发布的 evidence.json 按 UTF-8 与 LF 核验为 `a8690b97d1325dc7dbe9359f7b328bb4189b7f91324c472ad475a85a240b618d`。不同平台重编不要求逐字节相等。
