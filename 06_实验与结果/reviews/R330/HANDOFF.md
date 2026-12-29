# R330　交换格式与本机复核

[实测](README.md) · [训练、场和左右眼交换摘要](report.json) · [CPU 投影摘要](cpu_projection.json) · [表与本地文件核验](audit.py)

## 本次文件

以下位置相对于本次专树根目录。训练图在 `local/r330/scene/images/{left,right}.png`，相机、位姿、初始点在 `local/r330/scene/sparse/0/`。其余产物均在 **`local/r330/main/`**。下表列终版，将 1201 换成 1、601 即得到其余两帧。SHA-256 复核涵盖三步共 24 件输出。

|相对 main 的文件|含义|SHA-256|
|---|---|---|
|`point_cloud/iteration_1201/point_cloud.ply`|官方全参数场|`9cab4ed986b59f4e76b7cffadcdb942d36241898e6b645b25cd36d1ec83cbcf9`|
|`field_1201.npz`|标准几何、DC 灰度、谱系|`8f9396011b1b6e78032a40789c43984aeb7d505ae24e1c213fcf37a5a9187f77`|
|`eyes_1201.npz`|左眼和右眼方向灰度|`7a6b05a5f69efedbd26bcb488ef4a3eaa1ee16eb0ad3fda9e4d32034db537d9d`|
|`lineage_1201.npz`|同步行的原始索引谱系|`03f7cad76856db0d43bcd178556881c5f1d93c81e0b297cc567ca2bcf00db1c7`|
|`render_1201_left.npy`|官方左眼 RGB，另有同名 PNG|`6211fc0e4f448beae65278ab1550ec00b4b05a2acb9d6e56946079dcd021cc3d`|
|`render_1201_right.npy`|官方右眼 RGB，另有同名 PNG|`12c9f8afca09ca985cedd131187d73facd790996bba4e6cfcfc77444ef3b67a9`|
|`cpu_projection_1201_left.npz`|CPU 左眼测深|`7051d2c3b309096b51dfa513447acda0b83bd91da79ebac46e00dc1e809c104a`|
|`cpu_projection_1201_right.npz`|CPU 右眼测深|`cab4719897435f46e6e165732aeeba0c64ffa8ef7c1cea70419d74f47357c409`|

### 场与颜色

- [独立解析](field.py) 仅接受本次小端、每顶点 62 个 float32、三阶存储的 [GraphDeco PLY](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/scene/gaussian_model.py#L239-L314)。中心已经是米，三个尺度存自然对数，透明度存 logit，四元数须单位化，法向占位列不能用作地形法向。其余系数按数字顺序排列，DC 与三个通道各 15 个高阶系数拆开。存储阶恒为 3，实际活动阶依次为 0、0、1。原版 load_ply 默认升到 3，重载先核未用高阶全零，再显式恢复当时的阶数。
- [转换](convert.py) 的 `xyz[N,3]` 是左相机坐标，`scale[N,3]` 是三条正标准差，单位均为 m，`quat[N,4]` 是单位 wxyz、由局部主动旋转到左相机，`alpha[N]` 和 `gray[N]` 是 [0,1]，以上均 float32。`gray` 取每通道 $0.5+0.2820947918\,f_{dc}$ 截断到 [0,1] 后的均值，可直接喂给固定灰度对照。`id,parent,born` 为 int64 一维数组。初始点按 PLY 行序从 0 编号，parent=−1、born=0；新生点在发生时记父 ID 和迭代号。分裂删除父体后，父 ID 可能不再出现在存活集。[验收器](export.py) 从逐次加入和删除记录独立重放，对照三帧行序与 ID。
- `eyes` 同序提供 `gray_left[N]` 和 `gray_right[N]`。按相机指向中心的单位向量求球谐并逐核截断后平均，首两帧等于 DC。末帧相对 DC 的平均绝对差左 0.003810、右 0.003891，两眼之间平均绝对差 0.000441。若总控要做同一灰度模型的对照，应选 `gray`；要保留两眼外观差别，可分别换成对应眼的方向灰度。**精确复现原图用 PLY 和官方渲染。** 上游按通道先截负值，合成后再截上界，末帧每眼各 36 个核至少一个通道超过 1，预先逐核截断会丢失信息。原始浮点渲染为 [3,385,1281]，可视 PNG 已量化。

### 测深用哪一个数

本次 GPU 留存了原版 RGB 与 PLY，没有单存 GPU 的 inverse depth。`cpu_projection` 是 [独立 NumPy 实现](project.py) 从同一 PLY 按 [DGR 固定源码](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/forward.cu) 的中心相机、16×16 分块、透视协方差、0.3 px² 低通与前向遮挡顺序重算。使用固定双目位姿和原版居中主点 (640,192)，没有再移到标定主点。CPU 采用双精度，数值截断在核边界可能与 CUDA 有差异。

设从近到远合成时，像元在第 $i$ 核前透过率为 $T_i$，二维响应乘核不透明度并封顶 0.99 后为 $a_i$，实际贡献 $w_i=T_i a_i$。忽略小于 $1/255$ 的响应，首次将透过率降至 $10^{-4}$ 以下的核及其后续均不入账。$z_i$ 为该核中心的相机轴深。输出各为 [385,1281] float32。

|键|定义|单位|
|---|---|---|
|`alpha`|$A=\sum_i w_i$，合成覆盖|无量纲|
|`invdepth`|$D=\sum_i w_i/z_i$，对应上游未经归一的逆深度累积|1/m|
|`depth_m`|$A/D$，归一化逆深度的倒数|m|
|`mean_m`|$\sum_i w_i z_i/A$，加权平均轴深|m|

无覆盖处前两项为 0，后两项 NaN。不能直接以 $1/D$ 代替轴深。最终帧左右眼各 493,185 个像元均有正覆盖，覆盖率中位数 0.98981 / 0.98853；`mean_m−depth_m` 的像元均值分别为 0.18727 / 0.19433 m。混合深度没有唯一表面解释，不能按扫描误差事后择优。末帧独立合成 RGB 对原版每通道 MAE 左 2.66×10⁻⁷、右 2.28×10⁻⁷，最大差 0.00118 以内，三帧双眼共六图没有一个像元超过 1/255。该核验约束投影、排序与着色的一致性，不等于验证了逐像元深度，更没有用外部真值测量准确率。

## 复算步骤

在本次专树根目录使用 PowerShell 7，默认 CPU，既有 GPU 运行已经结束。只读公共核验不需照片，末尾加 `--local` 时逐一匹配本次本地文件。`Export` 和 `Project` 仅重验或在缺件时生成相应派生物。原始记录保持不变。

```powershell
$d='06_实验与结果/reviews/R330'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B -X utf8 "$d/audit.py"
pwsh -NoProfile -File "$d/run.ps1" -Stage CPU
pwsh -NoProfile -File "$d/run.ps1" -Stage Export -Name main
pwsh -NoProfile -File "$d/run.ps1" -Stage Project -Name main
```

专树按 `local/worktrees/<专树>` 布置，需既有同级 `dec29-polar/local/polar/run/inputs/A_30.npz`、`photometric/local/official_probe/objects` 和项目 `local/runtime/verified-gpu`。上游依赖未缓存时，另经授权和许可核对后可用 `pwsh -NoProfile -File "$d/fetch.ps1" -Fetch` 按散列恢复所用部分，不安装软件。原 ZIP 路径超时后改为逐件读取固定提交。CPU 验收包括实图和人工 PLY、三项错误注入。若重新分配 GPU，另用一个全新输出名，以下命令在该前提下串行调用单卡训练、第二进程重载、CPU 导出和投影。

```powershell
pwsh -NoProfile -File "$d/run.ps1" -Stage All -Name rerun -Allocated
```

默认 `main` 已封存，不能再用同名发起训练。训练以 840 MiB 为 CUDA 分配器上限，显存不足、输入不符或规模超过 18 万即停止。全量训练日志与本地模型均不入库。短程仅一次训练，重载一致性已经实测；独立重复训练的位级一致性未知。
