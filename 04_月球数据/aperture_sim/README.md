# E022　双组人工图带的生成和封存

[release22.py](release22.py) 由总控保管。只生成一套十例，两臂按组号、序号和图带摘要逐一配对。沿用 [E020](../eimmart_sim/RELEASE20.md) 的几何、处方和相机。生成器没有算法臂选项，不裁行。密集匹配是否保留全部 400 行由下游实验控制。本目录没有正式种子、正式结果、实拍入口或测高入口。

## 冻结前核对

[selection.py](selection.py) 用原 station_table 逐行核验 364 窗，用原 eligible 取 64 px 内缩后唯一稳定区间严格覆盖 [−4300,3450] m 的 308 窗。排除 9686、6730、1168、8468、8991、2038、7601 整轨。保留原开发键作 population 的排除哨兵，在任何一次洗牌前已经排除。剩余 118 窗按原纬带左闭右开计数。

|纬度区间，°N|1863|3081|4124|4992|7773|8296|合计|
|---|---:|---:|---:|---:|---:|---:|---:|
|[23.59,23.80)|1|2|5|0|1|5|14|
|[23.80,24.01)|6|0|6|0|6|6|24|
|[24.01,24.22)|5|0|5|0|6|6|22|
|[24.22,24.43)|6|0|6|5|5|5|27|
|[24.43,24.64)|6|0|0|13|6|6|31|

**登记差异。** 提交 e2068af 的 E022_实施.md 第 1 项写成 14、24、22、28、29。这里对照 3b1a2b0b 开头的公开站窗表和 E020 原函数。PowerShell 独立筛选也得到上表。应在正式冻结前核正原文的计数。未改纬带、可行区间或轨号。

五带有 102 种互异轨号分配。每种分配将对应的五个计数相乘，再求和得 415,752 种 a 组窗口集合。对每种 a 分配，逐带将选中轨号的计数减一，再对所有互异轨号分配求和，b 组剩 266,520 至 345,611 种集合。计数不含组内输出顺序。原算法逐带洗牌、回溯，抽到各集合的概率并不均等。两组可共享轨号，不能按十条独立轨道推断。

先核验两份独立产生且不同的 32 字节种子承诺。按 a、b 顺序各调用一次 [原 draw 和 population](../next_sim/recipes.py)。b 仅去掉 a 的五个窗口键，保留这些轨道的其他合格窗口。每组五轨互异、五带各一。高度、偏行、地形、太阳、探测器噪声及最终乱序均由同一原函数产生，不增添随机调用。任何失败都须保留，禁止补抽、换种或更换输出目录重试。

## 给总控的接口

从已合并版本的仓库根目录用 PowerShell 7 执行。只允许一个写入进程。下列变量表示总控外持的既定路径及摘要。脚本没有默认种子、默认交付目录或随机种子生成入口。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$Conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$Py = @('run','--no-capture-output','-n','py312','python','-B','-X','utf8')
$Program = '04_月球数据/aperture_sim/release22.py'
& $Conda @Py $Program census
& $Conda @Py $Program self-test
& $Conda @Py '04_月球数据/aperture_sim/test_tensor.py'
~~~

以下是总控合并、冻结并独立登记两份种子承诺后的命令说明。此处未运行。两个 SeedSHA 均取原始字节的 SHA-256。WindowSHA 取 station_windows.csv 原件摘要。FreezeCommit 用包含所需工件的完整 40 位 Git 提交号。若用外持冻结文件，改以文件 SHA-256 传给 --freeze-sha，并在调用前给 Public 数组追加 --freeze 和文件路径，此时和 HEAD 对核。冻结文件内容的业务含义及其外部登记时间由总控负责。

~~~powershell
$WindowSHA = '3b1a2b0ba60d60e918ba1c5877079493eba73f2f4e13979befc5b90fc7ea8fac'
$Public = @('--root',(Get-Location).Path,'--freeze-sha',$FreezeCommit,
            '--windows-sha',$WindowSHA,'--seed-a-sha',$SeedSHA_A,'--seed-b-sha',$SeedSHA_B)
$Dirs = @('--images',$Images,'--private',$Vault)
$Seeds = @('--seed-a',$SeedA,'--seed-b',$SeedB)
& $Conda @Py $Program preflight @Public
& $Conda @Py $Program generate @Public @Dirs @Seeds --confirm-release
~~~

- preflight 只核对外持摘要、来源、支持和可行性，不收种子路径，不抽样。沿用 [release20.binding](../eimmart_sim/release20.py) 的版本核验，继承源码摘要锁定在 c748176。另核验生成程序、相机附加依赖、区域水平表、E022.json 与 E022_实施.md、旧 eimmart_pair 两份原始 JSON、新 aperture_pair/sources.json 中的 upstream_sha256_lf 字段和新 target.py。两臂的完整依赖、求解及评分版本仍需外层冻结。脚本不导入任一预测器。
- generate 先核对上述材料与种子字节，将两个承诺一起写入 private/binding.json，再选窗。采用 E020 的 sim.pair、native 与原 render_native。CSPICE 主解固定 GRAIL、PDS3、bus v02、head v07，核池每组 0 → 12 → 0。若遭中断，仅用相同命令、绑定、目录和种子确定性重放相同处方。已完成的检查点逐字节复核，仅为缺失检查点调用渲染。已有文件不覆盖，仅接受确定性工件的临时前缀。
- 只在两组各五份私有检查点均齐全、两份组清单与总清单均落盘后，才交由原 batch 逐组发布。整个目录树不具有原子可见性。必须等两组发布、写入总 published.json 且 verify 成功，才可交付。总控在外部保存程序输出的 manifest_sha256，下列 ManifestSHA 使用该值。verify 不抽样、不读种子、不开核，不重建缺失文件。

~~~powershell
& $Conda @Py $Program verify @Public @Dirs --manifest-sha $ManifestSHA
~~~

|相对位置|用途|
|---|---|
|images/{a,b}/{1…5}/image.npz|两臂仅收同一份图像文件。每组独立使用原 test 目录规范。|
|private/{a,b}/{1…5}/truth.npz|仅供两臂两组全封盘后的独立评分。各序号目录只有真值文件。|
|private/checkpoints/{a,b}/{1…5}/|图像、真值、checks.json 的私有原检查点。每组上层有 binding.json、manifest.json、published.json。|
|private/binding.json、manifest.json、published.json|总承诺、十例逐件摘要和双组发布完成记录。总清单的 groups.a.cases、groups.b.cases 各含 index、job、image_sha256、truth_sha256、checks_sha256。|

图像仍为 if_image（float32，2×400×5064，科学列 [24,5024) 有限，两侧 NaN）、pid、line0、lon_E、lat_N。双右顺序 M1098408548RC、M1098422839RC。真值仍为经纬度、height_m（float64，129×129）、spacing_m（1.5 m）与 row_bias_px。配对时单独对核每份图像摘要。评分端另核十对原始 chosen 和 status 逐一相同，任一危险首峰即停止。新臂六法共同格数须无一减少且至少 9/10 严格增加，合格数每组至少 4/5、总计至少 9/10。通过后十法按自身共同格与合格数复查同一标准。本包不据此决定投放或另抽样本。

## 评分后的披露与复算

仅总控在两组两臂全部评分封存后执行。ScoreFile 应绑定全部 20 份预测对应的评分。脚本检查文件字节及显式声明，不能自行证明评分完整性、隔离权限、种子独立性或操作先后。

~~~powershell
& $Conda @Py $Program disclose @Public @Dirs @Seeds --confirm-scored --manifest-sha $ManifestSHA --score-file $ScoreFile --score-sha $ScoreSHA --disclose-to $Disclosure
~~~

披露文件须在所有交付目录和输入文件之外。输出含总绑定、manifest_sha256、score_sha256、seed_hex.a 和 seed_hex.b。获准的独立复算可将两段十六进制分别解码为原始 32 字节，在同一冻结版本和单线程环境的隔离副本重放上述流程，逐件比对总清单。不要把十六进制文本当种子文件，也不要把任何私库文件交给预测器。

## 已完成的人工核验

- [11 项测试](test_release22.py)通过。以虚构窗口和固定字节串对照原五例函数，逐组完整处方相同。检查缺参、错摘要、重复种子、禁轨、缺带、不合理路径、版本漂移、披露前置条件、损坏文件和组内乱序。模拟 b3 中断，只重做 b3 及未完成的 b4、b5。模拟总清单落盘后发布中断，续跑未重算图像。使用了原 E020 冻结清单，新旧臂合并文件在该项单测中用替身。本工作树未包含完整 E022 集成，尚未做完整 preflight。
- [人工相机测试](test_tensor.py)采用自造经纬度、地形参数和理想化匀速轨迹。原数组路径与封存路径的图像 NPZ、真值 NPZ 和诊断逐字节或逐值一致。图像 SHA-256 为 73ac2fa2b506f55b10de8d3c13d793541bfd80c9b96b0f5d94a0b09082c0fb78，真值 SHA-256 为 d46c2ff281e49d5b53c685616bbc7be37710f86ce9c3c0499f52ab228bb36f4d。最小条带裕量 129.3178 px，本次峰值工作集 237,604,864 字节。
- 未打开任何正式种子、真实轨姿核、实拍像元或真实测高。人工核验不能证明正式相机渲染必然成功、两臂首峰一致或新臂达到面积门槛。E020 的失败结论保留。
