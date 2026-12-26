# E024　共享平移的前瞻确认程序

本目录只实现[先登记的接口](INTERFACE.md)。正式批由总控另写并冻结 [E024 实施方案](../../protocols/E024_实施.md)。借用 [E019 原程序](../E019/)的保管、评分和测试框架，场景、洗牌、相机、四强全过和硬保护规则保持 E019 原定义。预测不接收历史成绩、种子、组号、中心、材质、真值或平移。三臂都不使用 GS。结论限于指定人工相机、材质和形状分布。

## 估计与验证

1. [model24.py](model24.py) 每次只用一景 `codes, initial_m`。沿用原逐箱反卷积和尺度 1、2、4、8 的联动扫描。原双机平移界各 1/16 m、绝对高度界 4 m。按 [R068 证明](../../reviews/R068/proof.md) 前两节与冻结的 [geometry68.py](../../reviews/R068/geometry68.py) 计算。先解 soft，保留一元孔洞跳越后的端点，再以闭盒和共享约束相交。另作零平移 5 m 扫描，端点各放宽 4 个 1/256 m 刻度。给真实水平平移 $d_0,d_1$，令 $\mu=(d_0+d_1)/2$、$\delta=d_1-d_0$。换坐标后的高程为 $H(i)=t(i-\mu)+\delta$。坡限保证 $|H(i)-t(i)-\delta|\le 1/64$ m，全图只用一个 $\delta\in[-1/8,1/8]$ m。没有使用两参进一步相关性、接触修正或有限模板。
2. `soft` 复现原闭盒动作，`shift_fixed` 保留同一动作字节并重算证书，`shift` 用收紧域重解动作。后两者使用同一分支集合。对两符号、25 个可能中心逐支计算，正上限分支取内盘同向动作和与该支幅度和上限的最小比，存在零上限支则动作须全零。混合符号动作归零。保证是必要条件外包上的保守下界。最远性只针对所列安全约束，端场未必可成像。逐格同向位移与证书有序，有向差改善和过关组数仍需实测。
3. [predict24.py](predict24.py) 在规范化 NPZ 中写初值、两次扫描的包络、三法图和 `cert` 的规范 JSON 字节。上限、扫描、支撑端点均用 1/256 m，分支用符号、x、y，全图行优先。支撑摘要按支逐个追加规范键及有向下端、上端、198 差下端、上端的小端 int32 字节。封盘重算未知中心最小比和嵌套关系，逐字节核对所有重复输入的完整预测。发布预测前保管端从匿名输入重放整批，逐字节核验，调用 [audit24.py](audit24.py) 的匿名审查。
4. 匿名复核改用 E019 的 2⁻⁴⁰ m 可分闭包、显式区间并交集迭代和反号平移参数，逐一比对所有候选的存活、上下端和有向差界。再以原实现检查 soft 动作、上限和分数，以紧边路径复核两次最远解。披露后 [score24.py](score24.py) 比对原 E019 扫描，重生保管材料与原相机积分，核对反卷积覆盖、平面、主副起伏、支撑、D4、趋势、坡限、两次扫描区间并及每级真实分支。水平亚像素移位用 1/65536 m 整数算术及原平面边缘外延核对。重生、闭包和动作检查各有复用的原代码，未作全新独立光学仿真。
5. 每景 1,089 格、198 个有向差逐项检查无越界及无越过真值，另报未保护的 99 个双侧平均差。等亮反号同输入同输出，必须零动作、零保证。所有八景均过硬门才可计票。四强的实际、证书、联合阈值和 H1 至 H3 见 [INTERFACE.md](INTERFACE.md)。先用整数和分数判门，后转展示小数。任一缺失、重放不符、伤害或错误保证均停，保留现场，不补抽、不删景。

## 公开开发复算

以下在仓库根目录、PowerShell 7、单线程 CPU 使用。开发只使用已公开的 `bytes(range(32))` 第 0 至 3 组。两条测试命令的临时目录仅建于本目录下，退出时清理。`--pipeline` 串行运行隔离子进程，分片从相同前缀续写，拒绝漏项、错签和封存后改写，完成整批复核和计分。它不调用正式入口，不查询网络。

```powershell
$C = $env:CONDA_EXE
if (-not $C) { $C = (Get-Command conda.exe -ErrorAction Stop).Source }
$Py = @('run','--no-capture-output','-n','py312','python','-I','-B','-X','utf8','-u')
$E = '06_实验与结果/replication/E024'
$PSNativeCommandUseErrorActionPreference = $true
$ErrorActionPreference = 'Stop'
& $C @Py "$E/test24.py"
& $C @Py "$E/test24.py" --pipeline
```

需保留开发工件时由保管端用 `& $C @Py "$E/custodian24.py" dev`，在 `local/external/E024/dev/` 从 input.json 取 job，进入其 work 目录按下段预测。开发 PIN 取 work/prediction.json 的 SHA-256 小写，回根目录用 `& $C @Py "$E/score24.py" dev $pin`。开发判据全部留空。

## 预测者的离线命令

只移交 work/ 和另行从公开 input.json 获得的 `$job`，在该目录使用上面定义的 `$C`、`$Py`。单进程顺次执行。可把第一条分为多条追加 `--first 1 --last 32`、`--first 33 --last 64` 等，1 起闭区间至全批末尾。正式末尾 512，开发末尾 32。每片仍核全量输入及白名单，封盘和验签只允许全批。只交还 output/ 和 prediction.json。

```powershell
& $C @Py code/predict24.py $job predict
& $C @Py code/predict24.py $job seal
& $C @Py code/predict24.py $job verify
```

## 正式交接和披露后复算

仅供另获授权的总控操作。保管端在根目录使用 `& $C @Py "$E/custodian24.py"` 后接表中参数，正式运行目录为 `local/external/E024/formal/`。每个 REV 取前一阶段公开后含该文件的完整 40 位提交号。各里程碑须单独提交，按顺序保留在同一祖先链上，不能合压。公开主线须能在本地 Git 核验。带 `--published` 的命令仅查询远端 origin/main 和核对本地对象，程序不会提交或推送。

|阶段参数|应公开于本目录的文件及交接|
|---|---|
|`freeze`|freeze.json 覆盖非空总控协议、代码、依据、说明和软件版本。总控先人工核对协议和门槛|
|`draw --published REV0`|仅一次取 32 字节，保留正式目录 draw.bin，只公开 commitment.json|
|`prepare --published REV1`|按承诺生成 64×8，原样重生。公开 input.json，绑定保管清单、匿名输入和 job|
|独立预测|完成上一段命令后回传。work 之外的 draw.bin、vault/ 严禁移交|
|`commit --published REV2`|全批核对匿名结果和分支，公开 prediction.json|
|`disclose --published REV3`|复核封盘、原件和种承诺后，公开 reveal.json|
|回根目录评分|用已公开预测摘要执行下列两行，REV4 为揭示提交|

```powershell
$pin = (Get-FileHash "$E/prediction.json" -Algorithm SHA256).Hash.ToLowerInvariant()
& $C @Py "$E/score24.py" formal $pin --published $REV4
```

正式抽取占用新目录，抽取中断不得重试。后续确定性生成、预测和计分只接受既有相同字节或内容相符的 .part 前缀。中断后在同一冻结和同一主种下重放相应步骤，封盘开始后仅可续封或核验，禁止并发写入、替换与重抽。评分在内存中逐景复核，中断从头重算。目录检查、隔离模式和提交历史不能证明访问权限、首次公开时间或主种随机性，保管端须另保留独立抽取、权限隔离及发布证据。

公开复算者取得完整揭示和一致冻结后，可用 `& $C @Py "$E/custodian24.py" replay` 在 `local/external/E024/replay/work/` 离线重建，用同一 job 重跑预测三步，回根目录用 `& $C @Py "$E/score24.py" replay $pin`。该路径验证内容，发布顺序另查历史。

## 落盘结果

- scores/trials.csv 按匿名号给初值和三臂、真实恢复和证书分子分母、保护与各门。初值无证书，空白不算过。
- groups.csv 逐组四强全过。summary.json 列三口径计数、三对逐组胜平负、净增与组号、三项判据和各层汇总。
- propagation.csv 列逐景扫描孔洞数、三阶段活支、剔除及存活支分母收紧数、真实支上限与真实有符号平移区间。后缀 _256 为刻度或刻度和。holes_fixed 只诊断固定旧动作在孔洞传播后的保证。格点和有向差的增减比较新旧绝对动作，因一倍保护也等于绝对误差改善的增减。lost_y_x_old_new_256 逐项给出改善变小的行、侧列、旧与新有符号差动作刻度，锚列为 16。
- manifest.json 绑定四文件和上游摘要。只有完整清单通过时才可引用结果。
