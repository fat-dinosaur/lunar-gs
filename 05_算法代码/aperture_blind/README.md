# E022 人工双臂配对核验

[调用与角色](INTERFACE.md) · [人工测试和失败记录](INTEGRATION.md) · [实施协议](../../06_实验与结果/protocols/E022_实施.md) · [旧人工核验](../eimmart_blind/README.md) · [新求解器](../aperture_pair/INTERFACE.md)

仅处理两组人工图带。E020 结论不变。程序不抽种、不管理样本、不生成实拍许可。总控独立保管两组种子及文件承诺、核验历史身份与抽样过程、授权揭盲。十例可以共享轨道，不能视为十条独立轨道。

## 重跑软件自检

在本专题工作树或已合并的项目根目录用 PowerShell 7 运行。两条命令不接受样本路径。第二项需要公开的项目代码、Git 历史对象和现有科学计算依赖，仅使用人工相机。两者均不需要任何实际内核。

~~~powershell
$conda = 'D:\conda\miniconda3\Scripts\conda.exe'
$job = '05_算法代码/aperture_blind'
$env:GIT_NO_LAZY_FETCH = '1'
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = $env:BLIS_NUM_THREADS = $env:OMP_THREAD_LIMIT = '1'
foreach ($name in 'test_synthetic.py','test_engines.py') {
    & $conda run --no-capture-output -n py312 python -B -X utf8 -W error "$job/$name"
    if ($LASTEXITCODE -ne 0) { throw "自检失败 $name" }
}
~~~

## 证据链

1. [预测](predict.py) 在独立进程分别绑定 `eimmart_pair`、`aperture_pair`。对整臂先验全部图带，再逐例重读核对摘要。图带、相机、原生起行、稀疏域、400×5064 数组、[名义盘及同帧边](../eimmart_blind/nominal.py) 的检查复用 E020。两臂都必须采用 spiceypy 8.4.0、GRAIL、PDS3、v02、v07 和 CSPICE。进入前空池，处理中 12 核，结束后检查场景、相机及核池都已清空。密集搜索仍用原 ±11 km，64 px 严格包含区间只给旁证。
2. [封盘](seal.py) 读取两份臂包，逐组逐案回放，不读标签。可同时给两份独立臂承诺。每级 prediction.json 约束子级原始字节摘要，案例回执约束图带字节、逐片数组、起行、站心、窗口、首峰、各图和名义盘。组名纳入图带签名，跨臂同一键必须具有相同的完整 binding。资料不符、文件残缺、上下文漂移立即报错。假设检验不符仍封存，以便完整记失败。
3. [盲核](seals.py) 要求独立包外总摘要，以此回放二十份预测。输出 `verified=10` 指配对数。未签收不得向评分进程交付标签。[评分](score.py) 在再次通过全包复验后才解析标签根目录，唯一读取每个键的一份标签并让两臂共享。`dev` 和 `legacy` 的目录契约不同于 `test`，三者均可回放，不能互换。
4. `REPORT/summary.json` 关联臂、组级摘要及配对表。四份组级 `summary.json` 各自关联 `cases.csv`、`methods.csv`、`edges.csv`、`bearings.csv`、`sectors.csv`。拒判仍占分母，无预报的边保留原权和空误差。旧臂和单组没有放行字段。`pairs.csv` 给出各组各键、图和标签摘要、原峰数值及完整峰摘要、状态、支持和资格。每域报告 gained、lost、overlap 和 delta。拒判视为空集。净增格可与丢失格同时存在。
5. `matched.csv` 将两臂在本例本域的掩膜再求交，按每一法分别重算格点 MAE 和同帧直径 5 m 圆盘高差的原权加权 MAE，单位 m。高差统计须所有端点完整，中心可用性另列。没有完整高差时指标留空，不把缺失写为零。差值为新减旧，覆盖率和原域误差仍见各组 methods.csv。这些交集读数不投票。

## 判定与限制

[逐例](../eimmart_blind/gate.py) 固定中心高程差模 ≤20 m、行偏差模 ≤1 行、状态 ok、格数 ≥13313、中心及同帧端点盘完整。十法须先满足六法。一旦原选中峰高差模 >40 m 或行差模 >4 行即为危险，后续拒判也计入。

[总评](gate.py) 的 n 为对数，qualified、qualified10 为新臂两域的合格例数，dangerous 为至少一臂危险的对数，同一对不重复计。各臂、各组另报本身的危险数。按协议要求每对均有原选中峰，两个空峰不能证明有同一个选中峰。chosen 规范 JSON 全字节相等，包含 score 等附加项。十对 status 全同，任何一臂有危险均停止。旁证一致性另报，不改变投票。

- `paired_pass` 同时要求上述身份与安全条件，且六法 common6 至少九对净增格、一对也不减少。`proceed` 另需新臂每组至少四例、总计至少九例合格。
- `paired_pass10` 用十法 common 单独判断上述配对条件。`extension_pass` 还要求 proceed 为真、十法每组至少四例且总计至少九例合格。
- `dev` 和 `legacy` 的四项判定均为 null。程序没有手填计数、重排、重抽、覆写或从部分结果生成总评的接口。存在的输出目录会被拒绝。运行中断保留现场，未产生最终摘要不得签收。

## 冻结范围

源码与配置按 LF 记录，预测、清单和表格按实际字节记录。`sources()` 复用 [E020 清单](../eimmart_blind/seals.py)，再要求两份 E022 协议、此目录五个运行脚本与接口、新引擎运行文件和两份原始清单齐全。旧引擎七个模块、两清单、接口与旧盲核五个运行脚本锁至 `c748176`，新引擎五个模块、两清单与接口锁至 `c216e5e`。核对新 30 项等于旧 23 项加七模块，十个相机依赖相同，两项 upstream 对应原 JSON。清单还绑定在场的两引擎附带 Python 文件，跨阶段应保持同一整合树。独立环境需保留上游相机装配用的公开 Git 对象。不从其他版本补缺，不导入生成端。哈希可核对已承诺内容，一份包本身无法证明种子独立、随机过程、无重试、外部承诺时间或运行环境隔离。
