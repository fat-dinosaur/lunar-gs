# E079 选择后复核中止的只读接入

[验收登记](REGISTRATION.md) · [原协议](../../protocols/E079_分块新增椭球.md) · [选择锁](../../reviews/R396/selection.json) · [失败清单](../../reviews/R396/failure.json) · [失败收据](../../records/E079/candidates.json) · [原盘点说明](../../reviews/R396/README.md)

## 接入前实查

在 `c3eb73e0` 的入口和任务表上，`reproduce E079 --out local/reg79-before` 退出 1，报 `nonempty evaluation split required`，没有生成目录。直接调用原有检查函数复现另一处问题。任务未登记，`scored_folders` 收入 E079，`verify_record` 读缺失的 `manifest.json` 抛出 `FileNotFoundError`。如果整个记录目录消失，原枚举甚至找不到它。开发分组只有 POLAR-11-A_30。不能补造评估分组、成功清单或空表。

先查提交祖先关系及原件差异。`cd6043b9` 双协议、`fe1b7cdf` 驱动及分块实现、`d5c6fbc1` 人工准入、`fe750e55` 选择锁、`c682d57a` 失败清单及收据与盘点脚本、`03b2c0f3` 两份说明均与基线对应文件一致。选择锁所列 25 项公开文件的 SHA-256 全数吻合，构成为原 E078 的 16 项、人工准入中的 8 项及准入文件自身。人工准入仅限当时测试，不能代替完整审计。

## 证据边界

- 原八臂按 keep、guard、ncc、joint、flat、front、color、ncc_raw 顺序选择。128 份候选库、锚和源两项、每臂三个文件，共 154 个选择指纹。重读断点保留全部同名同值指纹，额外有选择锁本身及前三臂各两件，故为 161 项。计入失败清单本身才是 162 项。同摘要不同名的文件不能合并。这里核的是公开清单间的一致性，没有打开清单指向的本机实物。
- 第四臂 joint 在 `birth79.py` 第 139 行的合取判断退出。封存预测与增量预测逐值相等、相对全画布重画最大误差不超过 10⁻⁷ 两个要求中至少一项失败。原 `sparse_equal` 与 `max_abs_error` 均为 `null`。保留未知，不用事后 R397 补填。flat、front、color、ncc_raw 四臂未重读。八臂临时决策、选择预测与三个已落盘视图不能变成正式角色、有效预测或分数。
- E078 在选锚前计数即停。E079 的 46,531,508 是双眼总事件数，单批常驻峰值为 5,777,460。32,000,000 在此约束常驻数。两次退出不可归为同一原因。两者均无合格训练起点，禁止原生第 0 步、训练和评分。

## 接入与反证

`PROJECT.yaml` 只新增 E079 一条 `blocked` 任务。统一入口在枚举计分记录前，无条件分别检查 E078 和 E079。只允许这两份具体合同使用 `verify_abort`，不按 `blocked`、开发分组或缺失文件跳过。两个记录目录都只接受各自原有的 `candidates.json`。普通实验继续走原准入，不继承中止状态。对这两项执行 `run`、`reproduce` 或申请成绩主张均被拒绝。

| E079 固定原件 | SHA-256 |
|---|---|
| `records/E079/candidates.json` | `56ac7b7bc014bdb67964955a22e64805c167d429fe30c6109badee478f2e6b42` |
| `reviews/R396/selection.json` | `0851be7d64e277e31f8ca04f1bc6e179005f9c98262a3a7e63a5b8ef85a5102d` |
| `reviews/R396/failure.json` | `05b0ec6a8ec423148cfe7510c2bce6dac39e29706a34546167b0933c89f8d8d2` |

固定以上三件、25 项选择依赖、原盘点程序与四份说明、人工准入引用的报告，共 34 件。回查上游 E073 的照片包及四项场与相机摘要。公开表可查身份、许可、角色顺序、库号、文件名与摘要、各臂决策分母、两眼计数加总、常驻上限和资源账。无法从摘要重算单核内容、逐臂图像、每项临时决策或真实误差，也没有执行原选择、重读、诊断和训练程序。

[反例程序](test_abort79.py) 仅对内存中的读入结果作替换。逐件改变上述 34 份文件的字节均拒绝。另隔离摘要检查，保留总数却互换两个库的摘要、以 joint 冒充 ncc 重读、按相同内容删去 ncc、补写判据、放行训练或虚构正式角色，均遭拒。另测删除整目录、在记录与 R396 目录加假分数、改分组、伪造成绩主张、让普通任务冒用中止身份。未修改任何原件。

## 单线程复验

仓库根、PowerShell 7，`CONDA_EXE` 指向现有 conda。全新本地输出目录只接收 E077 公开表。两个中止编号的预期结果均为退出 1 且不生成目录。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:OMP_THREAD_LIMIT='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_ADDOPTS='-p no:cacheprovider'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$py = @('run','--no-capture-output','-n','py312','python','-B','-X','utf8')
$dest = "local/reg79-$([guid]::NewGuid())"
& $env:CONDA_EXE @py tools/lunar.py reproduce E077 --out $dest
if ($LASTEXITCODE) { throw 'E077' }
foreach ($file in 'trials.csv','summary.json') {
    if ((Get-FileHash "$dest/$file").Hash -ne (Get-FileHash "06_实验与结果/records/E077/$file").Hash) { throw $file }
}
foreach ($id in 'E078','E079') {
    foreach ($cmd in 'run','reproduce') {
        $out = "$dest-$id-$cmd"
        $log = & $env:CONDA_EXE @py tools/lunar.py $cmd $id --out $out 2>&1 | Out-String
        if ($LASTEXITCODE -ne 1 -or (Test-Path $out) -or $log -notmatch "$id development aborted_" -or $log -notmatch 'training_allowed=false') { throw $id }
    }
}
$a = '06_实验与结果/audits'
& $env:CONDA_EXE @py -m pytest -q "$a/E074/test_registration.py" "$a/E076/test_registration76.py" "$a/E077/test_registration77.py" "$a/E078/test_abort78.py" "$a/E079/test_abort79.py"
if ($LASTEXITCODE) { throw 'audits' }
& $env:CONDA_EXE @py tools/lunar.py report
if ($LASTEXITCODE) { throw 'report' }
& $env:CONDA_EXE @py tools/lunar.py check --light
if ($LASTEXITCODE) { throw 'light' }
```

## 本次验收结果

- `report` 成功，基线范围内 70 个计分记录和 81 条主张。E078 与 E079 分列于计分表外，均明确 `training_allowed=false`。两个编号的 `run`、`reproduce` 四次拒绝都符合预期，未建输出目录。
- E077 正常回放，1,452 行。`trials.csv` 的 SHA-256 为 `3a44f5ef7ceef74c914027135ce4f448deca4a4e8adf87b95810c2bcb885119f`，`summary.json` 为 `7693aa9151e081c8b69ab601ee496ac72025ab35445734b78e61265f9c952a2b`，两者均与归档一致。
- 专项回归共 35 项与 137 个子检验通过，含 E079 新增 9 项。`check --light` 另有 157 项与 29 个子检验通过。这里通过的是公开证据与程序检查。后续实验需独立立案，不能继用这两次中止的候选。
