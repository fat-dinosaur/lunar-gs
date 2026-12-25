# E014 保留五例交接

仅供总控在主树、独立放行后执行。本次开发未读保留种子或核，未抽取保留处方，未跑保留样例。原 `5fe77df` 文件和关闭入口均未改。`release14.py` 是单独的保管人入口。授权、评分完结及访问隔离由总控负责，程序只检查明确声明和文件身份。

## 准备

主树需要本提交、原生成器和 `topic/12-tiles` 的 `2e15aaf` 相机接口与完整公开站表。相机私有依赖按该组流程准备。程序只开一次 `next_orbit.runtime.pair()`，限定 GRAIL / PDS3 / v02 / direct，禁止改用开发夹具。项目根须是当前 Git 工作树顶层，使用 PowerShell 7，激活 conda py312。以下相对路径以主树根为基准。

冻结参数两种方式任选其一。`--freeze-sha` 传总控事先保存的 40 位完整 Git 提交号，该提交须已含放行程序、相机和完整窗口表，且是当前 HEAD 的祖先。若使用独立的已冻结文件，改为同时传 `--freeze 文件 --freeze-sha 该文件的64位SHA256`，核对文件原始字节并以当前已提交源码核验。两种方式均检查本机源码与对应 Git 对象、五个固定生成器文件和窗口摘要。文件模式不解释冻结文件中总控自定义的业务字段。请沿用第一次的参数，不随 HEAD 变化更新冻结标识。

严格使用 `04_月球数据/next_orbit/station_windows.csv` 的原字节。SHA-256 为 `572d274a221ff2f6ff9b028bd062bb8047679b978b5f5d250a93e2461e7b708a`。Git blob 为 `98a82035136badd313b21cb423734e5224cabb50`。核对原 436 个窗的有序键、轨号、经纬、支持稳定性和内缩区间。247 窗通过原定条件。程序仅在授权生成入口中把已核验的许可函数绑定到原抽取函数的独立命名空间，不改模块全局状态。五例按冻结的抽取顺序执行，轨号互异、五个纬带各一、排除开发轨。沿用原 `Surface / Albedo / render / support`，不以检查表现换例。

## 生成和续跑

以下 `$FreezeCommit` 由总控填入实际冻结值，不能以临时查询的 HEAD 替代。`$Images` 和 `$Vault` 是可替换的独立目录。首次执行时必须为空或尚不存在。不要将私有目录、种子路径、冻结文件或评分记录挂进预测进程。不要并发执行多个写进程。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Root = (Get-Location).Path
$Program = '04_月球数据/next_sim/release14.py'
$Seed = Join-Path $Root 'local/worktrees/01/04_月球数据/next_sim/raw/seed.bin'
$Images = Join-Path $Root 'local/e014_public_inputs'
$Vault = Join-Path $Root 'local/e014_owner_vault'
$Windows = '572d274a221ff2f6ff9b028bd062bb8047679b978b5f5d250a93e2461e7b708a'
$Common = @('--root',$Root,'--seed',$Seed,'--windows-sha',$Windows,
            '--private',$Vault,'--images',$Images,'--freeze-sha',$FreezeCommit)
python -B $Program generate @Common --confirm-release
python -B $Program verify @Common
```

若用文件方式，将上面的 `$FreezeCommit` 换为事先登记的冻结文件 SHA-256，再在调用前追加 `$Common += @('--freeze',$FreezeFile)`。种子参数只传路径。程序不输出种子、处方、站名、偏行或高度。保管人记录成功打印的 `manifest_sha256`。仅在生成和复核成功后移交 `$Images`，内含 `1/image.npz` 至 `5/image.npz`，只含原五个影像字段。各为独立副本。私有目录保存 `binding.json`、五组原图与真值、检查凭据、`manifest.json`、`published.json`，不得交给算法。

断点后原命令重跑。首先复核绑定和既有完整检查点，只计算缺少检查点的原编号。中断文件只允许恢复为确定性输出的前缀。五份完成后先封存清单再发布图像副本。发布中断时可继续复制缺项。已发布后文件缺失、顺序或摘要不同即失败。即使部分输出存在也不能提前使用。请保留中断和错误记录，禁止改种子、目录或窗口绕过异常。`verify` 不读取种子字节、不抽样、不打开相机，只比对现有文件和封存摘要。指定的原种子路径在核验时仍作为路径边界检查输入。

## 评分后披露

总控独立确认五例均已纳入最终评分记录，保存当时的评分文件摘要和上述清单摘要。仅在此后才可执行下一条。将 `$ManifestSHA`、`$ScoreFile`、`$ScoreSHA` 绑定为实际清单摘要、已封存评分文件路径及其 SHA-256。评分文件在影像与私库之外。核验评分文件只计算字节摘要，不能证明其业务含义。披露文件单独存于保管区，含 32 字节种子的十六进制表示及复算所需绑定，程序不上传。评分结束前不要请求披露。

```powershell
$Disclosure = Join-Path $Root 'local/e014_postscore/disclosure.json'
python -B $Program disclose @Common --manifest-sha $ManifestSHA --score-file $ScoreFile --score-sha $ScoreSHA --confirm-scored --disclose-to $Disclosure
```

## 本次自检

`python -B 04_月球数据/next_sim/release14.py self-test` 仅在本目录忽略区使用人工字节、人工索引和五个占位输出。测试了种子不匹配、第三例中断、恢复部分文件、冻结值变更拒绝、重复调用、评分确认缺失、错清单及图像损坏拒绝。另以 Git 公共表复算数量，使用原公开开发场景和人工轨迹验证新渲染封装，影像及真值数组与 [fixture.json](fixture.json) 摘要一致。主树真实冻结与相机依赖、最终五例产物及评分披露均未执行。
