# E022 人工通过后才可发放的影像作业

[接口与冻结字段](INTERFACE.md) · [回执和分域资格](../aperture_image/SCHEMA.md) · [独立人工汇总核验](paired_gate.py)

本目录不采集原影像、不签发授权、不写原 E020 目录或测高交付标记。未获 E022 新授权和成对人工检验通过时只能做公开源码核查与替身测试。程序的 SHA-256 校验依赖总控独立保管的承诺，不能证明签发人的身份。

## 可无原件执行

从仓库根用 PowerShell 7 和 py312。`$C` 为已有 conda.exe 路径，各测试串行。开发测试只在新增目录下创建自动清理的虚构副本，既不依赖也不访问仓库的原件目录。若本树尚缺总控协议或盲核函数，联调测试只从已提交的 `e2068af`、`6662cdf` 读相应公开文件。在未合入的树上 `inventory` 仍报告缺项，不会用测试材料补齐正式冻结。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if (-not $C) { $C = $env:CONDA_EXE }
if (-not $C) { $C = (Get-Command conda.exe -ErrorAction Stop).Source }
$S = '05_算法代码/aperture_stage'
$I = '05_算法代码/aperture_image'
& $C run -n py312 python -I -B -X utf8 -m unittest discover -s $S -p 'test_*.py' -v
& $C run -n py312 python -I -B -X utf8 "$I/test_image.py"
& $C run -n py312 python -I -B -X utf8 '05_算法代码/aperture_pair/test_aperture.py'
& $C run -n py312 python -I -B -X utf8 "$S/prediction_stage.py" inventory
```

`test_integration.py` 以新旧两臂源码、独立子进程和假目录验证封装后加载。原始资产及位置表被替身取代，不执行相机上下文。另以纯函数对接配对判定，覆盖六法失败、仅六法通过和两域通过。`test_sensor.py` 测试人工 PDS3 头、四行小型只读映射、400 行原生输入与模拟核池。`test_image.py` 测试单窗完整交付、拒判、压力表和全拒绝的 364 窗索引。后者以人工回执模拟逐窗读取，不能替代实际逐窗复核。

## 仅供总控另行授权后的操作

必须先根据 [INTERFACE.md](INTERFACE.md) 复核 88 项、两臂联合预测与新人工总报告，在包外持有 `$freezeSha`。以下只是流程说明。源目录须为已批准的绝对路径，`$spice` 指向 spiceypy 目录本身。只向全新 `local/external/E022/image_run` 发放，失败保留现场。`stage` 成功会打印新作业 SHA-256，需独立保管为 `$jobSha`。预测只接收这一个新作业，封存前中断可核验并续作，已经封存后只许复核。

```powershell
& $C run -n py312 python -I -B -X utf8 "$S/prediction_stage.py" stage $freezeSha --images $images --orbit $orbit --spice $spice
Push-Location 'local/external/E022/image_run'
try {
    & $C run -n py312 python -I -B -X utf8 "$I/predict_track.py" $jobSha predict
    & $C run -n py312 python -I -B -X utf8 "$I/predict_track.py" $jobSha seal
} finally { Pop-Location }
```

在独立的完整公开仓库，下游给定单独移交的 `$jobFile` 或签收目录 `$sealed`、三份外持摘要，重新核对准入、身份和分域资格。预测摘要 `$predictionSha` 是影像封存的摘要。人工两臂预测的联合摘要仅在 `gate.prediction_sha256` 出现，两者不可交换。公开核验不能使用实拍或测高目录代替公开回执目录。

```powershell
& $C run -n py312 python -I -B -X utf8 "$S/prediction_stage.py" verify $freezeSha $jobFile $jobSha
& $C run -n py312 python -I -B -X utf8 "$I/verify_public.py" $sealed $predictionSha $jobSha $freezeSha
```

只有 `eligibility.common6=true` 才有正式六法资格，只有 `eligibility.common=true` 才额外具备十法资格。核验器保留两域支持统计和全量拒判以供审查。评分端仍需执行各自的准入检查，不可用影像作业替代实测读数交接。
