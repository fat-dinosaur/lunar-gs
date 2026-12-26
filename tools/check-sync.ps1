#Requires -Version 7.0
# 只读检查当前工作区。退出码 0 表示未命中规则，1 表示需复核，2 表示检查失败。
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$originalEncoding = [Console]::OutputEncoding

function Invoke-LunarGit {
    $result = & git --no-optional-locks --no-lazy-fetch -C $root -c core.fsmonitor=false @args 2>$null
    if ($LASTEXITCODE -ne 0) { throw '本地 Git 查询失败，请检查 Git 版本和仓库状态。' }
    $result
}

try {
    # Git 输出的 -z 文件名按 UTF-8 解码。无配置文件的 Windows 终端可能默认使用其他代码页。
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $top = Invoke-LunarGit rev-parse --show-toplevel
    if ([IO.Path]::GetFullPath($top) -ne $root) { throw '脚本所在项目与 Git 根目录不一致。' }
    $status = @(Invoke-LunarGit status --porcelain=v2 --branch --ahead-behind --no-renames -uall)
    $remotes = @(Invoke-LunarGit remote)
    $branch = ($status -match '^# branch\.head ') -replace '^# branch\.head '
    $delta = ($status -match '^# branch\.ab ') -replace '^# branch\.ab '
    $changes = @($status -notmatch '^# ').Count
    "分支 $branch  |  远端 $(if ($remotes) { $remotes -join ', ' } else { '未配置' })"
    "上游差异（本地缓存） $(if ($delta) { $delta } else { '无可用比较' })"
    "未提交变更 $changes 项（含未忽略的新文件）"

    $names = Invoke-LunarGit ls-files --cached --others --exclude-standard --deduplicate -z
    $files = @($names -split '\x00' -ne '')
    "已跟踪及未忽略的新文件共 $($files.Count) 项"
    $ignored = Invoke-LunarGit ls-files --cached --ignored --exclude-standard -z
    $forced = @($ignored -split '\x00' -ne '')
    $sensitive = '^local/|(^|/)(raw|checkpoints?|\.ssh|\.aws|secrets?)/|(^|/)(\.env(\.(?!example$).*)?|\.netrc|\.npmrc|\.git-credentials|id_(rsa|dsa|ecdsa|ed25519)|credentials?(\..*)?|secrets?(\..*)?)$|\.(pem|p12|pfx|key|ppk|kdbx)$'
    $data = '\.(tiff?|img|cub|dem|las|laz|ply|pcd|npy|npz|h5|hdf5|pt|pth|ckpt|safetensors|onnx|bin|zip|tar|tgz|gz|xz|7z|rar|bz2|zst)$'
    $secrets = @(
        '-----BEGIN [A-Z ]*PRIVATE KEY-----'
        '\b(gh[pousr]_|github_pat_|sk-)[A-Za-z0-9_-]{20,}'
        '\b(AKIA|ASIA)[A-Z0-9]{16}\b'
        '(api[_-]?key|access[_-]?token|client[_-]?secret|password|passwd|token)["'']?\s*[:=]\s*["'']?[A-Za-z0-9_./+=-]{12,}'
    )
    $hits = 0
    foreach ($name in $files) {
        $path = Join-Path $root $name
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { continue }
        $file = Get-Item -LiteralPath $path -Force
        $reason = if ($name -in $forced) { '已跟踪但符合忽略规则' }
                  elseif ($name -match $sensitive) { '本地或敏感路径' }
                  elseif ($name -match $data) { '数据、模型或压缩包' }
                  elseif ($file.Length -gt 10MB) { '超过 10 MiB' }
                  elseif ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) { '未读取链接或占位文件' }
                  elseif (Select-String -LiteralPath $path -Pattern $secrets -Quiet) {
                      # E008 公布的人工随机种子。第 56 行读取 seed.hex 的函数名 bytes.fromhex 被误识别成凭据。
                      # 仅接受已逐行复核的字节版本，任何修改仍触发检查。
                      if ($name -ceq '04_月球数据/lunokhod_sim_release/verify.py' -and
                          (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ceq 'E9C0D7E9B417321B8526DD1A0D3D58B2AC4288998E59064662C26B0D8F6DDEEA') {
                          Write-Host "已复核 [公开模拟种子读取函数] $name"
                      } else { '疑似凭据' }
                  }
        if ($reason) {
            "需复核 [$reason] $name"
            $hits++
        }
    }
    "需复核 $hits 项。内容检查限当前工作区，未审查独立暂存版本和提交历史。"
    if ($hits) { exit 1 }
    exit 0
} catch {
    [Console]::Error.WriteLine("检查未完成。$($_.Exception.Message)")
    exit 2
} finally {
    [Console]::OutputEncoding = $originalEncoding
}
