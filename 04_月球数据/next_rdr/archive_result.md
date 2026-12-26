# E014 第四阶段｜436 份原件已隔离封存

JACKSONPK01 双右的 16 轨共 436 份原件全部按[事前登记](archive_plan.md)保管。共 1,015 帧，259,840 B，每份 1–3 条连续记录。第三阶段的[查号结论](README.md)与投影保留不变。第四阶段只处理完整字节和响应元数据，没有解码任何观测字段，没有开封、评分或向建模方交付。

- [封存摘要](archive.json)绑定 `2f9ea3d` 的窗口、范围与版本和 `c52593f` 的请求计划。每次成功均校验 206、字节起止、对象总长、无编码、强 ETag、Last-Modified 和精确长度。完整文件只留本保管工作树的忽略目录。
- [公开索引](archive.csv)提供窗口编号、文件名、轨号、产品、记录号、字节闭区间、长度与 SHA-256，按原提名顺序排列。索引 LF 字节的 SHA-256 为 `9920f2e6dcf06b48dff391f48dd57742d46e819b6ebbe15ad986dcb3966b3ea2`。
- [请求日志摘要](archive_requests.csv)共 437 次尝试，最短间隔 1.550 s。第 202 次请求 `4518-202-2` 遇到代理连接错误，HTTP 状态记为 0，第 203 次原 URL 原区间重试成功。成功响应 259,840 B，另按失败窗长度加一预留 513 B，合计记账 260,353 B，低于 5,000,000 B 上限。
- 保管树重放日志，逐一检查文件名、位置、长度和摘要，确认目录无多余原件。另用 PowerShell `Get-FileHash -Algorithm SHA256` 按初始窗口清单独立核查 436 份原件，摘要互异且与公开索引全部一致，1,015 个记录标识无重复。公开资料只可验证登记、对应关系和摘要清单，无法代替对私有原件的重新计算。

## 统一入口与离线核验

[archive_index.py](archive_index.py) 的 `public_index()` 以窗口编号为键返回登记元数据和 SHA-256。保管人可调用单项的 `check_local()` 复核原件，只返回摘要。完整核验采用 `--verify-local`，不联网。默认运行和下列全部 21 组测试只读取公开 Git 对象、表格和人工样例，无需原件。已全部通过。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '.\04_月球数据\next_rdr\archive_index.py'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m unittest discover -s '.\04_月球数据\next_rdr' -v
```
