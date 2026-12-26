# E016　匿名批次、保管与揭盲

这里只封装 [人工配对生成器](../paired_relief/README.md)。开发批使用固定主种 `bytes(range(32))`、组 0…3，共 32 景。正式批固定 0…63，共 512 景。正式抽种、批准、程序冻结、运行权限、预测封存和揭盲时序由总控负责。本包不抽种，也不主动运行正式批。

## 两棵目录的边界

|位置|文件|含义|
|---|---|---|
|预测目录|四位编号 `.npz`|仅有 `codes`，int32[2,33,33] 和 `initial_m`，float64[33,33]|
|预测目录|`manifest.json`|仅有四位编号到对应 NPZ 文件 SHA-256 的映射|
|保管目录|同编号 `.npz`|仅有 `truth_m`，float64[33,33]|
|保管目录|`seed.bin`|原始 32 字节主种|
|保管目录|`mapping.json`|编号到 `group`、`level`、`metadata` 的映射，包含形貌和偏移信息|
|保管目录|`manifest.json`|版本、模式、预测清单摘要和本目录其余文件的逐文件摘要|

两侧编号从 `0001` 起，开发到 `0032`，正式到 `0512`。编号不带扩展名。两份清单的外部固定值均为相应文件**原始字节**的 SHA-256 小写十六进制串。调用者应在抽样后立即独立保存两份摘要，预测端只需预测清单摘要。不能在核验时从待核验目录重新选取信任值。

### 确定性与重放

1. 对每个组号 g 和等级 level 构造字节串 `b"E016/paired_batch/v1/" + mode + b"/" + g.to_bytes(8,"big") + b"/" + level`，其中模式为 ASCII 的 `dev` 或 `formal`，等级为生成器中的 ASCII 名。用完整主种作 HMAC-SHA256 密钥。将全部组和等级按摘要原始字节升序排列，依次赋予编号。摘要相同则中止。整个批次先在内存完成编码，再按编号递增写盘，不按地形组写出。
2. NPZ 使用不压缩 ZIP，时间固定为 1980-01-01 00:00:00，成员名按字典序。NPY v1.0，C 序，小端，禁止对象与 pickle。每份预测文件 17,898 字节，真值文件 8,960 字节。JSON 键排序，无非有限数，紧凑 ASCII，结尾单 LF。文件大小和开发固定值已在 Python 3.12.13、NumPy 1.26.4 核验。换环境应先重放开发批次。
3. [公开核验](public.py) 核对完整目录清单、固定摘要、成员、NPY 头、数值范围、原始压缩包的规范字节和逐文件哈希。它不依赖保管文件或场景生成器，配合 [包入口](./__init__.py) 即可部署。预测时须另外限制对私侧和其他样本的访问。
4. [保管核验](custody.py) 从保留主种重建所有场景、顺序和清单。逐字节比较真值、映射、主种和两份输入树的记录。`reveal` 独立重建并核对完整私侧，返回 `{编号: {group, level, truth_m, metadata}}`，不读取预测目录。它不会自行检查预测封存时序，须由外层调度在预测封存后调用。
5. 输出目录必须互不包含且均未存在，传入规范的 `Path`。拒绝目录符号链接、Windows 重解析点、额外文件、缺项及多硬链接文件。文件以排他方式创建，清单最后写入，全部重放通过才返回两份摘要。异常会保留已写内容，不覆盖或自动重抽。调用者应保全同一主种和失败记录。这个过程要求受控目录及单写者，未提供跨目录原子事务或 Windows 访问控制。

匿名编号能去除按原排列读出标签的渠道。同组初值完全相同，恒灰坑丘更有相同输入及相同哈希，能由文件内容推知部分关系。**禁止跨景联合判断或把编号当特征。** 公开核验只证明与提供的固定摘要及格式一致。替换整个清单并重设信任值可通过单侧核验，保管核验还会检查与固定主种、生成版本及私侧清单的一致性。摘要本身不能证明外部批准、抽样次数或未提前揭盲。

## 接口与开发断言

先在仓库根目录将 `04_月球数据` 加入 Python 导入路径。下例传入的一对目录须为专用的新路径，仅演示开发。正式路径使用同一签名，`dev=False` 时生成函数要求外层已获批准并显式传入 `approved=True`，且拒绝开发主种。该布尔量用于防误操作，不能替代实际授权。

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("04_月球数据").resolve()))
from paired_batch import generate_batch, verify_batch, verify_inputs, reveal

def check_dev(private: Path, images: Path):
    pp, ip = generate_batch(bytes(range(32)), private, images, dev=True)
    assert pp == "02fa788f20865919e45397f9b3a7c7e72c38954e166ae3afd6cbbf23c59bfe1c"
    assert ip == "7815e75304c1de5a892e2c574b2347f25568f63226c38f3d0d0228c2a72918a7"
    verify_batch(private, images, pp, ip, dev=True)
    keys = verify_inputs(images, ip, dev=True)
    assert keys == [f"{i:04d}" for i in range(1, 33)]
    records = reveal(private, pp, dev=True)
    assert list(records) == keys
    assert records["0001"]["truth_m"].shape == (33, 33)
```

[自动测试](test_batch.py) 仅使用上述开发批，临时目录位于本包内。覆盖不同目录逐字节重现、按原始场景独立验序、禁用保管模块的公开核验、揭盲时无预测目录、错误批准参数、路径交叠、拒绝覆盖、额外文件、硬链接、损坏包、错误类型、非有限值、替换输入、变造映射与真值后重做摘要、截短主种。正式分支只检验运行前拦截条件，不调用场景生成。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '04_月球数据/paired_batch/test_batch.py'
```
