# E018　双帧匿名请求与保管重放

[合成世界](../psf_pairs/README.md) · [接口](./__init__.py) · [公开核验](public.py) · [保管与重放](custody.py) · [开发测试](test_batch.py)

每个组包含 72 景。每景产生两次互相独立调度的请求，窗口半宽 m 分别为 4、8 格。**预测器每次只能收到该请求的 `y, z, eps`。** 调度器掌握编号和输入表，保管者掌握真值、两种窗口的对应关系和主种。统计单位仍为组。固定开发批为组 0…3，主种 `bytes(range(32))`。本包不抽种，也不判断预测是否已封存。

## 操作顺序

仓库根目录下将 `04_月球数据` 加入 Python 导入路径。下例为开发接口，`private` 和 `images` 均为调用方提供的独立新 `Path`。

```python
from psf_batch import generate_batch, verify_batch, reveal
from psf_batch.public import open_inputs, verify_inputs

cfg = dict(dev=True, group_count=4)
pp, ip = generate_batch(bytes(range(32)), private, images, **cfg)
verify_batch(private, images, pp, ip, **cfg)
```

保管者应将两份摘要、主种承诺、模式、组数和冻结代码版本独立登记。调度器仅部署 `public.py` 与 `__init__.py`，只接收无标签目录及已登记的公开摘要、模式、组数。`open_inputs` 在第一次取样前检查整批字节并保留内存快照。`verify_inputs` 做同样的检查，仅返回升序编号列表。两者都可省略 `dev` 以匹配任一合法模式，正式运行应显式指定。

```python
reader = open_inputs(images, ip, **cfg)
for key in reader:
    y, z, eps = reader[key]
    # 调度器将三个量送入隔离的单景预测函数，只用 key 归档返回值。
```

每次查表都返回两个拥有独立内存的原生 `float64` 一维数组和一个 Python `float`。短窗只有中央 9 点，长窗有 17 点。禁止向预测器传入 `key`、读表对象、文件路径、清单、处理顺序或历史结果。调度器和预测函数之间的运行时隔离由外层负责。仅靠打乱编号无法防止有权读取整表的代码按相同输入、中央切片、同一第一帧或噪声关系配对。

封存预测后，由保管者先验证两侧和主种承诺，再独立揭盲。

```python
verify_batch(private, images, pp, ip, **cfg)
records = reveal(private, pp, **cfg)
r = records["0001"]
g, case, m = r["group"], r["case"], r["m"]
window = slice(8-m, 9+m)
truth_d = r["d"]
true_second_slope = r["dz"][window]
```

`reveal` 本身只读取私侧，按组重新生成后核对完整字节。每条记录保留原始 `generate` 全部字段和完整的 **17 点** 数组，另含 `group`、`case`、`m`。`case` 是组内生成顺序的零基下标 0…71。同景的两个窗口共享这个下标，揭盲记录各自深拷贝。若只评短窗，须按上例切片。

## 文件与复核

|位置|文件|规范|
|---|---|---|
|无标签侧|`index.bin`|按匿名编号升序存储 `<HB`，小端无符号 16 位编号与一字节向量长度 9 或 17。编号从 1 开始，调度时转为 4 位十进制字符串。|
|无标签侧|`requests.bin`|每个编号依次写 y、z、ε，均为小端双精度。短窗 152 字节，长窗 280 字节。每组共 31,104 字节，无填充或文件头。|
|无标签侧|`manifest.json`|模式 `dev` 和两张表各自的 SHA-256。|
|保管侧|`seed.bin`|调用者传入的 32 字节主种。|
|保管侧|`worlds.jsonl`|按组、组内下标递增，每景一行。保留原始数组、参数、真值、组号和下标。|
|保管侧|`mapping.json`|每个 4 位匿名编号映射到 `group,case,m`。|
|保管侧|`manifest.json`|版本、模式、组数、公开清单摘要和其余私侧文件的 SHA-256。|

- **打乱。** 以完整主种作 HMAC-SHA256 密钥。消息为 ASCII 的 `E018/psf_batch/v1/{mode}/{group_count}/`，再接组号、组内下标、窗口半宽各一个无符号字节。模式为 `dev` 或 `formal`，组数用无前导零的十进制。将全部 144 × 组数 个请求按摘要字节升序分配编号，若摘要重复立即中止。两张表按匿名编号写入，无按组创建的单景文件时间戳。
- **序列化。** JSON 为键排序的紧凑 ASCII，禁用非有限值，每份或每行结尾为单个 LF。两份外部信任值分别为对应清单原始字节的 SHA-256 小写十六进制。应从独立登记的值核验。自行重算待验目录的摘要当作信任值，会允许替换后的合法格式输入通过公开检查。
- **完整性。** 公开核验要求编号连续且唯一，拒绝错误模式、缺项、额外文件、尺寸偏差、非法数值、非常规精度、短写或尾随数据。每种窗口与误差档组合须各有 36 × 组数 个位置。重复编号和重复内容必须区分，平坦场景在同档同窗的六个不同位移下有完全相同的观测。外部摘要检测内容变更，保管核验还会按原主种重建所有映射和数据，逐字节比对两侧。
- **中断处理。** 两个目录必须互不嵌套且均未存在。拒绝符号链接、Windows 重解析点和多硬链接文件。文件排他创建，先写两侧数据，再写私侧清单，最后写公开清单。返回摘要前完整重放。异常保留现状，禁止覆盖、跳过或重新抽种。外层需保全原主种，仅可在新路径用同一主种重建。要求受控目录及单写者，不提供跨目录原子事务、操作系统权限控制或断电持久性保证。
- **模式。** 开发仅接受固定开发种子和 1…4 组。正式可设置 1…64 组，拒绝开发种子，创建时还须显式传入 `approved=True`。该参数仅防误运行，外部授权和封存顺序另核验。

## 开发核验

在仓库顶层运行单线程复算。测试只在本包下临时写入开发数据，结束自动清理。

```powershell
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Push-Location -LiteralPath '04_月球数据'
try {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m psf_batch.test_batch -v
} finally {
    Pop-Location
}
```

Python 3.12.13、NumPy 1.26.4 下，四组 576 个编号全部与独立重建的打乱次序、窗口字节和真值对应。共 496 份不同请求内容，其中 480 份只出现一次，16 份各出现六次。七项测试通过，覆盖离线分离、跨目录复放、参数拦截、中断、链接及目录清单、替换摘要后破坏数据与篡改私侧记录。未运行正式批次。

|四组开发清单|SHA-256|
|---|---|
|保管侧 pp|`25b3ecc220fd41ddf81bfc900feece5ba007527151eb42ed4dce00a6ec8cbc95`|
|无标签侧 ip|`983f66f9ddff881082715f1135b3146403394f788ae8f15f54f586f29447861f`|
