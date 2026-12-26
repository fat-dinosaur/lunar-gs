# E010 人工盲测输入协议

[数量修订](REVISION.md)后，正式分母为 **96 个种子 × 3 个角度 × 3 种纹理 × 2 个坑深 = 1728 份双目输入**，共 864 对。原登记为 `5522900`，正式抽样前修订为 `5e1501d`，对应接口为 `cf841bb`。沿用[物理生成器](../physical_null/README.md)和[固定协议](protocol.json)。本目录开发时没有抽取正式主种子、生成正式样本、预测、评分或读取实景。

统计重复单位是种子。同一种子共享一组相位，角度、纹理及坑深均在种子内配对。每个角度与纹理组合有 96 对。所有种子共享同一个解析坑形，统计范围限于人工相位变化。算法内部不同初值不增加独立样本数。

## 生成和隔离

[holdout.py](holdout.py) 的函数接收 Path 或路径字符串。生产者和评分者需要生成器及本目录程序、协议文件。独立预测端只获得导出目录，不依赖程序或账本。

|接口|用途和返回|
|---|---|
|`build(root, master: bytes)`|总控完成生成、预测和评分规则冻结后，外部提供 32 字节主种子。写正式包，返回公开清单字典。函数不自行抽取主种子。|
|`build_demo(root)`|用保留的全零 32 字节标记和唯一开发种子 1701 生成 18 份。正式接口拒绝该标记。|
|`export_public(root, dest)`|接收任一模式，只读取清单和公开输入。先核对再复制到独立新目录，再复核副本。|
|`verify_public(dest, demo=False)`|严格核验独立公开副本，仅校验公开部分。开发包须显式传 `demo=True`。|
|`iter_pairs(root, demo=False)`|预测回执封存后读取原根，每次重生成并核验一对，依次返回字典。调用者必须消费完迭代器才覆盖全包。|
|`verify(root, demo=False)`|遍历并核验完整原根，重放所有场景，检查分母和清单稳定性。返回清单字典。|

生成原根和导出目标都必须从未存在。导出目标放在原根之外。原根严格只含 `inbox/`、`input.json` 和 `private/ledger.json`，导出目录仅有前两项。回执、预测、日志和评分另存。生成器最后写 `input.json`，失败的半成品不得复用，记录失败原因并保持原抽样。若需要从原主种子重放到新路径，应比对先前承诺。不得根据结果重抽。

```python
from pathlib import Path
import sys
sys.path.insert(0, "04_月球数据/physical_holdout")
import holdout

# 演示只使用开发种子。以下两个目录需未创建。
root = Path("local/e010_demo_source")
dest = Path("local/e010_demo_public")
manifest = holdout.build_demo(root)
assert holdout.export_public(root, dest) == manifest
assert holdout.verify_public(dest, demo=True) == manifest
assert holdout.verify(root, demo=True) == manifest
```

正式运行应在公开输入交接前独立登记 `input.json` 原始字节 SHA-256。预测端自行比对此值、分母、模式、文件清单及散列，预测提交后由评分端再次比对同一公开摘要。包内散列不能单独证明先后次序，整包替换必须由外部回执识别。私有账本包含原始主种子与全部配对信息，须由总控隔离保管。

## 抽样与匿名化

- `seed` 域和 `order` 域分开。各自从计数 0 起取 SHA-256 的前四字节作无符号大端整数。输入顺序为 ASCII 的 `E010.v1/`、域名、单个斜线、原始主种子、8 字节大端计数器。正式抽样跳过 1701 和已用种子，按首次接受顺序取 96 个 uint32。Python 交接类型为 int。
- 依次遍历种子、角度 0° / 37° / 90°、纹理 `null` / `weak` / `pit`、坑深 0 / 2 m。其余参数固定为 57²、1.5 m、半角 16°、PSF 标准差 0.55 px、每轴 4 个积分节点，无视线偏差、行偏和定向光，保留解析导数。`pit` 是强纹理类别名，同一类别仍有平面和真坑两个成员。
- 按[协议](protocol.json)使用带拒绝采样的 Fisher–Yates，始终从规范顺序重新打乱。仅在同对成员相邻时弃用该排列并沿原顺序随机流继续，场景种子和物理条件保持不变。排列完成后为结果依次赋四位匿名 ID。所有输入先在内存组装，只按 ID 升序写文件。统一 ZIP 时间戳，文件名和元数据不含原生成次序。
- `null` 同对的两份 NPZ 必须逐字节相同，同时有不同真值。两份均保留独立 ID 和统计位置。**重复本身可见**，比较哈希或图像会暴露同像关系，不能由此确定成员的坑深。预测应逐件独立处理，不用批内重复、编号或目录顺序推测类别和标签。相同图像在确定性单输入规则下应产生相同输出。

## 文件与摘要

`input.json` 的顶层字段为 `schema`、`mode`、`count`、`master_sha256`、`ledger_sha256`、`sources`、`inputs`。模式 `formal` 使用 `0001` 至 `1728`，模式 `demo` 使用 `0001` 至 `0018`。`inputs[ID]` 只含 `file_sha256` 和 `arrays`。后者按字段名映射到对应成员的 SHA-256，预测端可用 `hashlib.sha256(zipfile.ZipFile(path).read("image.npy")).hexdigest()` 等价核对图像成员。

|文件或字段|字节和坐标约定|
|---|---|
|`inbox/ID.npz`|不压缩 ZIP，固定时间 1980-01-01 00:00:00，依次为下列三个 NPY 成员。无注释和扩展标签。|
|`image`|float64 [2,57,57]，归一化线性辐亮度，第一维为双景。|
|`slopes`|float64 [2,2]，原场景 `slope` 的公开名，按相机、列行分量。|
|`spacing_m`|float64 零维标量，值 1.5。整像元中心坐标满足 `(col,row)=28+((east,south)+slopes[i]*height)/spacing_m`，无偏移。|
|数组散列|NumPy `lib.format.write_array` 的 NPY v1.0 完整成员字节，含头部，C 序、小端 `<f8`、禁用 pickle。标量保持零维。|
|文件散列|NPZ、公开清单、账本及主种子分别取原始字节，SHA-256 小写十六进制。`sources` 仅将三份源码依赖的 CRLF 转为 LF 后取值。|
|JSON|UTF-8 无 BOM，`json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)` 后加一个 LF。|

`private/ledger.json` 记录主种子十六进制、有效种子顺序、固定参数、版本、每个 ID 的种子、角度、纹理、侧别、坑深、NPZ 摘要及 [SCENE 八字段](protocol.json)各自完整 NPY 摘要。`truth_npy_base64` 按 `flat`、`pit` 去重保存 57² 的真值 NPY 字节。生成时逐项确认同侧真值相同，复核时再次逐项比对。导数与双景辐亮度从参数重新计算。`versions` 记原生成环境，复核允许环境名称不同，但要求源码和所有重放字节一致。若数值库、架构、NPY 头部或 ZIP 实现改变了字节，严格校验将失败。

`iter_pairs` 每项含 `seed`、`angle`、`kind`、`flat_id`、`pit_id`、`flat`、`pit`。ID 为不带扩展名的四位字符串，最后两项直接为重新生成的 [scene 字典](../physical_null/README.md)，此时坡矢字段恢复为 `slope`。不另读任何标签文件。按种子抽取顺序、角度、纹理返回，成员身份由独立重建的排列确定。调换同像对的私有标签，即使重写账本摘要也会因为对应关系不一致而被拒绝。

## 开发核验

[参考摘要](demo.json) 对应修订后的开发包。单 CPU 线程、Python 3.12.13、NumPy 1.26.4、SciPy 1.17.1。18 份输入中有 15 份不同字节，3 对同像。旧协议的开发包因源文件摘要变化须重新生成。

```powershell
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B '04_月球数据/physical_holdout/selftest.py'
```

[八项自测](selftest.py) 在临时目录完成开发重放和新解释器逐字节比较，独立复算 18 项排列，核验种子排除与重复规则、既有目录保护、公开目录隔离、文件格式、额外文件和容器注释拒绝、同像标签交换、真值和导数篡改。正式样本量仅作静态乘积检查。任何正式运行的通过与否仍须由冻结后的独立回执确认。
