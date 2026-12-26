# E021　未知增益与加性零点的单窗保管接口

[预案](PLAN.md) 提交 `3c65df2`，实现基线 `bc23e38`。本包只负责人工世界生成、保管、公开请求和揭盲，不执行位移估计或认证。复用 [psf_pairs](../psf_pairs/__init__.py) 的纹理、核、扰动及 [psf_batch](../psf_batch/__init__.py) 的文件检查和副本读取。既有路径没有改动。

## 分工与最小调用

将 `04_月球数据` 加入模块路径。公开调度端只需 NumPy 以及 `psf_affine_worlds/{__init__.py,public.py}`、`psf_batch/{__init__.py,public.py}`。保管端另需这两个包各自的 `custody.py` 和 `psf_pairs/{__init__.py,_truth.py}`。主值由调用方传入，库不抽种、不打开任何固定输入路径。参数顺序及返回语义与 psf_batch 一致。

```python
from psf_affine_worlds import generate_batch, verify_batch, verify_inputs, open_inputs, reveal

# 保管端开发示例。private、images 为两个互不包含、尚不存在的 pathlib.Path。
cfg = dict(dev=True, group_count=4)
private_pin, image_pin = generate_batch(bytes(range(32)), private, images, **cfg)
verify_batch(private, images, private_pin, image_pin, **cfg)

# 独立调度端。只传入公开路径、公开 pin 和批规模。
names = verify_inputs(images, image_pin, **cfg)
inputs = open_inputs(images, image_pin, **cfg)
y, z, eps = inputs[names[0]]

# 封存预测以后才由保管端执行。
truth = reveal(private, private_pin, **cfg)
row = truth[names[0]]
```

- 开发 SEED 唯一为 `bytes(range(32))`，组数 1–4，组从 0 起。正式创建仅接受 16、32、64 组、外部提供的不同 32 字节值、显式 `dev=False` 和 `approved=True`。默认拒绝正式创建。两种公开批规模不交叠，读者可省略 dev。批规模、模式和清单散列应从独立可信记录取得。禁止把开发 pin 或示例主值用于正式实验。
- `generate_batch` 先生成后逐字节重放，返回私有和公开 manifest 的 SHA-256。中断可能留下未完成目录，拒绝覆盖。`verify_batch` 重新生成核对两个目录、版本、种子绑定和交叉 pin。`reveal` 先重放私有目录，返回按匿名号排序的全量副本。封存时序与文件系统访问隔离由总控执行，函数自身不能验证外部预测是否完成。
- **解算进程只接收一次调用的 y、z、eps**。不得传入 ID、整批映射、调用历史、其他窗口、种子、真值或场景类型。读取器以独立 float64 数组给出本窗，整批持有人仍可通过相同 y 和长短窗重叠关联请求。单窗越界幅度也自然携带辐射信息，不能通过裁剪删除。匿名散列排序仅隐藏显式关系。三路、两窗、两档扰动、不同位移及部分纹理共用上游量，统计独立单位是组。

## 记录和编码

1. 每组 72 基础例，`base_case` 按 (level,d,eps) 笛卡尔积从 0 编号，eps 最快变化。level 顺序 step、mixed、segments、crater、weak、flat，d 顺序 −1/64、+1/64、−1/8、+1/8、−3/8、+3/8，eps 顺序 2⁻²⁸、2⁻¹⁰。每例三路 `case=3*base_case+arm`，case 在组内 0–215。每路 m=4、8 各一次。每组共 432 次请求，三种正式规模的请求数分别为 6912、13824、27648，均可存入 uint16。
2. 私有目录含原样 `seed.bin`、`mapping.json`（匿名 ID 到 group、case、m）、`worlds.jsonl`（组、case 递增的长窗记录）、`manifest.json`（版本、dev、group_count、image_pin、文件 SHA-256）。JSON 按键排序、紧凑 ASCII、LF 结束。揭盲记录新增顶层 `arm,base_case,g,b,g1024,b1024,base_ideal_z,base_dz`，含原 group、case、m、level、d、eps、metadata。`y,z,ideal_y,ideal_z,dy,dz,base_ideal_z,base_dz` 均为 17 点，取观测窗用 `[8-m:9+m]`。ideal_z 为仿射后理想读数，dz 是对应空间导数。base_ideal_z 和 base_dz 为上游仿射前量化值。metadata 保留原 profile 与两条 noise4096 码。
3. 公开目录仅有 `index.bin`（每行小端 `<HB`，匿名序号和点数 n）、`requests.bin`（逐请求 y 的 n 个值、z 的 n 个值、eps，共 2n+1 个小端 binary64）、`manifest.json`（version、dev、两文件 SHA-256）。每组索引 1296 字节，读数 93312 字节，每种 (n,eps) 各 108 次。ID 固定五位，从 `00001` 起，避免超过 9999 时字符串排序变化。不能直接调用旧 E018 读取器，它有不同的组容量、位数和 z 范围。
4. 所有随机派生用 HMAC-SHA256，键为原样 SEED。纹理与扰动沿用原 psf_pairs 的域、组号和取样顺序。参数消息为 ASCII `E021/psf_affine_worlds/v1/params/` 加组号单字节，取摘要前 5 字节按大端 `>BHH` 解出 flag、u、v。S=+1 当 flag 奇数，否则 −1。匿名排序另用 ASCII `E021/psf_affine_worlds/v1/order/{mode}/{group_count}/` 加 `>BBB` 三字节 (group,case,m)，mode 为 dev 或 formal，总组数为无前导零十进制。按 32 字节摘要递增排序，冲突即停。

| arm | 全组固定 (g1024, b1024)，实际参数均除以 1024 |
| --- | --- |
| 0 控制 | (1024, 0) |
| 1 极端 | (1024+256S, 128S) |
| 2 随机 | (768+⌊((u mod 1024)+1)/2⌋, −128+⌊((v mod 512)+1)/2⌋) |

极端路的一次共同随机符号在每个 A∈[0,1] 上给出最大绝对亮度改变量 A/4+1/8。此处没有按观测或方向证书成败挑最坏世界。随机路等价于两个独立连续均匀量在闭区间上舍入至 1/1024，两个端点的概率各为内部格点的一半。允许设置偶然重合，禁止重抽。

## 精度、反例和核验

[生成代码](custody.py) 调用上游 `generate` 一次取得整组基础例。为避免对已量化值再次相乘舍入，按 [原核](../psf_pairs/_truth.py) 的整数阶跃与谐波项恢复量化前分子 V、导数分子 D，公共分母 T=2¹⁸×2²⁵⁶。A 为 σ=3/4 归一高斯与居中单位箱在实线的响应，正 d 表示取 A(i+d)。

- 仿射值分子为 g1024·V+b1024·T，导数分子为 g1024·D，分母均为 1024T。对分数 x 用 `floor(x·2^48+1/2)·2^-48`，负半格同样向正无穷。原核量化前误差界 2⁻⁹⁶ 在这里至多放大 5/4，合计小于 2⁻⁴⁹+(5/4)·2⁻⁹⁶ < 2⁻⁴⁸。不要用已舍入的 base_ideal_z 再乘 g 复造低位。
- 再加原扰动 `eps*noise4096/4096`，幅度至多 3ε/4，量子为 2⁻⁴⁰ 或 2⁻²²。所有观测均是 2⁻⁴⁸ 的整数倍，幅度小于 2，binary64 精确表示。逐点总误差严格小于 3ε/4+2⁻⁴⁸ < ε。公开校验按生成库保证要求 0<y<1，z 允许 [−1/8−ε, 11/8+ε]，无裁剪。该 y 检查仅用于这个生成库的完整性，不能作为认证算法的材质先验。
- **人工反例**　常量 f=1/16 搭配负端得到 z=−5/64，f=15/16 搭配正端得到 z=83/64（均取零扰动）。旧的 [0,1] 门控会错误拒绝。直接用 g 倍含噪 z 再加 b 会把噪声也放大或缩小，四组开发中两条非控制路的 9792 个长窗 z 都与这种错误做法不同。重新计算篡改后的公开摘要不能替代保管侧重放。
- [独立高精度检查](precision.py) 以 75 位十进制精度按每个分段区间质量和复指数响应求值，另对带跳变与超奈奎斯特余弦的函数作 90 位实线求积。四组 864 世界、29376 个长窗读数全部检查。最大理想读数差 1.776016×10⁻¹⁵ 以下，导数差 1.775788×10⁻¹⁵ 以下，观测误差除以 ε 最大约 0.750000423。人工函数值和导数组成的复数与直接积分相差约 2.54×10⁻⁷⁷。短窗另核逐字节切片，不当成独立真值再计。
- 开发组 0–3 的极端路恰巧均为正端，未更换派生规则。随机路两码依次为 (1169,−18)、(857,88)、(872,47)、(841,−19)。长窗 z 高于 1 共 432 个，低于 0 共 0 个，负端只用人工例检验。无正式组结果。开发 1、2、3、4 组分别完成生成、验证及揭盲，单进程峰值工作集约 60.72 MB，4 组创建含自验约 2.45 s，揭盲与公开验证约 1.44 s。该资源记录不外推至正式批。
- 四组私有开发 pin 为 `c0d986e8d992f069384f5e4e2abc21d0a96576d8da44adc57f8de45b83cd2f84`，公开开发 pin 为 `11d0f463a2137352c4c032ace8067c032149f6abe063adf3578d14d0b64c7158`。[单元测试](test_worlds.py) 固定两者，重算排序、全量二进制、跨路共享、端点分布、人工越界、错误拒绝和半格舍入。正式仅检查容量与默认拒绝，不抽种或创建。

从工作树根执行。测试仅在本包下暂存开发文件，正常退出自动清理。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS=$env:BLIS_NUM_THREADS=$env:OMP_THREAD_LIMIT='1'
Set-Location -LiteralPath '04_月球数据'
foreach ($module in @('test_worlds','precision')) {
    & 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -B -m "psf_affine_worlds.$module"
    if ($LASTEXITCODE -ne 0) { throw "核验失败 $module" }
}
```
