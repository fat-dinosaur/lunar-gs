# 给 E075 的冻结开关

[预案](PLAN.md)之后仅增加一个拆解读出，事前说明在此。已复算 R362 的旧子集，尚未跑本实现或新例。`strict` 是唯一默认值。主检验固定 `endpoints` 对 `strict`，另列 `admit` 解释「保留查过的端点」与「把第四查移到半步」各自的影响。`admit` 按严格臂的路径查四次，只把槽内票改成四次最佳合格裸分。该拆解不参与选优或替换停用门。

```python
# 将 ellipsoid_gs 加入当前进程模块搜索路径
import match74
import patch75

def compare(inputs, field_d, slopes):
    photo = match74.photo_candidates(*inputs)
    bank = match74.with_field(photo, field_d)
    return {mode: patch75.match(bank, slopes, policy=mode, details=True)
            for mode in ("strict", "admit", "endpoints")}
```

`inputs` 是同一对归一开方灰度和左右相机有效性，`field_d` 为同址视差。纯照片可直接传 photo。原双目、三绝对峰和可选场原解的生成与顺序沿用 [match74](../../../05_算法代码/ellipsoid_gs/match74.py)。同一银行中的斜率、窗口、掩膜和槽位置对所有开关相同；不同斜率方法要分别做这个配对。`slopes` 为 H×W×2 的左图横纵视差导数，默认零。输出默认 H×W 视差，单位 px，符号 uL−uR；`details=True` 返回与 match74 同类的 Match。`block` 默认 4096。

可选 `audit={}` 接收逐槽实测四分、第四个位移、资格、提交视差、裸分、是否可竞争、跨罚区标志和是否曾获选。只在计算结束后写出，不得将审计结果回流筛选。审计记录首三分按中心、负端、正端排列，-2 表示方差无效，未采样槽写 NaN。每个可用槽 4×49 对样本，不复算赢家，不在惩罚断点加查，批量内存随输入大小和槽数增长。`winner=-1` 代表原退路；新开关的 no_peak 泛指无正分槽提交。
