# E025 开发日志　仅四组

**没有正式评价结果。** 本目录只保留已查看的开发输出和当时的调用。不得用这些场景充当验证集。方法见[代码说明](../../../05_算法代码/guarded_detail/)，生成器为 [3c2c03a](https://github.com/fat-dinosaur/lunar-gs/commit/3c2c03a)。运行环境 Windows、py312、NumPy 1.26.4、SciPy 1.17.1，BLAS 单线程。

[开发表](development.csv)按终端原输出转录，均方误差仅保留小数点后四位。每种制度 16 景，同组顺序为近似平地、坑、断坡岩块、宽带起伏。两个制度共用底层随机数。`+` 表示相对 7×7 稳健平面两个误差均少于原值至少约 $10^{-8}$ 平方米，`-` 表示至少一项增大超过同一容差，`.` 为其余情况。开发调用没有保存逐点输出或盲批签收。

| 对照或更新 | 名义下双降 / 变差 | 压力下双降 / 变差 |
|---|---:|---:|
| 自适应频域滤波 wiener | 15 / 1 | 0 / 16 |
| 不扣余量 untaxed | 15 / 1 | 0 / 16 |
| 假设名义噪声 paired | 6 / 0 | 0 / 16 |
| 全区间 guard | 4 / 0 | 0 / 0 |
| 增加区间校准 calibrated | 4 / 0 | 2 / 0 |
| 同尺度帐篷核 control | 4 / 0 | 2 / 0 |

第一轮已知 16 个压力场景中名义校正全部发生退步，覆盖整个噪声区间时全部停步。第二轮沿用同四组，在同一份测量上增加频带能量筛选。两轮共同方法的汇总一致。新增的 2 景均为近似平地，帐篷核也达到相同次数。**没有观察到校准后在坑、断坡或宽带起伏上的双降。** 没有冻结任何正式检验，不能以这 32 景推断安全概率或精细起伏恢复能力。

## 留存的调用

诊断记录供日后核对，未设置自动启动。将仓库中的 `04_月球数据` 和 `05_算法代码` 放入模块搜索路径。开发主种是固定的 0 至 31 字节序列。以下保留当时的开发调用。

```python
from guarded_detail import *
from guarded_detail.operators import *
import relief_fission as rf
import time
data=[]
start=time.time()
for g in range(4):
 for r in rf.generate(bytes(range(32)),g):
    print(*(round(v,3) for v in window(r['y'])),end=' | ')
    out,ds=predict(r['y'],r['zeta'])
    loss=metrics(np.array(list(out.values()))-r["x"])
    m=dict(zip(out,loss))
    data.append((r['family'],r['regime'],m,ds))
print(round(time.time()-start,2),len(data))
for typ in ("nominal","stress"):
 s=[row for row in data if row[1]==typ]
 print(typ)
 for k in data[0][2]:
    l=np.array([m[k] for _,_,m,_ in s])
    delta=np.array([m['plane'] for _,_,m,_ in s])-l
    print(k,*np.mean(l,0).round(4),np.sum(np.min(delta,1)>1e-8),np.sum(np.min(delta,1)<-1e-8),''.join('+' if min(u)>1e-8 else '-' if min(u)<-1e-8 else '.' for u in delta))
```

尚未完成的事项包括核查校准与同时保证是否一致、验证非平地收益、独立保管输入与盲评、明确高斯与其他核的成对判据。需另获授权后再决定是否进行。
