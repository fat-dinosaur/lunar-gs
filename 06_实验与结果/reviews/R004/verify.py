"""离线自检，仅用本目录代码和 CSV，不导入 torch，不重训。"""
from itertools import combinations
from audit import HERE, rows, eq
from masks import Paired, verify
from rays import test_q
import numpy as np


def repro():
    refits = rows(HERE/"refits.csv")
    pairs = rows(HERE/"pairs.csv")
    picks = rows(HERE/"witnesses.csv")
    tables = rows(HERE/"refit_curve.csv")
    for trial in refits:
        def which(row):
            return row["case"] == trial["case"] and row["zone"] == zone

        direct, joint = 0., 0.
        for zone in ("rim","floor"):
            group = list(filter(which,pairs))
            assert [int(g["index"]) for g in group] == list(range(len(group)))
            t,x = (np.array([float(g[k]) for g in group]) for k in ("reference_m","endpoint_m"))
            z = Paired(x,t) if zone=="rim" else Paired(t,x)
            meta, = filter(which,picks)
            k = int(meta["k"])
            idx = list(map(int,meta["selected"].split()))
            assert len(set(idx)) == len(idx) == int(meta["attained"]) >= k
            gain = np.median(z.a[idx])-np.median(z.b[idx])
            eq(gain,meta["gain_m"],2e-11)
            eq(gain,z.atleast(k)[0],2e-11)
            joint += gain
            best = -np.inf
            for row in filter(which,tables):
                v, _, loose = z.fixed(int(row["k"]))
                best = max(v,best)
                for value, name in ((v,"fixed_m"), (loose,"relaxed_m"), (best,"at_least_m")):
                    eq(value,row[name],2e-11)
            if trial["case"]=="1049_4_16":
                # 独立全枚举，原始 n=23、k=18 的坑缘，坑底不能再丢点。
                count, values = 0, []
                for n in range(k,len(t)+1):
                    all_masks = np.array(list(combinations(range(len(t)),n)))
                    count += len(all_masks)
                    scores = np.median(z.a[all_masks],axis=1)-np.median(z.b[all_masks],axis=1)
                    values.append(scores.max())
                print(zone,"masks",count,"best",max(values))
                eq(max(values),gain,2e-11)
                direct += max(values)
        eq(-joint,trial["joint75_m"],2e-11)
        if trial["case"]=="1049_4_16":
            eq(-direct,trial["joint75_m"],2e-11)
    print("witnesses and curves passed")


def examples():
    # 75% 时，分开选掩膜可过于乐观。常量差下任意共同子集的差保持为 1。
    p = Paired([0,2,4,6],[1,3,5,7])
    assert p.atleast(3)[0] == -1 and p.fixed(3)[2] == 1
    # 1% 是单项条件，删前 0.5 分位在第二项，删除尾项后跳到第一项。
    mass = np.array([.4951,.495,.0099])
    assert np.searchsorted(np.cumsum(mass),.5) == 1
    assert np.searchsorted(np.cumsum(mass[:2]/mass[:2].sum()),.5) == 0
    assert abs(24*.0099-.2376)<1e-14
    # 保留同一开关时，两条射线始终相同，独立取端点放宽到 2。
    z = np.array([2.,0.])
    for keep in ([0],[1],[0,1]):
        assert z[keep].mean()-z[keep].mean() == 0
    assert z.max()-z.min() == 2


if __name__ == "__main__":
    verify()
    test_q()
    examples()
    repro()
