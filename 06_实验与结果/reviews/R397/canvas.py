"""只重画封存的八个完整场。保留独立第三实现和原纯画布的数值对照。"""
import evidence as e
from evidence import np
import physical


def diff(a, b):
    x = np.abs(a-b)
    e.need(np.isfinite(x).all(), "finite")
    return float(x.max(initial=0.))


def run(d):
    import naive
    folder = d.out/"canvas"
    folder.mkdir()
    rows = {}
    for role in e.ARMS:
        state, trace, sealed = d.fixed(role)
        # R389 只调用纯颜色画布，不运行其检查、原选择或审计入口。
        ref = naive.render(d.k, state)["image"]
        third, layers, stats = physical.full(d.k, state, d.n)
        if role in e.ARMS[:3]:
            stats["vs_old_cpu"] = diff(ref, e.image(d.lock/role/"cpu.npz"))
        bad = np.abs(sealed-ref) > 1.e-7
        stats.update(naive_vs_third=diff(ref, third), sealed_vs_naive=diff(sealed, ref),
                     over=int(bad.sum()), over_by_eye=bad.sum((1, 2)).tolist(),
                     over_outside=int((bad & (layers == 0)).sum()),
                     over_single=int((bad & (layers == 1)).sum()),
                     over_overlap=int((bad & (layers > 1)).sum()))
        np.savez(folder/(role+".npz"), ref=ref, third=third, layers=layers)
        rows[role] = stats
        print(role, stats["over"], stats["sealed_vs_naive"], stats["naive_vs_third"], e.check(),
              flush=True)
    e.put(folder/"stats.json", rows)


if __name__ == "__main__":
    run(e.open_data())
