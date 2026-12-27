"""R200 PLAN item 1: interpolate the second image. Keep the first-image variant intact."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from study import HERE, csv_text, cases, need, est, np, psutil, perf_counter


def second(a, b):
    """Group on the first grid. For a global displacement d compare A(v) and B(v+d)."""
    _, plus, minus = est.design(a)
    d = np.arange(-250, 251)*.001
    bx = np.interp(est.X[:, None]+d, np.arange(-17, 18)*est.DX, b)
    loss = (a[1:-1, None]-bx)**2
    def best(ids):
        return float(d[np.argmin(loss[ids].sum(axis=0))]) if len(ids) >= 2 else None
    p, n = best(plus), best(minus)
    avg = (p+n)/2 if p is not None and n is not None else None
    return p, n, avg


def records(order):
    for r in cases(order):
        p, n, avg = second(r["a"], r["b"])
        trans = second(r["a"], r["transport"]) if "transport" in r else (None,)*3
        yield dict(key=r["key"], group=r["group"], order=order, d_m=r["effective"][16],
                   z_disparity_m=r["terrain"][16], plus=p, minus=n, mean=avg,
                   plus_transport=trans[0], minus_transport=trans[1], mean_transport=trans[2])


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--record"]), "ssd_second.py [--record]")
    start = perf_counter()
    a, b = list(records(5)), list(records(9))
    need(len(a)==len(b)==162 and [r["key"] for r in a]==[r["key"] for r in b], "pairing")
    print("quadrature_changes", [(r["key"], k) for r,s in zip(a,b)
          for k in ("plus","minus","mean","mean_transport") if r[k]!=s[k]])
    for group in dict.fromkeys(r["group"] for r in a):
        all_rows = [r for r in a if r["group"]==group]
        valid = [r for r in all_rows if r["mean"] is not None]
        same = [r for r in valid if r["plus"]*r["minus"]>0]
        errors = [abs(r["mean"]-r["z_disparity_m"]) for r in valid]
        print(group, len(valid), len(all_rows), "mae_max_m", np.mean(errors), max(errors),
              "same_opposite", len(same), sum(r["plus"]*r["minus"]<0 for r in valid),
              "close_false", sum(abs(r["plus"]-r["minus"])<=.01 and
                  abs(r["mean"]-r["z_disparity_m"])>.01 for r in same))
    print("s", perf_counter()-start, "peak_MiB", psutil.Process().memory_info().peak_wset/2**20)
    text = csv_text(a+b)
    path = HERE/"ssd_second.csv"
    if sys.argv[1:]:
        with path.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    else:
        need(path.read_text("ascii")==text, path)
