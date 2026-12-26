"""无参考同帧差分。固定边有向 a→b，δ 为 gs 减对照，长度单位均为 m。"""
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite, floor, pi

METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
CONTROLS = ("inverse", "stereo", "prior", "joint", "plane")
GS = METHODS.index("gs")


def require(ok, name):
    if not ok:
        raise ValueError(name)


@dataclass(frozen=True)
class Beam:
    key: str
    orbit: int
    site: str
    frame: int
    spot: int
    es: tuple
    disc: tuple | None
    point: tuple | None
    reason: str = ""


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    inv_weight: int
    bin15: int


def vector_ok(z):
    return z is None or (len(z) == 6 and all(type(t) in (float, int) and isfinite(t) for t in z))


def dual_lower(es, point, disc):
    """盘心 P1 单元完全在 D5 内，利用重心坐标构造积分对偶下界。"""
    require(len(es) == 2 and all(isfinite(v) for v in (*es, point, disc)), "亚格坐标或点值")
    u, v = (x/1.5-floor(x/1.5) for x in es)
    q = (1-max(u, v), abs(u-v), min(u, v))
    factor = pi*2.5**2/(1.5**2/2)
    low = min(0., factor*(12*min(q)-3))
    high = max(0., factor*(12*max(q)-3))
    return max(abs(disc), abs(2*point-(high+low)*disc)/(high-low))


def split(da, db, aa=None, ab=None):
    """单边的两级抵消。无 A 时不把未知盘内相消当成零。"""
    require(isfinite(da) and isfinite(db), "非有限读出")
    c, d = abs(da)+abs(db), abs(db-da)
    move = 2*min(abs(da), abs(db)) if (da > 0 and db > 0) or (da < 0 and db < 0) else 0.
    require(abs(c-d-move) <= 1.e-12*max(1., c), "共移恒等式")
    require((aa is None) == (ab is None), "端点 A 单边缺失")
    if aa is None:
        a = loss = None
    else:
        require(isfinite(aa) and isfinite(ab) and aa >= abs(da) and ab >= abs(db), "A 下界")
        a, loss = aa+ab, (aa-abs(da))+(ab-abs(db))
    return dict(d_a=da, d_b=db, A_a=aa, A_b=ab, C_a=abs(da), C_b=abs(db),
                signed=db-da, A=a, C=c, D=d, disc_loss=loss, move_loss=move)


def rows(beams, edges, control="inverse", amplitudes=None):
    """一组对照。amplitudes 为该对照端点键到 A 的完整映射，或整体不提供。"""
    require(control in CONTROLS, "无效对照")
    other = METHODS.index(control)
    points = {s.key: s for s in beams}
    require(len(points) == len(beams), "重复束")
    for s in beams:
        require(isinstance(s.key, str) and s.key and type(s.frame) is int and type(s.spot) is int,
                "束键或记录类型")
        require(vector_ok(s.disc) and vector_ok(s.point), "方法缺项或非有限值")
        require(s.disc is None or s.point is not None, "盘完整但点缺失")
    seen, answers = set(), []
    for edge in edges:
        require(type(edge.inv_weight) is int and edge.inv_weight > 0 and type(edge.bin15) is int
                and 0 <= edge.bin15 < 12, "权重或方位")
        require(edge.a in points and edge.b in points and (edge.a, edge.b) not in seen, "缺束或重边")
        seen.add((edge.a, edge.b))
        x, y = points[edge.a], points[edge.b]
        require((x.orbit, x.site, x.frame) == (y.orbit, y.site, y.frame) and x.spot < y.spot, "同帧方向")
        ok = x.disc is not None and y.disc is not None
        if ok:
            da, db = (s.disc[GS]-s.disc[other] for s in (x, y))
            args = [] if amplitudes is None else [amplitudes[s.key] for s in (x, y)]
            metrics = split(da, db, *args)
            # 复查原计分次序，先求各法高差再相减。
            raw = (y.disc[GS]-x.disc[GS])-(y.disc[other]-x.disc[other])
            require(abs(raw-metrics["signed"]) <= 1e-8, "浮点运算顺序差")
            ta, tb = (s.point[GS]-s.point[other] for s in (x, y))
            point = abs(tb-ta)
            la, lb = dual_lower(x.es, ta, da), dual_lower(y.es, tb, db)
            if args:
                require(la <= args[0]+1.e-8 and lb <= args[1]+1.e-8, "幅度低于 P1 对偶下界")
            bound = la+lb
        else:
            metrics = dict.fromkeys(split(0., 0.))
            ta = tb = la = lb = point = raw = bound = None
        answers.append(dict(orbit=x.orbit, site=x.site, frame=x.frame, a=x.key, b=y.key,
                            spot_a=x.spot, spot_b=y.spot, bin15=edge.bin15,
                            inv_weight=edge.inv_weight, control=control, active=ok,
                            reason_a=x.reason, reason_b=y.reason, **metrics,
                            t_a=ta, t_b=tb, lower_a=la, lower_b=lb, A_lower=bound,
                            D_point=point, signed_edge_order=raw))
    return answers


def graph(rows):
    """仅数边涉及的顶点。孤立顶点不改变秩。"""
    parent = {}

    def root(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for r in rows:
        a, b = root(r["a"]), root(r["b"])
        parent[a] = b
    components = len({root(x) for x in parent})
    rank = len(parent)-components
    return dict(vertices=len(parent), components=components, rank=rank, redundant=len(rows)-rank)


def ratio(a, b):
    return a/b if a is not None and b else None


def reduction(records, weights):
    """给定任意共同非负权重的保留量，无效行不贡献。"""
    require(len(weights) == len(records) and all(isfinite(w) and w >= 0 for w in weights), "共同非负权")
    use = [(r, float(w)) for r, w in zip(records, weights) if r["active"] and w > 0]
    available = [r["A"] is not None for r, _ in use]
    require(not any(available) or all(available), "同一层不得仅部分填入 A")
    out = {}
    for k in ("A", "C", "D", "disc_loss", "move_loss", "D_point", "A_lower"):
        out[k] = (None if k in ("A", "disc_loss") and not any(available)
                  else fsum(w*r[k] for r, w in use))
    out["D_edge_order"] = fsum(w*abs(r["signed_edge_order"]) for r, w in use)
    out.update(disc_loss_lower=out["A_lower"]-out["C"],
               endpoint_A=None if out["A"] is None else out["A"]/2, endpoint_C=out["C"]/2,
               disc_fraction=ratio(out["disc_loss"], out["A"]),
               move_fraction=ratio(out["move_loss"], out["C"]), retained_fraction=ratio(out["D"], out["A"]))
    return out


def mass(r):
    return Fraction(1, r["inv_weight"])


def summarize(records):
    """不重分配失败权重。full 只声明预测全交付时的理论界，不代表参考齐全。"""
    require(records and len({r["control"] for r in records}) == 1, "空集或混合对照")
    active = [r for r in records if r["active"]]
    total = sum(map(mass, records), Fraction())
    valid = sum(map(mass, active), Fraction())
    fixed = reduction(records, list(map(mass, records)))
    conditional = reduction(active, [mass(r)/valid for r in active]) if valid else None
    return dict(n=len(records), usable=len(active), planned_mass=str(total), active_mass=str(valid),
                coverage=float(valid/total), planned_graph=graph(records), active_graph=graph(active),
                fixed=fixed, conditional=conditional,
                full_cap_m=conditional["D"] if len(records) == len(active) else None)


def overview(records, orbits):
    groups = {o: [r for r in records if r["orbit"] == o] for o in orbits}
    require(len(groups) == len(orbits) and sum(map(len, groups.values())) == len(records), "轨道集合")
    require(all(sum(map(mass, g), Fraction()) == Fraction(1, len(orbits)) for g in groups.values()),
            "逐轨权重不合")
    ans = summarize(records)
    ans["by_orbit"] = {str(o): summarize(v) for o, v in groups.items()}
    retained = {o: sum((mass(r) for r in g if r["active"]), Fraction()) for o, g in groups.items()}
    ans["equal_orbit_conditional"] = None
    if all(retained.values()):
        weights = [mass(r)/retained[r["orbit"]]/len(orbits) for r in records]
        ans["equal_orbit_conditional"] = reduction(records, weights)
    return ans
