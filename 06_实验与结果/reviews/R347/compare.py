"""R347 公开独立回放。只读人工数值表，不依赖候选程序。"""
import csv
import math
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from roots.exact import adam

lr = .01
eps = 1.e-8


class One:
    def __init__(self, x=0., dtype=torch.float32, rate=lr):
        self.x = torch.nn.Parameter(torch.tensor([x], dtype=dtype))
        self.rate = rate
        self.opt = torch.optim.Adam([self.x], lr=rate, eps=eps, foreach=False)

    def prior(self):
        st = self.opt.state.get(self.x)
        if not st:
            return 0., 0., 1
        return float(st["exp_avg"]), float(st["exp_avg_sq"]), int(st["step"])+1

    def apply(self, value):
        old = self.x.item()
        self.x.grad = torch.full_like(self.x, value)
        self.opt.step()
        return (old-self.x.item())/self.rate


def forward(prior, x):
    m, v, t = prior
    mean = (.9*m+.1*x)/(1-.9**t)
    rms = math.sqrt((.999*v+.001*x*x)/(1-.999**t))
    return mean/(rms+eps)


def oracle(prior, intended, bound):
    # 有理数对应给定十进制超参数和实际读出的二进制状态，返回最近步和最小模合法梯度
    m, v, t = prior
    a = adam(m, v, t, "0.9", "0.999", "1e-8", 1, intended, (-bound, bound))
    return float(a.chosen.decimal()), float(a.step.decimal()), bool(a.roots or a.ray)


def scalar():
    # 重放人工标量输入和已测送入梯度，直接读取参数变化
    cases = [(0, 0., .1, 1., .9999999900000002),
             (1, 1., 0., -.9, 0.),
             (1, 1., 0., -15*math.sqrt(.001), .28630124716615),
             (1, 1., 1., .01971883293008308, .6846058776816236),
             (1, 0., 0., 1., .7441368130459295),
             (999, 0., .1, 1., 2.5145660803302583),
             (1, 1., -.2, -1.35185967622108, -.2)]
    for n, old, goal, injected, observed in cases:
        a = One(dtype=torch.float64)
        for _ in range(n):
            a.apply(old)
        st = a.prior()
        out = a.apply(injected)
        assert abs(out-observed) < 1.e-9 and abs(out-forward(st, injected)) < 1.e-9
        print("scalar", n+1, goal, round(out, 10))
    for n in (0, 1, 999):
        t = n+1
        # 零矩非首步也能按真实时钟直接解出有限梯度
        b, d = .1/(1-.9**t), .001/(1-.999**t)
        g = .1*eps/(b-.1*math.sqrt(d))
        assert abs(forward((0., 0., t), g)-.1) < 1e-12

    a = One(1024., rate=1.e-5)
    assert abs(forward(a.prior(), eps)-.5) < 1e-12 and a.apply(eps) == 0
    # 实际更新也展示等步异史
    for sign, g in zip((-1, 1), (.403755979410, 3.485769403397)):
        x = One(dtype=torch.float64)
        x.apply(1.)
        assert abs(x.apply(g)-.9) < 1e-9
        assert sign*x.apply(-2.) > 0


def sequence():
    with (here/"constant.csv").open(encoding="utf-8") as fd:
        rows = list(csv.reader(fd))[1:]
    assert len(rows) == 64
    log, other = One(), One()
    direct = torch.tensor(0., dtype=torch.float32)
    clipped, same_bad, other_bad = [], [], []
    worst = [0.]*6
    sums = [0.]*4
    for t, line in enumerate(rows, 1):
        k, target, aux, sent, observed = map(float, line)
        assert k == t
        # 恒定单位输入，年龄在每次完成后加一，列中只有自身
        envelope = min(1., (10+3*t)/40)*min(1., (15+7*(t-1))/50)
        assert abs(aux-envelope) < 2.e-7 and abs(target-.625*envelope) < 1.e-5
        st = log.prior()
        radius = 15*math.hypot(math.sqrt(st[1]), aux, 1.e-12)
        cap = .92*.1*math.sqrt((1-.999**t)/.001)/(1-.9**t)
        if target > cap:
            clipped.append(t)
        # 一次只换当前步，检查原请求在同一先验矩和同一梯度盒内是否可达
        a, _, possible = oracle(st, target, radius)
        if not possible:
            same_bad.append(t)
        assert abs(a) <= radius and abs(forward(st, a)-target) < 1.e-9
        assert abs(sent) < radius
        value = log.apply(sent)
        assert abs(value-observed) < 1.e-5

        # 持续以最小模合法根替换，后续必须读取替换后的状态
        alt = other.prior()
        size = 15*math.hypot(math.sqrt(alt[1]), aux, 1.e-12)
        g, projection, ok = oracle(alt, target, size)
        if not ok:
            other_bad.append(t)
        actual = other.apply(g)
        before = direct.item()
        direct.sub_(lr*target)
        applied = (before-direct.item())/lr
        diff = [abs(target-value), abs(value-min(target, cap)) if t > 1 else 0.,
                abs(actual-projection), abs(actual-target), abs(applied-target), abs(value-observed)]
        worst = list(map(max, worst, diff))
        sums = [u+v for u, v in zip(sums, [target, value, actual, applied])]
    assert clipped == list(range(7, 47)) and not same_bad
    assert max(worst[1], worst[2], worst[4]) < 1e-5
    print("64 steps: capped", len(clipped), "same-history unreachable", same_bad,
          "separate-history unreachable", other_bad)
    print("worst: target, cap after first, projected, alternate, direct, table", worst)
    print("sums: requested, measured, alternate, direct", sums)
    print("ending prior (m, v, next):", log.prior(), other.prior())
    # 补充压力。关掉控制后的同一个微小负梯度，检查隐藏历史是否方向相反。
    release = [x.apply(-1.e-6) for x in (log, other)]
    assert release[0] > 0 > release[1]
    print("same release", release)


def geometry():
    # 一步目标是中点不动。首步改成两个各自非零的梯度后，直接求实际 Adam 步
    u, d = One(4.), One(1.)
    h, k = u.apply(.0073125), d.apply(.014625)
    assert abs(h-.5*k-.5) < 2e-6 and abs(k-.99999904632568) < 1e-6
    print("midpoint leak", h-.5*k)
    # 两步人工线性损失。中点与视差方向的影子原梯度分别为 (1,-3),(0,6)
    u, d = One(4.), One(1.)
    u.apply(.0975)
    d.apply(0.)
    def shadow(x, y):
        return (.9*x+y)/1.9/(1.5*math.sqrt((.999*x*x+y*y)/1.999)+1e-12)
    intended = .176*(shadow(1., -3.)+.5*shadow(0., 6.))
    st = u.prior()
    limit = 15*math.sqrt(st[1]+1.e-24)
    lower = forward(st, -limit)
    assert limit < 9*st[0] and lower > 0 > intended
    _, closest, ok = oracle(st, intended, limit)
    assert not ok and abs(lower-closest) < 1e-10
    actual = u.apply(-limit)
    assert abs(actual-.28629302978515625) < 1e-6
    print("u wrong sign", intended, closest, actual, "d", d.apply(1.056))
    # 单纯坐标缩放不保持四元数切平面
    radial = .8*One(.8).apply(-.0585)+.6*One(.6).apply(.078)
    assert abs(radial+.2) < 2.e-6
    print("radial component", radial)
    # 同一新行，三种真实状态，影子请求一致
    req = .12/(1.9*1.6)
    ys = []
    for mode in ("reset", "keep_clock", "inherit"):
        child = One()
        if mode != "reset":
            child.apply(.0975 if mode == "inherit" else 0.)
            with torch.no_grad():
                child.x.zero_()
        g = .12 if mode != "inherit" else oracle(child.prior(), req, 1.8)[0]
        ys.append(child.apply(g))
    assert abs(ys[0]-1) < 1e-6 and abs(ys[1]-.744137) < 1e-6 and abs(ys[2]-req) < 1e-6
    print("newborn", req, ys)
    # 单行是否进入控制由另一行的饱和事件决定。固定自身历史和原梯度。
    unaffected = []
    for active in (False, True):
        z = One()
        z.apply(1.)
        cap = .92*math.sqrt(1.999)/1.9
        chosen = oracle(z.prior(), cap, 15.)[0] if active else 1.
        unaffected.append(z.apply(chosen))
    assert abs(unaffected[0]-1) < 1.e-6 and abs(unaffected[1]-.684606) < 1.e-6
    print("inactive neighbor", unaffected)


def nonintervention():
    # 两个光滑强凸目标。关门后真实路径没有区分信息。
    second = []
    for a in (0., 2.):
        f = One(dtype=torch.float64, rate=1+eps)
        def query(x):
            return x+.5*x*x+a*x**4/4, 1+x+a*x**3, 1+3*a*x*x
        assert query(0.) == (0., 1., 1.)
        f.apply(query(0.)[1])
        assert abs(f.x.item()+1.) < 1.e-12
        second.append(f.apply(query(f.x.item())[1]))
    assert second[0] > 0 > second[1]
    print("uncontrolled step 2", second)
    assert 1/(1+eps) > math.sqrt(1.999)/1.9


if __name__ == "__main__":
    if not __debug__ or torch.get_num_threads() != 1:
        raise RuntimeError("须启用断言与单线程")
    print("CPU torch", torch.__version__)
    scalar()
    sequence()
    geometry()
    nonintervention()
    print("OK")
