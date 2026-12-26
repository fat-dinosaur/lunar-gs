"""R003，单独复算 free。作者目录仅读配置和汇总，不导入任何作者模块。"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]/"02_高斯泼溅学习"/"active_design"
CONFIG = json.loads((SOURCE/"design.json").read_text(encoding="utf8"))
POLICIES = ("angle","separate","center","hull","mean5")
CUT = ndtri(1-CONFIG["alpha"])
SD = np.hypot(CONFIG["sigma_new"], np.sqrt(2)*CONFIG["sigma_ref"])
R = CONFIG["grid_half_m"]
PAD = CONFIG["pad_m"]
axis = np.arange(-R,R+1,dtype=float)
XX, YY = np.meshgrid(axis,axis)
X, Y = XX.ravel(), YY.ravel()
A, B, W = np.array(CONFIG["templates_xy_width_m"]).T[:,:,None]
H = np.exp(-((X-A)**2 + (Y-B)**2)/(2*W**2))
HX, HY = (A-X)*H/W**2, (B-Y)*H/W**2

# 通过显式卷积矩阵求首图梯度。外圈恰为四倍核宽。
assert CONFIG["guide_smoothing_m"] == 1 and PAD == 4
full = np.arange(-R-PAD,R+PAD+1,dtype=float)
dx = full[None,:]-axis[:,None]
kernel = np.exp(-dx*dx/2)*(abs(dx)<=4)
kernel /= kernel.sum(axis=1)[:,None]
deriv = kernel*dx


def nearest(z):
    """Wolfe 活跃集最小范数法，直接在像素空间求仿射投影。每行一个顶点。"""
    n = len(z)
    norms = np.sum(z*z,axis=1)
    scale = max(np.max(norms), 1e-16)
    active = [int(np.argmin(norms))]
    p = np.zeros(n)
    p[active] = 1
    for _ in range(50):
        v = p@z
        j = int(np.argmin(z@v))
        if v@v - z[j]@v <= 2.e-12*scale:
            assert abs(p.sum()-1) < 1.e-10 and p.min() >= -1.e-12
            return v
        assert j not in active
        active.append(j)
        for _ in range(n+1):
            base = z[active[0]]
            diff = (z[active[1:]] - base).T
            t = np.linalg.lstsq(diff,-base,rcond=1.e-12)[0]
            q = np.zeros_like(p)
            q[active] = np.r_[1-t.sum(),t]
            if np.min(q) >= 0:
                p = q
                break
            neg = q < 0
            alpha = np.min(p[neg]/(p[neg]-q[neg]))
            p += alpha*(q-p)
            p[p < 1.e-14] = 0.
            p /= p.sum()
            active = list(np.flatnonzero(p))
    raise AssertionError("closest point failed")


def choose(guide,t,d):
    f = (kernel@guide@kernel.T).ravel()
    gx = (kernel@guide@deriv.T).ravel()
    gy = (deriv@guide@kernel.T).ravel()
    nuisance = np.column_stack((np.ones_like(X),f,gx,gy,X*gy-Y*gx))
    geom = -H*(t[:,0,None]*gx+t[:,1,None]*gy)[:,None,:]
    sun = f*(d[:,0,None,None]*HX+d[:,1,None,None]*HY)
    signals = np.vstack((geom,sun)).reshape(-1,X.size).T
    coeff = np.linalg.lstsq(nuisance, signals, rcond=1e-10)[0]
    g, l = np.split((signals-nuisance@coeff).T.reshape(-1,len(H),len(X)),2)
    z = g+l
    vec = np.array([nearest(i) for i in z])
    score = np.linalg.norm(vec,axis=1)
    assert score.min() > 1.e-10
    w = vec/score[:,None]
    separate = np.array([np.linalg.norm(nearest(i)) for i in np.concatenate((g,l),axis=2)])
    criteria = (np.linalg.norm(t,axis=1), separate, np.linalg.norm(z[:,0],axis=1),
                score, np.sum(np.mean(z,axis=1)*w,axis=1))
    return np.argmax(criteria,axis=1), w, score


def draw(trial):
    """按已公开的随机量顺序独立采样。姿态等隐藏量不传入 choose。"""
    c = CONFIG
    rng = np.random.default_rng([c["seed"],trial])
    n = c["candidate_count"]
    family = rng.choice(c["textures"])
    phase, angle = rng.uniform(0,2*np.pi,2)
    width = rng.uniform(3.3,6.)
    ca,sa = np.cos(angle),np.sin(angle)

    def level(x,y):
        if family == "plain":
            return np.full_like(x,.43)
        u = x*ca + y*sa
        if family == "stripes":
            return .43 + .16*np.cos(.69*u+phase)
        bell = np.exp(-((x-np.cos(phase))**2+(y-np.sin(phase))**2)/(2*width**2))
        if family == "bright":
            return .2 + .45*bell
        if family == "dark":
            return .64 - .42*bell
        assert family == "mixed"
        return .43+.105*np.cos(.72*u+phase)+.07*np.sin(.50*(y*ca-x*sa)-phase)-.08*bell

    clean = level(*np.meshgrid(full,full))
    noise, split = rng.normal(0,c["sigma_ref"],(2,*clean.shape))
    guide = clean+noise+split
    anchor = (clean+noise-split)[PAD:-PAD,PAD:-PAD].ravel()

    def vectors(name):
        size = rng.uniform(*c[name],n)
        phi = rng.uniform(0,2*np.pi,n)
        return np.column_stack([np.cos(phi),np.sin(phi)])*size[:,None]

    t, d = vectors("camera_tangent_range"),vectors("sun_delta_range")
    sx, sy, roll, gain, bias = rng.uniform(-1,1,5)*np.array([
        c["max_shift_m"],c["max_shift_m"],c["max_roll_rad"],
        c["max_gain_deviation"],c["max_offset"]])
    rng.random(2)  # 跳过模板外椭圆中心的方向及半径。
    future = rng.normal(0,c["sigma_new"],(n,len(X)))
    hidden = rng.integers(len(H))
    picks,w,h = choose(guide,t,d)
    a = c["depth_m"]
    qx = np.cos(roll)*X - np.sin(roll)*Y+sx
    qy = np.sin(roll)*X + np.cos(roll)*Y+sy
    null = (1+gain)*level(qx,qy)+bias
    tx, ty = t.T[:,:,None,None]
    r = np.zeros((n,len(H),len(X)))
    for _ in range(6):
        u, v = qx-r*tx, qy-r*ty
        f = np.exp(-((u-A)**2+(v-B)**2)/(2*W**2))
        fx, fy = f*(A-u)/W**2, f*(B-v)/W**2
        r -= (r-a*f)/(1+a*(tx*fx+ty*fy))
    assert np.max(abs(r-a*f)) < 1e-12
    s0x, s0y = c["reference_sun"]
    dx, dy = d.T[:,:,None,None]
    ratio = 1+a*(dx*fx+dy*fy)/(1+a*(s0x*fx+s0y*fy))
    alt = (1+gain)*level(u,v)*ratio+bias
    means = np.concatenate((np.broadcast_to(null,(n,1,len(X))),alt),axis=1)
    projected = (w[:,None,:]*(means-level(X,Y))).sum(axis=2)/SD
    sample = projected+((level(X,Y)-anchor+future)*w).sum(axis=1)[:,None]/SD
    return np.column_stack((picks,projected[picks,0], projected[picks,1+hidden],
                            projected[picks,1:],a*h[picks]/SD,
                            sample[picks,0] > CUT, sample[picks,1+hidden] > CUT))


def summarize(batch, cut):
    stats = []
    for i,policy in enumerate(POLICIES):
        v = batch[:,i]
        null = ndtr(v[:,1]-cut[i])
        by_shape = ndtr(v[:,3:8]-cut[i])
        table = dict(policy=policy, cut=cut[i], false_alarm=null.mean(),
                     p05_null=np.percentile(null,5), p95_null=np.percentile(null,95),
                     max_null=null.max(), n_null_gt_10=int((null>.10).sum()),
                     different_from_target=int((v[:,0]!=batch[:,3,0]).sum()))
        for name,z in (("power",ndtr(v[:,2]-cut[i])), ("mean5",by_shape.mean(axis=1)),
                       ("worst5",by_shape.min(axis=1))):
            ref = ndtr(batch[:,3,2]-cut[3])
            if name != "power":
                pool = ndtr(batch[:,3,3:8]-cut[3])
                ref = pool.mean(axis=1) if name == "mean5" else pool.min(axis=1)
            table[name] = z.mean()
            table["delta_"+name] = (ref-z).mean()
            table["se_"+name] = (ref-z).std(ddof=1)/np.sqrt(len(z))
        table.update(predicted=ndtr(v[:,8]-cut[i]).mean())
        if cut[i] == CUT:
            table.update(null_hits=int(v[:,9].sum()),pit_hits=int(v[:,10].sum()))
        stats.append(table)
    return stats


def compare(rows):
    with (SOURCE/"results"/"summary.csv").open(encoding="utf8") as stream:
        base = {r["policy"]:r for r in csv.DictReader(stream) if r["condition"] == "free"}
    diffs = []
    for row in rows:
        if row["policy"]=="mean5":
            continue
        source = base[row["policy"]]
        for key in row.keys() & source.keys()-{"policy"}:
            error = abs(float(source[key])-row[key])
            if isinstance(row[key],int):
                assert error == 0, (key,error)
            diffs.append(error)
    assert max(diffs) < 2.e-7
    return max(diffs),len(diffs)


def run():
    count = CONFIG["trials"]
    assert count == 384 and len(H)==5
    original = np.stack([draw(i) for i in range(count)])
    fixed = np.full(len(POLICIES),CUT)
    base = summarize(original,fixed)
    err,fields = compare(base)
    print("Original fields checked",fields,"maximum difference",err,flush=True)
    cut = np.array([brentq(lambda z: ndtr(original[:,i,1]-z).mean()-CONFIG["alpha"],0.,5.)
                    for i in range(len(POLICIES))])
    extra = np.stack([draw(i+4480) for i in range(count)])
    groups = (("0-383","default",base),("4480-4863","default",summarize(extra,fixed)),
              ("4480-4863","calibrated",summarize(extra,cut)))
    with (HERE/"paired.csv").open("w",encoding="utf8",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=["trials","threshold",*base[0]],lineterminator="\n")
        out.writeheader()
        for trials,threshold,rows in groups:
            for row in rows:
                vals = {k: f"{v:.10g}" if isinstance(v,(float,np.floating)) else v
                        for k,v in row.items()}
                out.writerow(dict(trials=trials,threshold=threshold,**vals))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
