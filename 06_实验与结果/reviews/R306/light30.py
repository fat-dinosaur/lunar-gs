"""Post-hoc ADD30 only. Reconstruct R296 main at the R306 common fine centres."""
import argparse
from hashlib import sha256
from pathlib import Path

# audit sets BLAS limits before importing NumPy.
from audit import encode
import numpy as np

from locked import HERE, LAMPS, SHAPE, TOPS, read_station, setup, need, checked, cut
from split import close, cov

# Published L/main/both/SS/all in R296 at 63e62b35, differences.csv.
COUNTS = {"A":55205, "B":5521, "C":24879}
STEPS = (1, 2, 4, 8, 16)


def strong(l, r, vl, vr, x, y, d):
    # Nonzero interpolation weights only, including the exact-integer exception.
    rx = x-d
    need(np.all((x >= 4) & (x < l.shape[1]-4) & (y >= 4) & (y < l.shape[0]-4)), "left bounds")
    live = (rx >= 4.) & (rx <= l.shape[1]-5)
    rx = np.where(live, rx, 5.)
    k = np.floor(rx).astype(np.int64)
    w = (rx-k)[:, None, None]
    first = np.arange(-4, 5)
    v = y[:, None, None]+first[None, :, None]
    u = x[:, None, None]+first
    a = k[:, None, None]+first
    b = a+(w > 0)
    live &= (vl[v, u] & vr[v, a] & vr[v, b]).all(axis=(1, 2))
    gray = np.rint(255*np.sqrt(np.arange(4096)/4095.))
    lp, ra, rb = l[v, u], r[v, a], r[v, b]
    def mix(left, right):
        return left+w*(right.astype(float)-left)
    centered = []
    for raw, image in ((lp, gray[lp]), (mix(ra, rb), mix(gray[ra], gray[rb]))):
        z = image.reshape(-1, 81)
        z = z-z.mean(axis=1, keepdims=True)
        gx = np.diff(image, axis=2).reshape(-1, 72)
        live &= (raw.mean(axis=(1, 2)) > 64.) & ((raw >= 4090).sum(axis=(1, 2)) < 5)
        live &= (np.einsum("ij,ij->i", z, z)/81 >= 16.) & (np.einsum("ij,ij->i", gx, gx)/72 >= 4.)
        centered.append(z)
    a, b = centered
    def dot(i, j):
        return np.einsum("ij,ij->i", i, j)/81.
    rho = np.divide(dot(a, b), np.sqrt(dot(a, a)*dot(b, b)), out=np.zeros(len(x)), where=live)
    return live & (rho >= .60)


def photo_gate(base, lock, site, fine):
    with checked(base/"eval"/(site+".npz"), lock.ref[site]["reference_sha256"]) as f:
        dt = cut(f["disparity_px"])[fine]
    slab, row, col = np.nonzero(fine)
    x, y = col+400, row+np.asarray(TOPS)[slab]+16
    flags = []
    for label in LAMPS:
        key = site+"_"+label
        with checked(base/"run/inputs"/(key+".npz"), lock.inputs[key]["input_sha256"]) as f:
            camera = [f[name] for name in ("left", "right", "valid_left", "valid_right")]
        good = np.zeros(len(x), bool)
        for start in range(0, len(x), 2048):
            t = slice(start, start+2048)
            good[t] = strong(*camera, x[t], y[t], dt[t])
        flags.append(good)
    both = np.zeros(SHAPE, bool)
    both[fine] = flags[0] & flags[1]
    need(int(both.sum()) == COUNTS[site], "R296 "+site)
    return both


def decomposition(x, y):
    a, b = np.mean(x*x), np.mean(y*y)
    t = .5*(a+b)
    d = .5*np.mean((x-y)**2)
    k = np.mean(x*y)
    avg = np.mean((.5*(x+y))**2)
    close(t, d+k, "cross")
    close(t, avg+.5*d, "lamp mean")
    close(d, .5*((x.mean()-y.mean())**2+(x-y).var()), "D bias")
    close(k, cov(x, y)+x.mean()*y.mean(), "K bias")
    return dict(mean30=x.mean(), mean270=y.mean(), mse30=a, mse270=b, T=t, D=d, K=k,
                avg_mse=avg, diff_bias2=.5*(x.mean()-y.mean())**2, diff_var=.5*(x-y).var(),
                bias_prod=x.mean()*y.mean(), covariance=cov(x, y))


def measure(s, kind, active):
    matches = {step:active[:, :, :-step] & active[:, :, step:] for step in STEPS}
    together = matches[4][:, :, :-12] & matches[16]
    for scope, steps in ((kind, STEPS), (kind+"_start", (4, 16))):
        for lag in steps:
            start = matches[lag] if scope == kind else together
            k, y, x = np.nonzero(start)
            row = dict(site=s.site, scope=scope, lag=lag, centres=int(active.sum()), n=len(x))
            for mode in ("raw", "pc"):
                rec = dict(**row, method=mode)
                if len(x):
                    e = [a[mode] for a in s.errors[:2]]
                    gaps = [(a[k, y, x+lag]-a[k, y, x])*1000. for a in e]
                    rec.update(decomposition(*gaps))
                yield rec


def main(run, polar, write):
    need(sha256((HERE/"ADD30.md").read_bytes()).hexdigest() ==
         "c2b5d9f2bcc2b0e33becd8ab4d81c1346c92c6ab38d1e62ffb1f415978f7d2c7", "ADD30 plan")
    lock = setup(run)
    data = []
    for site in "ABC":
        s = read_station(run, polar, lock, site)
        common = s.regions["lower"] & s.fine[0] & s.fine[1]
        good = photo_gate(polar, lock, site, common)
        data.extend(measure(s, "strong", good))
        data.extend(measure(s, "both", common))
        print(site, int(common.sum()), int(good.sum()), flush=True)
        del s
    path = HERE/"light30.csv"
    content = encode(data)
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(content)
    need(content == path.read_bytes(), "R306 light table")
    print(len(data), "rows", sha256(content).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("polar", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    main(args.run.resolve(), args.polar.resolve(), args.write)
