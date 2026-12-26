"""Export all 144 fixed cells and retain the per-subpixel endpoint logs locally."""
import numpy as np

from grid import K, B, G, STEPS, xy, rays, out, label, designs, save
from physics import box, hit
from projection import project, select, trace, surface, uncertainty, unsafe


def records(fields, prefix, a):
    for name in ("ids", "A", "T", "U", "cut", "cap", "early", "gap", "kept", "mo", "mu"):
        value = getattr(a, name)
        if name == "ids":
            value = value.astype(np.int16)
        fields[prefix+"_"+name] = value


def run(n, q, i, j, folder, ref):
    key = label(n, q, i, j)
    x, y = xy(n, i, j)
    u, v = rays(q)
    tile = tuple(np.floor((q*a+(9*q-1.)*.5)/16.)[:, None] for a in (u, v))
    offsets = [d*sign for d in STEPS for sign in (-1., 1.)]
    base = project(x, y, n, q, K, deriv=True)
    ends = [project(x, y, n, q, K+step) for step in offsets]
    bare = project(x, y, n, q, K, low=False, deriv=True)
    normal = project(x, y, n, q, K, normal=True, deriv=True)
    ids, mask = select(x, y, u, v, q, n, [base, bare, normal, *ends])
    args = x, y, ids, mask, u, v, tile
    o = trace(base, *args, deriv=True, peak=True)
    z = trace(bare, *args, deriv=True)
    nm = trace(normal, *args, deriv=True)
    kernel = surface(x, y, n, u, v, ids, mask)
    deriv, center, shape, mass = o.parts
    dp = hit(u, v)[-1].mean()
    do, du = deriv.ordered.mean(), deriv.plain.mean()
    orig = o.A.mean()
    cprime, aprime = o.direct_c.mean(), deriv.cover.mean()
    normalized = (o.signal.mean()-B*(1.-orig))/orig
    after = (cprime+(B-normalized)*aprime)/(orig*G)
    combined = dict(key=key, n=n, q=q, ix=i, iy=j, num=len(x), Do=do, Du=du, Dp=dp, Dinf=ref,
                    transp=do-du, remainder=du-dp, aperture=dp-ref, relative=(do-ref)/abs(ref),
                    Dcenter=center.ordered.mean(), Dshape=shape.ordered.mean(),
                    Dlocal=deriv.local.mean(), Dfront=deriv.front.mean(),
                    Dmass=mass.ordered.mean(), Du_mass=mass.plain.mean(),
                    Dnormal=nm.parts[0].ordered.mean(), Du_normal=nm.parts[0].plain.mean(),
                    Dbare=z.parts[0].ordered.mean(), Du_bare=z.parts[0].plain.mean(),
                    Dreversed=o.reverse.parts[0].ordered.mean(),
                    Dpeak=o.peak.parts[0].ordered.mean(), peak_ties=int((o.peak.gap <= 1e-12).sum()),
                    Dsurface=kernel.mean(), mean_m=o.mo.mean(), C=o.signal.mean(), dC=cprime,
                    A=orig, dA=aprime, T=o.T.mean(), after=after,
                    weight_sum=o.U.mean(), min_coverage=o.A.min(), min_depth_gap=o.gap.min(),
                    used_min=o.kept.min(), used_max=o.kept.max(), culled=o.cut.sum(),
                    control_error=o.control, bad=int(unsafe(o).sum()))
    fields = dict(red=o.signal, tag=o.encoded, direct=deriv.local, front=deriv.front,
                  ordered=deriv.ordered, plain=deriv.plain, slope_cov=shape.ordered,
                  slope_center=center.ordered, reverse=o.reverse.parts[0].ordered,
                  peak=o.peak.parts[0].ordered, surface=kernel, radius=base.radius)
    records(fields, "o", o)
    tests = []
    for idx, h in enumerate(STEPS):
        a = trace(ends[2*idx], *args)
        b = trace(ends[2*idx+1], *args)
        changes = uncertainty(a, o) | uncertainty(b, o)
        invalid = unsafe(o) | unsafe(a) | unsafe(b)
        records(fields, f"l{idx}", a)
        records(fields, f"r{idx}", b)
        yo, yu = (b.mo-a.mo)/(2*h), (b.mu-a.mu)/(2*h)
        fields[f"fd{idx}"] = np.array([yo, yu])
        tests.append(dict(key=key, power=10+idx, step=h, events=int(changes.sum()), invalid=int(invalid.sum()),
                          ordered=yo.mean(), plain=yu.mean(), err_o=abs(yo.mean()-do), err_u=abs(yu.mean()-du),
                          max_ray=max(abs(yo-deriv.ordered).max(), abs(yu-deriv.plain).max()),
                          cropped=int(a.cut.sum()+b.cut.sum())))
    np.savez_compressed(folder/(key+".npz"), **fields)
    return combined, tests


def main(dest):
    ref = box(64)
    folder = dest/"cpu_rays"
    folder.mkdir()
    rows, tests = [], []
    for spec in designs():
        row, detail = run(*spec, folder, ref)
        rows.append(row)
        tests.extend(detail)
        if len(rows) % 16 == 0:
            print("CPU", len(rows), flush=True)
    save(dest/"cpu.csv", rows)
    save(dest/"steps.csv", tests)


if __name__ == "__main__":
    main(out())
