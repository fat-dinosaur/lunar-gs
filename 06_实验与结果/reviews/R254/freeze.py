"""R254. No reference input. Reproduce E044 and lock ablation and two anchor maps."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / '05_算法代码'
sys.path[:0] = [str(HERE.parent/'R251'), str(CODE/'polar_init')]
from audit import PAIRS, REC, digest, need, np, read, signed
import predict as e
from archive import write_json


def zero_slope(d, seeds, radius, guard, fallback, valid):
    """Same windows and realized decisions, including fallbacks outside support."""
    mask = np.isfinite(seeds).astype(float)
    z = np.nan_to_num(seeds).astype(float)
    out = d.copy()
    need(np.array_equal(fallback, np.isfinite(d) & (radius == 0)), 'fallback')
    need(np.isin(radius, (0, *e.RADII)).all(), 'radius')
    for r in e.RADII:
        hit = radius == r
        if not hit.any():
            continue

        def total(a):
            return e.cv.boxFilter(a, -1, (2*r+1, 2*r+1), normalize=False,
                                  borderType=e.cv.BORDER_CONSTANT)[hit]

        n = total(mask)
        need((n >= 8).all(), 'count')
        out[hit] = (total(z)/n).clip(64., 367.)
    out[guard] = seeds[guard]
    need(np.array_equal(np.isfinite(out), np.isfinite(d)), 'support')
    w = d.shape[1]
    xr = e.right_col(out)
    legal = (xr >= 0) & (xr < w) & valid[np.arange(len(d))[:, None], xr.clip(0, w-1)]
    return out, np.isfinite(out) & ~legal


def splat(seeds, vr):
    h, w = seeds.shape
    rows, cols = np.nonzero(np.isfinite(seeds))
    xr = np.floor(cols-seeds[rows, cols]+.5).astype(int)
    need(((xr >= 0) & (xr < w)).all() and vr[rows, xr].all(), 'right footprint')
    targets = (rows, xr)
    out = np.full_like(seeds, -np.inf)
    count = np.zeros((h, w), np.uint16)
    vals = seeds[rows, cols]
    np.add.at(count, targets, 1)
    np.maximum.at(out, targets, vals)
    out[count == 0] = np.nan
    take = vals == out[targets]
    owner = np.full((h, w), -1, np.int16)
    owner[rows[take], xr[take]] = cols[take]
    need(take.sum() == (count != 0).sum() and count.sum() == len(rows), 'splat')
    return out, count, owner


def generate(cam, d, p):
    vl, vr = cam['valid_left'], cam['valid_right']
    left, right = e.gray8(cam['left']), e.gray8(cam['right'])
    fb = cam['K'][0, 0] * cam['baseline_m'].item()
    l, r, a, b = map(np.fliplr, (right, left, vr, vl))
    rev = e.sgbm(l, r, a, b, fb)[0]
    xr = e.right_col(d)
    w = d.shape[1]
    lr = abs(np.fliplr(rev)[np.arange(len(d))[:, None], xr.clip(0, w-1)] - d) <= 1.5
    border = np.isfinite(d) & (w-1-xr < 368)
    seeds = e.peaks(left, right, vl, vr, d, e.support(d) & (lr | border), border)
    photo, radius, guard, fallback = e.surface(d, seeds, vr)
    rebuilt = dict(disparity_px=photo, depth_m=fb/photo, anchor=np.isfinite(seeds),
                   reverse_border=border, radius_px=radius, protected=guard, fallback=fallback)
    need(set(p.files) == set(rebuilt), 'field list')
    for k, value in rebuilt.items():
        need(np.array_equal(p[k], value, equal_nan=True), 'E044 replay: '+k)
    flat, illegal = zero_slope(d, seeds, radius, guard, fallback, vr)
    projected, count, owner = splat(seeds, vr)
    reverse = np.fliplr(e.peaks(l, r, a, b, rev, e.support(rev), np.zeros_like(a, bool)))
    need((~np.isfinite(reverse) | vr).all(), 'reverse footprint')
    return dict(flat=flat, illegal=illegal, seed=seeds, projected=projected,
                multiplicity=count, owner=owner, reverse=reverse)


def fingerprint():
    files = [HERE/'freeze.py', HERE.parent/'R251/audit.py', CODE/'polar_init/predict.py',
             CODE/'polar/stereo.py', REC/'E042/predictions.json', REC/'E044/predictions.json']
    return {p.relative_to(CODE.parent).as_posix(): digest(p) for p in files}


def run(base, corrected, out):
    out.mkdir(parents=True, exist_ok=False)
    original, old = read('E042/predictions.json')['views'], read('E044/predictions.json')
    need(old['opencv'] == e.cv.__version__ and old['numpy'] == np.__version__, 'versions')
    manifest = dict(code_and_inputs=fingerprint(), views={}, opencv=e.cv.__version__,
                    numpy=np.__version__)
    for key in PAIRS:
        s, p = original[key], old['views'][key]
        need(s['input_sha256'] == p['input_sha256'] and
             s['prediction_sha256'] == p['sgbm_sha256'], 'cross hash')
        name = key+'.npz'
        with (signed(base/'inputs'/name, p['input_sha256']) as cam,
              signed(base/'predictions'/name, p['sgbm_sha256']) as src,
              signed(corrected/name, p['prediction_sha256']) as prior):
            result = generate(cam, src['disparity_px'], prior)
        np.savez(out/name, **result)
        manifest['views'][key] = digest(out/name)
        print('exact E044 replay and freeze', key, flush=True)
    need(fingerprint() == manifest['code_and_inputs'], 'changed code')
    write_json(out/'freeze.json', manifest)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('E042_RUN E044_PREDICTIONS FRESH_LOCAL_DIR')
    run(*map(Path, sys.argv[1:]))
