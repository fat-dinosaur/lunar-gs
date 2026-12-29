"""Load a saved volume field, audit its schema, select a bounded teaching sample."""
from hashlib import file_digest
from pathlib import Path
import numpy as np

CAMERA = dict(width=1281, height=385, fx=2073.606492738691, fy=2073.606492738691,
              cx=640.2096481323242, cy=192.082389831543, baseline=.30156027102057065)
FLOATS = dict(xyz=(3,), scale=(3,), quat=(4,), alpha=(), gray=())
INTS = ('id', 'parent', 'born')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(field):
    ids = field['id']
    n = ids.size
    require(n >= 2, 'At least two kernels are required for a partial export')
    for k, shape in FLOATS.items():
        v = field[k]
        require(v.shape == (n, *shape) and v.dtype.kind == 'f' and np.isfinite(v).all(), k)
    for k in INTS:
        v = field[k]
        require(v.shape == (n,) and v.dtype.kind in 'iu' and int(v.max()) < 2**63, k)
        field[k] = v.astype(np.int64, copy=False)
    require(ids.min() >= 0 and np.unique(ids).size == n, 'IDs must be unique and nonnegative')
    require(field['parent'].min() >= -1, 'invalid parent')
    require(field['scale'].min() > 0, 'zero or negative scale')
    for k in ('alpha', 'gray'):
        require(0 <= field[k].min() and field[k].max() <= 1, k+' outside [0,1]')
    q = field['quat'].astype(float)
    norm = np.linalg.norm(q, axis=1)
    require(np.max(np.abs(norm-1)) < 1e-4, 'non-unit quaternion')
    field['quat'] = q/norm[:, None]
    return field


def load(path):
    with Path(path).open('rb') as f:
        sha = file_digest(f, 'sha256').hexdigest()
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            fields = {k: z[k] for k in (*FLOATS, *INTS)}
    return validate(fields), sha


def rotate(q):
    """Local to left-camera coordinates. Principal directions are the columns."""
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def demo(t):
    """Deterministic illustrations, not measurements or optimizer outputs."""
    j, i = np.mgrid[-7:8, -23:24].reshape(2, -1)
    ids = np.arange(len(i))
    a = (i*.042, j*.042)
    x, y = a
    z = 3.55+.14*np.sin(4*x+1.2)*np.cos(6*y)+.22*y+.02*(2-t)*np.sin(i+j*3)
    spin = .6*np.sin(.28*i+.36*j)
    tilt = (.12+.18*t)*np.sin(5*x+6*y)+.32
    c, s, d, h = np.cos(spin/2), np.sin(spin/2), np.cos(tilt/2), np.sin(tilt/2)
    keep = (ids % 13 != 7) | (t == 0)
    grow = (ids % 17 == 0) & keep & (t > 0)
    ix = np.r_[np.flatnonzero(keep), np.flatnonzero(grow)]
    n = len(ix)
    born = np.r_[np.zeros(keep.sum(), int), np.ones(grow.sum(), int)]
    new_id = np.r_[ids[keep], 1000+ids[grow]]
    parent = np.r_[np.full(keep.sum(), -1), ids[grow]]
    xyz = np.stack([x+.003*t*np.sin(i), y, z], 1)[ix]
    xyz[:, 0] += born*.019
    xyz[:, 1] += born*.011
    scale = np.stack([.018+.003*np.cos(i), .014+.003*np.cos(j),
                      .012+.002*np.sin(i+j)-.003*t], 1)[ix]
    scale *= (1-.35*born[:, None])
    q = np.stack([c*d, -s*h, c*h, s*d], 1)[ix]
    return validate(dict(id=new_id, parent=parent, born=born, xyz=xyz, scale=scale,
                         quat=q, gray=(.52+.33*np.cos(x*9-y*7))[ix],
                         alpha=np.linspace(.35, .87, n)))


def anchor(field, cam):
    xyz = field['xyz'].astype(float)
    good = xyz[:, 2] > 0
    if good.any():
        p = xyz[good, :2]/xyz[good, 2:]*[cam['fx'], cam['fy']]+[cam['cx'], cam['cy']]
        d = np.full(len(xyz), np.inf)
        d[good] = np.sum((p-[(cam['width']-1)/2, (cam['height']-1)/2])**2, axis=1)
    else:
        d = np.sum((xyz-np.median(xyz, axis=0))**2, axis=1)
    return np.lexsort((field['id'], d))[0]


def order(ids):
    """SplitMix64 for a stable, non-spatial ordering of integer IDs."""
    x = ids.astype(np.uint64) + np.uint64(0x9e3779b97f4a7c15)
    x = (x ^ (x >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> 27)) * np.uint64(0x94d049bb133111eb)
    return np.argsort(x ^ (x >> 31))


def sample(field, pivot):
    ids = field['id']
    n = len(ids)
    # Keep room for tracks of changing IDs. Never include an entire frame.
    k = min(88, max(1, n//5))
    distance = np.sum((field['xyz'].astype(float)-pivot)**2, axis=1)
    near = np.lexsort((ids, distance))[:k]
    wide = near if n == 2 else order(ids)[:min(1700, n//2)]
    return ids[near], ids[wide]


def stats(field, previous):
    ids = field['id']
    matched = 0 if previous is None else np.intersect1d(previous, ids, assume_unique=True).size
    def extent(v):
        return [np.min(v, axis=0).tolist(), np.max(v, axis=0).tolist()]
    return dict(n=len(ids), added=None if previous is None else len(ids)-matched,
                removed=None if previous is None else len(previous)-matched,
                xyz_m=extent(field['xyz']), scale_m=extent(field['scale']),
                median_mm=np.median(field['scale'].astype(float)*1000, axis=0).tolist(),
                alpha=extent(field['alpha']), gray=extent(field['gray']))


def record(f, i):
    return dict(id=str(f['id'][i]), parent=str(f['parent'][i]), born=str(f['born'][i]),
                p=f['xyz'][i].tolist(), s=f['scale'][i].tolist(), q=f['quat'][i].tolist(),
                alpha=float(f['alpha'][i]), gray=float(f['gray'][i]))


def collect(inputs, kind, cam=CAMERA):
    """Two passes bound peak array storage to one snapshot plus ID lists."""
    frames = []
    previous = None
    wanted = set()
    def source(t):
        return (demo(t), None) if kind == 'demo' else load(inputs[t][1])
    for t, (label, _) in enumerate(inputs):
        f, sha = source(t)
        if t == 0:
            i = anchor(f, cam)
            pivot, focus = f['xyz'][i].astype(float), str(f['id'][i])
        near, wide = sample(f, pivot)
        wanted.update(map(int, near))
        wanted.update(map(int, wide))
        frame = dict(label=label, sha256=sha, near=list(map(str, near)), wide=list(map(str, wide)),
                     **stats(f, previous))
        frames.append(frame)
        previous = f['id']
        del f
    del previous
    for t, frame in enumerate(frames):
        f, sha = source(t)
        require(sha == frame['sha256'], 'snapshot changed between passes')
        idx = np.argsort(f['id'])
        ids = f['id'][idx]
        requested = sorted(wanted)
        keep = set(map(int, frame['near']+frame['wide']))
        slots = np.searchsorted(ids, requested)
        present = {k: idx[j] for k, j in zip(requested, slots) if j < len(ids) and ids[j] == k}
        # Tracks can be outside the current display sample. Flag omissions explicitly.
        extra = sorted(present.keys()-keep, key=lambda k: (k != int(focus), k))
        keep.update(extra[:len(ids)-1-len(keep)])
        frame['items'] = [record(f, present[k]) for k in sorted(keep)]
        frame['omitted'] = list(map(str, sorted(present.keys()-keep)))
        require(len(keep) < len(ids), 'not a partial sample')
        del f
    return dict(kind=kind, camera=cam, pivot=pivot.tolist(), focus=focus, frames=frames)
