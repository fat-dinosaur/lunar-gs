"""Map a frozen GB-D35 source surface to two native, unadjusted target images."""
from contextlib import contextmanager
from pathlib import Path

from score_source import (COL, ROW, HERE, ORDER, PLAN, canonical, centres, emit, freeze, gb,
                          grid_to_moon, np, primary_reader, rankdata, sampled, sha, single_cpu)

LOCK = "2b209e4d2f2462398f98e8cef6ab5394dc66b9cac180238827124c44d7a19565"
PAIRS = ("01", "23", "02", "13", "03", "12")


def correlation(a, b):
    x, y = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("fixed finite supports required")
    x, y = x-x.mean(), y-y.mean()
    norm = np.sqrt((x@x)*(y@y))
    return float(np.clip((x@y)/norm, -1., 1.)) if norm > 0 else None


def metrics(views):
    out = {}
    for key in PAIRS:
        a, b = (views.get(int(i)) for i in key)
        out["ncc"+key] = None if a is None or b is None else correlation(a, b)
    for name, keys in (("similar_phase", ("02", "13")), ("wide", ("03", "12"))):
        values = [out["ncc"+k] for k in keys]
        out[name] = None if None in values else sum(values)/2
    out["rank23"] = (correlation(rankdata(views[2]), rankdata(views[3]))
                     if 2 in views and 3 in views else None)
    return out


def sample_dn(strip, coords):
    """Never clip a projection or subset the score by validity or residual."""
    first, raw = strip
    s, l = np.moveaxis(np.asarray(coords, float), -1, 0)
    if not (np.isfinite(s).all() and np.isfinite(l).all()
            and (s >= 24).all() and (s < 5023).all()
            and (l >= first).all() and (l < first+len(raw)-1).all()):
        raise gb.TileRejected("out_of_support")
    j, i = np.floor(s).astype(int), np.floor(l).astype(int)-first
    dx, dy = s-j, l-first-i
    out = np.zeros_like(dx)
    for a in (0, 1):
        for b in (0, 1):
            z = raw[i+a, j+b]
            if np.any((z < -32752) | (z > 32767)):
                raise gb.TileRejected("invalid_dn")
            out += z*(dy if a else 1-dy)*(dx if b else 1-dx)
    return out*3.05185094759972e-05


class Scorer:
    def __init__(self, ctx, reader, lock, sources):
        self.pb, self.cams, self.folder, self.basis, self.derivative, _, _ = ctx
        self.reader = reader
        self.lock, self.sources = lock, sources
        self._strips = dict(reader.img)
        self._models = {}

    def site(self, key):
        if self.cams is None:
            raise RuntimeError("closed scoring session")
        if key not in ORDER:
            raise gb.TileRejected("outside_development")
        if self.lock[key]["source_status"] != "ok":
            raise gb.TileRejected(self.lock[key]["source_status"])
        if key not in self._models:
            row = centres()[ORDER.index(key)]
            pair, _, model, _ = self.reader.read(row["lon_deg"], row["lat_deg"])
            self._models[key] = pair, model
        return self._models[key]

    def _pixels(self, i, coords):
        pid = gb.PIDS[i]
        if pid not in self._strips:
            self._strips[pid] = gb.raw_strip(self.folder, pid)
        return sample_dn(self._strips[pid], coords)

    def observe(self, site_id, height):
        """Return fixed samples and native projections. The primary camera includes its own shift."""
        pair, model = self.site(site_id)
        h = sampled(height)
        xyz = grid_to_moon(pair, model, np.stack([COL, ROW, h], -1))
        esu = (xyz-model["origin_m"]) @ np.array(model["axes"])
        points = xyz.reshape(-1, 3)
        views, uv, status = {}, {}, {}
        for i, pid in enumerate(gb.PIDS):
            try:
                if i < 2:
                    # Validated source affine, including per-site 2011 line shifts.
                    coords = pair.b[i]+esu@pair.A[i].T
                else:
                    # Exact time-dependent target pixels. No target line or sample adjustment.
                    cam = self.cams[pid]
                    coords = np.array([cam.project(p) for p in points]).reshape(*h.shape, 2)
                uv[i] = coords
                views[i] = self._pixels(i, coords)
                status[i] = "ok"
            except gb.TileRejected as exc:
                status[i] = exc.code
            except FileNotFoundError:
                status[i] = "missing_image"
            except ValueError as exc:
                if i < 2:
                    raise
                status[i] = "projection_failed"
        return dict(moon_m=xyz, native_px=uv, iof=views, status=status)

    def score(self, site_id, height, *, return_observations=False):
        """Score one 64x64 tangent-height array. Invalid sites return explicit failure records."""
        try:
            observations = self.observe(site_id, height)
        except gb.TileRejected as exc:
            row = dict(site=site_id, status=exc.code, **metrics({}))
            return (row, None) if return_observations else row
        values = metrics(observations["iof"])
        status = observations["status"]
        errors = [s for s in status.values() if s != "ok"]
        code = errors[0] if errors else ("constant_target" if values["ncc23"] is None else "ok")
        row = dict(site=site_id, status=code, sha256=canonical(height),
                   **{"view"+str(i): status[i] for i in range(4)}, **values)
        return (row, observations) if return_observations else row


@contextmanager
def open_scoring(local, *, shared=None):
    """Use a fresh interpreter and an empty SPICE pool, one thread."""
    shared = Path(local).resolve().parent if shared is None else Path(shared).resolve()
    with single_cpu(), primary_reader(local, shared) as reader:
        lock, sources = freeze(reader)
        if sha(emit(lock).encode()) != LOCK or sha((HERE/"source_lock.json").read_bytes()) != LOCK:
            raise RuntimeError("source lock mismatch, do not use targets")
        with gb.session(local, shared) as ctx:
            scorer = Scorer(ctx, reader, lock, sources)
            try:
                yield scorer
            finally:
                scorer.cams = None
                scorer._strips.clear()
                scorer._models.clear()
