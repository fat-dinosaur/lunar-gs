"""Only generated fields. No image files or scene labels are opened here."""
import argparse
import json
from pathlib import Path

from direction import cv, np, evaluate, summary, station, distribution, length

HERE = Path(__file__).parent
S = 449
TILES = (32, 32, 6, 6)
SHIFTS = [(0., 0.), (.35, -.26), (1.6, -1.2), (4.25, 2.75)]
SEEDS = (28701, 28702, 28703)
PATTERNS = ("same", "relit", "occluded", "sensor", "local")


def field(rng, sigma):
    a = rng.normal(size=(S, S))
    f = cv.GaussianBlur(a, (0, 0), sigma)
    return f/f.std()


def translate(f, dx, dy):
    k = np.fft.fftfreq(S)
    ph = np.exp(-2j*np.pi*(k[None, :]*dx+k[:, None]*dy))
    return np.fft.ifft2(np.fft.fft2(f)*ph).real


def render(seed):
    """Artificial signals in DN. Periodic bandlimited shifts on an odd lattice."""
    rng = np.random.default_rng(seed)
    tex = .6*field(rng, .95)+.6*field(rng, 3)+.5*field(rng, 9)
    base = 900+500*np.tanh(tex)
    slope = field(rng, 6)
    grain = np.tanh(field(rng, 1.3))
    noise_a, noise_b = (rng.normal(size=(S, S))*5 for _ in range(2))
    lit1 = base*(1+.45*np.tanh(slope))
    lit2 = base*(1-.40*np.tanh(slope))
    shadow1 = np.where(field(rng, 17) > .45, .02, 1)
    shadow2 = np.where(field(rng, 17) > .45, .02, 1)
    def read(z):
        return np.clip(np.rint(z), 0, 4095).astype(np.uint16)
    for dx, dy in SHIFTS:
        a = read(lit1+noise_a)
        z = translate(lit2, dx, dy)
        yield "same", dx, dy, a, read(translate(lit1, dx, dy)+noise_b)
        yield "relit", dx, dy, a, read(z+noise_b)
        yield "occluded", dx, dy, read(lit1*shadow1+noise_a), read(z*shadow2+noise_b)
        yield "sensor", dx, dy, read(700+.15*lit1+350*grain+noise_a), read(700+.15*z+350*grain+noise_b)
        moved = lit2.copy()
        moved[:, S//2:] = z[:, S//2:]
        yield "local", dx, dy, a, read(moved+noise_b)


def summarize(trials):
    vals = []
    for kind in PATTERNS:
        for dx, dy in SHIFTS:
            cases = [t for t in trials if (t["kind"], *t["delta"]) == (kind, dx, dy)]
            err = [x for t in cases for x in t["errors"]]
            # For local motion, left and right half have different references.
            large = [x for t in cases for x in t["labels"]]
            vals.append(dict(pattern=kind, imposed=[dx, dy], accepted=len(err), all=108,
                             errors_px=distribution(err), max_error=max(err, default=None),
                             errors_gt_05=sum(x > .5 for x in err),
                             moving_accepted=len(large), moving_as_small=sum(large),
                             single_eye=[t["label"] for t in cases],
                             medians=[t["d"] for t in cases]))
    return vals


def equivalence():
    """Same four images with and without physical image motion."""
    y, u = np.mgrid[:17, :437]
    def texture(x):
        return (2048+256*np.cos(2*np.pi*x/19)+128*np.cos(2*np.pi*x/23)
                +256*np.cos(2*np.pi*y/17))
    rows = []
    for apparent in (0., .4):
        for eye in (0., 160.):
            # Second lamp. For h=0 and h=.4, evaluate the material response
            # T(x+h-a,y) at x=u+eye-h. First lamp common in both worlds.
            ref = texture(u+eye-apparent)
            for h in (0., .4):
                x = u+eye-h
                out = texture(x+h-apparent)
                if np.max(np.abs(ref-out)) > 1e-9:
                    raise ArithmeticError("world mismatch")
                rows.append(dict(apparent=apparent, right=bool(eye), true=h,
                                 different_dn=int(np.sum(np.rint(ref) != np.rint(out))),
                                 max_adjustment=float(np.max(np.abs(texture(x)-out)))))
    if any(r["different_dn"] or r["max_adjustment"] >= 48 for r in rows):
        raise ArithmeticError("equivalence")
    return rows


def run():
    trials = []
    for seed in SEEDS:
        for kind, dx, dy, a, b in render(seed):
            pooled, rows = evaluate(a, b, TILES)
            e = summary(pooled, rows)
            errors, labels = [], []
            for r in rows:
                if not r["ok"]:
                    continue
                truth = (0., 0.) if kind == "local" and r["x"] < S//2 else (dx, dy)
                errors.append(length(np.asarray(r["d"])-truth))
                if length(truth) > 1:
                    labels.append(length(r["d"]) <= 1)
            trials.append(dict(kind=kind, delta=[dx, dy], errors=errors, labels=labels,
                               label=station([e])["signal"], d=e["d"]))
    flat = np.full((S, S), 1200, dtype=np.uint16)
    if summary(*evaluate(flat, flat, TILES))["count"]:
        raise ArithmeticError("constant field")
    return dict(seeds=SEEDS, flat_accepted=0, four_images=equivalence(), rows=summarize(trials))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    result = run()
    out = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n"
    path = HERE/"synthetic.json"
    if args.save:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(out)
    elif out != path.read_text(encoding="utf-8"):
        raise ArithmeticError("synthetic replay")
    for row in result["rows"]:
        print(row["pattern"], row["imposed"], row["accepted"], row["errors_px"],
              row["moving_as_small"], row["single_eye"])
