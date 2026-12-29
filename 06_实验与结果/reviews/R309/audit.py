"""Post-score checks of opportunity, immutable records and numerical quadrature."""
import csv

import numpy as np

from pipeline import CACHE, CROP, inputs, write
from transfer import method, reprojection


def independent():
    def index(name):
        with (CACHE / name).open(encoding="utf-8-sig") as f:
            return {(r["group"], r["scene"], r["arm"]): r for r in csv.DictReader(f)}
    report, extra = index("scores.csv"), index("independent.csv")
    assert len(extra) == 12*16 and extra.keys() <= report.keys()
    for item, row in extra.items():
        for name, value in row.items():
            if value and name.endswith(("_px", "_m")):
                assert abs(float(report[item][name])-float(value)) < 5.01e-11
            else:
                assert value == report[item][name]
    print("matched", len(extra), "independently recomputed rows")


def area_test(x, w):
    """Rebuild each touched pixel by scanning the other cells in that row."""
    labels = method._labels(w)
    n = 0
    err = 0.
    for s, side in zip((1, -1), x[1:], strict=True):
        actual = reprojection(x[0], side, labels, s)
        point = reprojection(x[0], side, labels, s, True)
        is_int = labels == np.rint(labels)
        for a, b in zip(actual, point, strict=True):
            assert np.allclose(a[is_int], b[is_int], atol=1e-14, rtol=0)
        for v in (4, 12, 29, 40, 51):
            for u in (18, 19, 25, 35, 42, 60, 71, 84, 85):
                # The ray for a detector half is sampled at +/- 1/4.
                def front(pos):
                    return max(((w[v, z], x[0, v, z]) for z in range(18, 86)
                                if z != u and abs(z+s*w[v, z] - pos) < .5),
                               default=(-1., x[0, v, u]))

                for k, d in enumerate(labels[v-4, u-18]):
                    n += 1
                    center = u + s*d
                    hit = 0
                    losses = []
                    for j in sorted({int(np.floor(center)), int(np.ceil(center))}):
                        plain, covered = 0., 0.
                        for pos in (j-.25, j+.25):
                            depth, color = front(pos)
                            if abs(pos-center) < .5:
                                plain += .5*x[0, v, u]
                                if depth >= d+1:
                                    covered += .5*color
                                    hit += 1
                                else:
                                    covered += .5*x[0, v, u]
                            else:
                                plain += .5*color
                                covered += .5*color
                        losses.append([min(.16, abs(side[v, j]-p)) for p in (plain, covered)])
                    expected = (*np.mean(losses, axis=0), .5*hit)
                    err = max(err, *(abs(val[v-4, u-18, k]-target)
                                     for val, target in zip(actual, expected, strict=True)))
    assert err < 1.e-13
    return n, err


def decompose(cases, group, scene):
    a = {k: np.stack([x[k] for x in cases]) for k in cases[0]}
    y, one = a["truth"], a["one"]
    witness = abs(a["witness"] - y)
    raw = abs(a["seed"] - y)
    fine = raw <= .5
    main, rival = (abs(a[k] - y) for k in ("main", "rival"))
    full = np.min(a["cross_error"], axis=1)
    for tag, e in (("main", main), ("rival", rival),
                   ("lower_main_rival", np.minimum(main, rival)),
                   ("lower_main_rival_donor", np.minimum.reduce((main, rival, witness))),
                   ("lower_all", full)):
        assert np.all(e >= full)
        for area, mask in (("all", np.ones_like(one)), ("one", one)):
            n = mask.sum()
            unavailable = mask & (full > 1)
            missed = mask & (full <= 1) & (witness > 1) & (e > 1)
            harmed = mask & (witness <= 1) & (e > 1)
            bad = mask & (e > 1)
            assert bad.sum() == unavailable.sum() + missed.sum() + harmed.sum()
            yield dict(group=group, scene=scene, arm=tag, area=area, n=n, bad=bad.sum(),
                       unavailable=unavailable.sum(), missed=missed.sum(), harmed=harmed.sum(),
                       fixed=(mask & (witness > 1) & (e <= 1)).sum(),
                       fine_bad=(mask & fine & (e > 1)).sum(),
                       mae_px=e[mask].mean() if n else None,
                       delta_fine=(e-raw)[mask & fine].mean() if (mask & fine).any() else None)


def audit():
    independent()
    cases, rows = {}, []
    samples, maximum = 0, 0.
    for group, i, images, _, truth in inputs():
        with np.load(CACHE / group / f"{i}.npz", allow_pickle=False) as f:
            w = f["witness"]
            n, err = area_test(images, w)
            samples, maximum = samples+n, max(maximum, err)
            item = {k: f[k][CROP] for k in ("seed", "witness", "main", "rival")}
        item.update(truth=truth["disparity"][CROP], one=truth["visible"].sum(0)[CROP] == 1)
        item["cross_error"] = abs(np.moveaxis(method._labels(w), -1, 0)-item["truth"])
        rows.extend(decompose([item], group, i))
        cases.setdefault(group, []).append(item)
    print("area samples", samples, "maximum error", maximum)
    for group, records in cases.items():
        rows.extend(decompose(records, group, "pooled"))
    write("diagnostics.csv", rows)


if __name__ == "__main__":
    audit()
