"""Read-only verification of sealed derivatives, without reopening input or calling the solvers."""
from pathlib import Path
import argparse
import work82 as w
import lock82
from work82 import evidence, need, np, field


def required():
    names = set(("camera.json", "native.npz", "common.npz", "peaks.npz", "outcome.json"))
    for role in w.ROLES:
        for f in ("seed.npz", "direct.npz", "check.json", "main_left.npz", "main_right.npz"):
            names.add(role+"/"+f)
        if role in ("group", "pin"):
            names.update(role+"/small_"+side+".npz" for side in w.SIDE)
    return names


def verify(root):
    fixed = lock82.require_lock()
    need(root.name == "R401" and not root.is_symlink(), "derivatives only")
    receipt = evidence.load(w.HERE/"manifest.json")
    need(receipt == evidence.load(root/"manifest.json") and receipt["freeze_sha256"] == fixed,
         "manifest or lock changed")
    need(set(receipt["files"]) == required(), "sealed delivery list")
    for name, expected in receipt["files"].items():
        p = root/name
        need(not p.is_symlink() and not p.parent.is_symlink() and evidence.sha(p) == expected, "hash "+name)
    info = evidence.load(root/"outcome.json")
    need(info == evidence.load(w.HERE/"outcome.json") and info["freeze_sha256"] == fixed, "outcome")
    c = evidence.load(root/"camera.json")
    k = w.api.Stereo(**c["camera"])
    need(c == info["input"] and tuple(c["core"]) == w.CORE and
         abs(k.offset-209.059) < 1e-10, "camera")
    native = evidence.unpack(root/"native.npz")
    old = evidence.decode(native["code16"])
    loss, prior = evidence.masks(k, old)
    ok = np.isfinite(old)
    need(np.array_equal(old, native["D"], equal_nan=True) and
         np.array_equal(loss, native["loss"]) and np.array_equal(prior, native["old"]) and
         w.count(ok) == 50836, "native")
    domains = w.domains(type("Grid", (), {"old": old})())
    need({k: w.count(m) for k, m in domains.items()} == info["domains"], "strata")
    common = loss.copy()
    old_seed = field.read(root/"old/seed.npz")
    group = evidence.unpack(root/"group/direct.npz")
    row = evidence.unpack(root/"row/direct.npz")
    for role in w.ROLES:
        a = info["role"][role]
        p = evidence.unpack(root/role/"direct.npz")
        seed = field.read(root/role/"seed.npz")
        n = k.inspect(seed)["kernels"]
        valid = np.isfinite(p["D"])
        ids = np.flatnonzero(valid)
        y, x = np.nonzero(valid)
        need(n == len(ids) == a["audit"]["kernels"] and np.array_equal(ids, seed["id"])
             and np.array_equal(seed["born"], ~ok[valid]) and (seed["parent"] == -1).all(), "roots")
        need(np.array_equal(old[ok], p["D"][ok]) and
             (p["source"][ok] == -2).all() and (p["source"][~valid] == -1).all() and
             w.direct_counts(p, domains) == a["direct"], "direct origins")
        for key in field.KEYS:
            need(np.array_equal(seed[key][seed["born"] == 0], old_seed[key]), "altered O")
        np.testing.assert_allclose(k.chart(seed["xyz"]),
                                   np.column_stack((x+1184, y+34, p["D"][valid])), rtol=0., atol=1e-8)
        np.testing.assert_allclose(seed["xyz"][:, 2], p["z"][valid], rtol=0., atol=1e-12)
        if role in ("pin", "strict"):
            take = np.isfinite(group["D"])
            if role == "strict":
                take &= group["source"] != 8
            need(np.array_equal(take, valid), "strict or pin support")
            for name in ("D", "slope", "tau", "source"):
                need(np.array_equal(p[name][valid], group[name][valid]), "shared group centers")
        if role in w.groups.MODES:
            back = "free" if role == "no_anchor" else "classic"
            fallback = p["source"] == 8
            with np.load(root/back/"direct.npz", allow_pickle=False) as f:
                need(np.array_equal(p["D"][fallback], f["D"][fallback]), "fallback changed")
        if role == "row":
            for j, r in enumerate(old):
                xs = np.flatnonzero(ok[j])
                if xs.size:
                    expected = np.interp(np.arange(len(r)), xs, r[xs])
                    need(np.array_equal(row["D"][j], expected), "row formula")
        for eye, side in enumerate(w.SIDE):
            record = a["main"][side]
            with np.load(root/role/("main_"+side+".npz"), allow_pickle=False) as z:
                alpha, dep, mass = z["alpha"], z["z"], z["mass"]
                need(len(mass) == n and abs(mass.sum()-alpha[loss[eye]].sum()) < 1e-4, "render mass")
                need(np.array_equal(dep > 0., alpha > 1e-6), "Z domain")
                need(record["photometry"]["fixed"]["half"] == w.count((alpha >= .5) & loss[eye]),
                     "light denominator")
                if role in w.FULL:
                    common[eye] &= alpha >= .5
        print(role, n, flush=True)
    with np.load(root/"common.npz", allow_pickle=False) as z:
        need(np.array_equal(z["half"], common) and
             info["common_pixels"] == common.sum((1, 2)).tolist(), "common")
    print("verified", len(required()), "objects", len(w.ROLES), "states", w.peak(), "peak bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
