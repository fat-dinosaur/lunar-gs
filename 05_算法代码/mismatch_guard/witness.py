"""Recheck the three reverse +ramp cases, including each row of the correct column."""
import csv
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
from argparse import ArgumentParser

from initial import record
from reverse import SCENES, make
from run import (N, HERE, BUDGETS, guarded, predict, sources, np, torch, require)


def details():
    sources()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with (HERE/"initial.csv").open(encoding="utf-8") as f:
        previous = {(r["scene"], r["method"]): r for r in csv.DictReader(f)
                    if (r["batch"], r["shape"], r["sign"]) == ("reverse", "ramp", "1")}
    rows = []
    for name in ("shift", "optics", "shade"):
        world, alt, _ = SCENES[name]
        d = make(world, alt)
        c = np.repeat(np.array(d["codes"], dtype=np.int32)[:, None, :], N, axis=1)
        z = np.tile(float(world.h)+np.minimum(abs(np.arange(N)-16)/4, 1), (N, 1))
        default = predict(c, z)
        gs = predict(c, z, verified_nonempty=True)
        g = gs["proposal"]
        joint = guarded(c, z, g, BUDGETS["joint"], verified_contract=True)
        require(np.array_equal(default["guard"], z) and np.array_equal(default["proposal"], g),
                "default must not move")
        require(all(np.isfinite(a).all() for a in gs.values()), "detected contradiction")
        for mode, out in (("original", gs["guard"]), ("joint", joint)):
            for key, value in record(z, g, out, world.h).items():
                require(str(value) == previous[name, mode][key], (name, mode, key))
        affected = []
        for y in range(N):
            def exact(a):
                return F(float(a[y, 16]))
            u = exact(gs["upper"])
            h = world.h
            step = max(exact(g), u) if exact(g) < h and u < h else h
            require(exact(z) == exact(joint) == exact(default["guard"]) == h, "wrong reference")
            require(step == exact(gs["guard"]), "incorrect clipping")
            if step != h:
                affected.append(y)
            rows.append(dict(scene=name, y=y, x=16, truth_m=str(h), initial_m=str(exact(z)),
                             proposed_m=str(exact(g)), upper_m=str(u),
                             misused_guard_m=str(step), default_m=str(exact(default["guard"])),
                             joint_m=str(exact(joint)), harm_m=str(abs(h-step))))
        print(name, affected, flush=True)
    out = StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    content = details()
    p = HERE/"column.csv"
    if args.save:
        with p.open("x", encoding="utf-8", newline="\n") as out:
            out.write(content)
    require(p.read_text(encoding="utf-8") == content, "replay mismatch")
    print(p.name, sha256(content.encode()).hexdigest())
