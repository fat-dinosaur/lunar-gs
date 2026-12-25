"""Post hoc study of estimates close to a correct query. No new observation."""
from run import (F, N, HERE, MID, np, predict, shorten, outer_sets, require, check_sets,
                 BUDGETS, sha256, StringIO, csv, json, torch, ArgumentParser, sources)
from worlds import WORLDS, exact_scene
from reverse import SCENES, make


def record(z, proposal, y, h):
    require(np.isfinite(y).all(), "finite action")
    require(((np.minimum(z, proposal) <= y) & (y <= np.maximum(z, proposal))).all(),
            "beyond proposal")
    moved = int((z != y).sum())
    dz, dy = [], []
    for initial, action in zip(z.flat, y.flat):
        dz.append(abs(F(float(initial))-h))
        dy.append(abs(F(float(action))-h))
    changes = [b-a for a, b in zip(dz, dy)]
    H = float(h)
    off = int(((y < np.minimum(z, H)) | (y > np.maximum(z, H))).sum())
    require((z[:, 16] == H).all(), "central column not correct")
    return dict(n=N*N, moved=moved, off_segment=off,
                harmed=sum(d > 0 for d in changes),
                center_col_harmed=int((y[:, 16] != H).sum()),
                max_delta_m=str(max(changes)), mae_delta_m=str(sum(changes)/(N*N)),
                center_gs_m=str(F(float(proposal[MID]))),
                center_out_m=str(F(float(y[MID]))))


def generate():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sources()
    rows = []
    distance = np.abs(np.arange(N)-16)
    shapes = {"notch": np.minimum(distance/4, .25),
              "ramp": np.minimum(distance/4, 1.), "jump": (distance > 0).astype(float)}
    for batch, file in (("first", "worlds.json"), ("reverse", "reverse.json")):
        data = json.loads((HERE/file).read_bytes())["scenes"]
        for name in ("shift", "optics", "shade", "nominal"):
            if batch == "first":
                world, _ = WORLDS[name]
                truth = exact_scene(name)
            else:
                world, alt, _ = SCENES[name]
                truth = make(world, alt)
            require(truth["codes"] == data[name]["codes"], "source mismatch")
            c = np.repeat(np.array(data[name]["codes"], dtype=np.int32)[:, None, :], N, axis=1)
            outer, bins = outer_sets(c, BUDGETS["joint"])
            require(outer is not None and check_sets(world, bins, outer) == (0, 0),
                    "joint coverage")
            for shape, profile in shapes.items():
                for sign in (-1, 1):
                    z = np.tile(float(world.h)+sign*profile, (N, 1))
                    require((np.abs(z) <= 4).all() and np.array_equal(z*64, np.rint(z*64)),
                            "initial grid")
                    gs = predict(c, z, verified_nonempty=True)
                    require(all(np.isfinite(x).all() for x in gs.values()), "refusal")
                    if batch == "first" and name == "shift":
                        unverified = predict(c, z)
                        require(np.array_equal(unverified["guard"], z), "default motion")
                    robust = shorten(outer, z, gs["proposal"], verified_nonempty=True)
                    for mode, action in (("original", gs["guard"]), ("joint", robust)):
                        metrics = record(z, gs["proposal"], action, world.h)
                        if mode == "joint" or name == "nominal":
                            require(metrics["off_segment"] == metrics["harmed"] == 0,
                                    "damage with physical authorization")
                        rows.append(dict(batch=batch, scene=name, shape=shape, sign=sign,
                                         method=mode, **metrics))
                    print(batch, name, shape, sign, rows[-2]["center_col_harmed"],
                          rows[-2]["center_gs_m"], rows[-2]["center_out_m"],
                          rows[-1]["moved"], flush=True)
    require(len(rows) == 96, "row count")
    stream = StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    content = generate()
    p = HERE/"initial.csv"
    if args.save:
        with p.open("x", encoding="utf-8", newline="\n") as out:
            out.write(content)
    require(p.read_text(encoding="utf-8") == content, "replay mismatch")
    print(p.name, sha256(content.encode()).hexdigest())
