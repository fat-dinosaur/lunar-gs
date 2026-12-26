"""Separate, post hoc reverse-direction cases. Never modifies the first run."""
from run import (F, N, Q, HERE, MID, np, predict, scan, shorten, outer_sets, require,
                 check_sets, box_bounds, metrics, matches, center_bound, BUDGETS,
                 sha256, StringIO, csv, json, torch, ArgumentParser, sources, guarded)
from worlds import Plane, adc


class Reverse(Plane):
    def kernel(self, v):
        return super().kernel(1-v)

    def box(self, v, j, *, common=False):
        if self.shade and v == 0 and not common:
            # Remove exactly the lit strip at the leading edge.
            return Plane(self.height64, self.shifts128, self.edge+F(1, 64)).box(v, j)
        return super().box(v, j, common=True)


NOMINAL = Reverse(72, (8, -8))
SCENES = {
    "shift": (Reverse(73, (9, -8)), Reverse(72, (8, -7)), "translation"),
    "optics": (Reverse(73, (8, -8), optics=True), Reverse(72, (8, -8), defects=True), "psf"),
    "shade": (Reverse(73, (8, -8), edge=16-F(1, 128), shade=True), NOMINAL, "light"),
    "nominal": (NOMINAL, NOMINAL, "base"),
}


def make(real, alt):
    codes, noises = [], []
    difference = F(0)
    require(not alt.shade and not alt.optics and matches(alt, BUDGETS["base"]), "witness")
    for v in (0, 1):
        row, noise = [], []
        for j in range(N):
            y, a = real.analog(v, j), alt.analog(v, j)
            c = adc(y)
            n = min(F(1, 2), max(F(-1, 2), c-a))
            require(adc(a+n) == c and abs(c-a) <= 1 and abs(c-y) <= F(1, 2), "twin")
            difference = max(difference, abs(c-a))
            row.append(c)
            noise.append(str(n))
        codes.append(row)
        noises.append(noise)
    return dict(codes=codes, nominal_noise=noises, max_nominal_error=str(difference),
                total_variation=str(real.tv()), irradiation_codes=str(real.irradiance_error()),
                actual_kernels=[{str(i): str(x) for i, x in real.kernel(v).items()}
                                for v in (0, 1)], bounds={})


def upper(codes, budget):
    # Reflect around 15.5 and 16.5, complement intensity and set t' = 2-t.
    # The Neumann sums use A indices 4..31 and B indices 1..28 only.
    flip = [[Q-row[p-j] if 0 <= p-j < N else None for j in range(N)]
            for row, p in zip(codes, (31, 33))]
    bounds = center_bound(flip, budget.D, budget.E)
    return {k: str(min(4, 2-F(v))) for k, v in bounds.items()}


def records():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    hashes = sources()
    for filename in ("reverse.py", "reverse_protocol.md"):
        hashes[filename] = sha256((HERE/filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    rows = []
    info = dict(sources=hashes, scenes={})
    for name, (world, alt, corresponding) in SCENES.items():
        data = make(world, alt)
        info["scenes"][name] = data
        c = np.repeat(np.array(data["codes"], dtype=np.int32)[:, None, :], N, axis=1)
        paths = {}
        for mode in ("original", corresponding, "joint"):
            budget = BUDGETS["base" if mode == "original" else mode]
            if mode == "original":
                pair = box_bounds(c)[1]
                outer = scan(*pair, shift_m=(budget.D, budget.D))
            else:
                outer, pair = outer_sets(c, budget)
            require(outer is not None and not outer.empty, "rejection")
            check = upper(data["codes"], budget)
            data["bounds"][mode] = check
            require(check_sets(alt, pair, outer) == (0, 0) and F(check["w1"]) >= alt.h,
                    "lost explanation")
            inside, missed = matches(world, budget), check_sets(world, pair, outer)
            if inside:
                require(missed == (0, 0) and F(check["w1"]) >= world.h, "lost actual world")
            else:
                require(mode == "original" and F(check["w1"]) < world.h, "analytic exclusion")
            paths[mode] = outer, inside, missed
        for init in (world.h, F(3, 2), F(2)):
            z = np.full((N, N), float(init))
            gs = predict(c, z, verified_nonempty=True)
            require(all(np.isfinite(y).all() for y in gs.values()), "original refusal")
            if init == world.h:
                defaults = predict(c, z)
                require(all(np.array_equal(defaults[k], z) for k in ("guard", "loose", "single")),
                        "unverified motion")
                require(np.array_equal(guarded(c, z, gs["proposal"], BUDGETS["joint"]), z),
                        "unverified motion on joint path")
            for mode, (outer, inside, missed) in paths.items():
                lo, hi = outer.envelope_m()
                for kind, candidate in (("manual", np.full_like(z, -2.)), ("gs", gs["proposal"])):
                    y = shorten(outer, z, candidate, verified_nonempty=True)
                    if mode == "original" and kind == "gs":
                        require(np.array_equal(gs["guard"], y) and np.array_equal(lo, gs["lower"])
                                and np.array_equal(hi, gs["upper"]), "original action")
                    row = dict(scene=name, init_m=str(init), method=mode, proposal=kind,
                               covered=int(inside), missed_bins=missed[0], missed_heights=missed[1],
                               lo_center_m=str(F(float(lo[MID]))),
                               hi_center_m=str(F(float(hi[MID]))),
                               **metrics(z, candidate, y, world.h))
                    if inside:
                        require(row["off_segment"] == row["harmed"] == 0, "covered harm")
                    if init == world.h and mode == "original" or mode == "joint" and kind == "gs":
                        print(name, str(init), mode, kind, "proposal", float(candidate[MID]),
                              "action", float(y[MID]), "moved", row["moved"],
                              "harmed", row["harmed"], flush=True)
                    rows.append(row)
    require(len(rows) == 72, "row count")
    stream = StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {"reverse.csv": stream.getvalue(), "reverse.json": json.dumps(info, sort_keys=True,
                                                                         indent=2)+"\n"}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    for filename, content in records().items():
        p = HERE/filename
        if args.save:
            with p.open("x", encoding="utf-8", newline="\n") as out:
                out.write(content)
        require(p.read_text(encoding="utf-8") == content, "replay mismatch "+filename)
        print(filename, sha256(content.encode()).hexdigest())
