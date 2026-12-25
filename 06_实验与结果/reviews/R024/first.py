"""Blind first judgment from signed errors and a whole-layout support certificate."""
from locked import (BLIND, METHODS, MID, SIZE, STEP, TOTAL, HERE, REV, asjson, check,
                    committed, joined, json, np)


def gate(status, chosen, dz, db, count, center, endpoints):
    danger = chosen and (abs(dz) > 40 or abs(db) > 4)
    ok = (status == "ok" and chosen and abs(dz) <= 20 and abs(db) <= 1 and
          5*count >= 4*TOTAL and center and endpoints)
    return bool(ok), bool(danger)


def box_margin(mask, radius_bound):
    """Any point in the square [-b,b]^2, any invalid adjacent cell, in metres."""
    d = (np.abs(np.argwhere(~mask)-MID)*STEP-radius_bound-STEP).clip(min=0)
    edge = MID*STEP-radius_bound
    return float(min(edge, np.hypot(d[:, 0], d[:, 1]).min(initial=np.inf))-2.5)


def first(cases, pin):
    p = json.loads(committed(BLIND+"/geometry_preflight.json"))
    check((p["n"], p["step_m"], p["diameter_m"]) == (SIZE, STEP, 5.), "layout")
    bound = p["max_abs_axis_m"]
    rows = []
    for k, r, a, masks, truth, b in cases:
        out, c = r["result"], masks["common"]
        q = out["chosen"]
        dz = float(q["height_m"]-truth[MID, MID])
        db = q["bias_px"]-b
        margin = box_margin(c, bound)
        center_margin = box_margin(c, 0.)
        center_ok = bool(c[MID, MID]) and center_margin > 1.e-8
        ok, danger = gate(out["status"], True, dz, db, int(c.sum()), center_ok, margin > 1.e-8)
        # A failed sufficient test alone cannot show ineligibility.
        check(margin > 1.e-8 or not center_ok or int(c.sum())*5 < TOTAL*4, "need exact spot positions")
        rows.append(dict(key=k, pass_case=ok, dangerous=danger, chosen_m=q["height_m"], chosen_bias=q["bias_px"],
                         dz_m=dz, db_row=db, fixed=int(masks["fixed"].sum()), common=int(c.sum()),
                         fraction=float(c.mean()), center=bool(c[MID, MID]), center_disc_ok=center_ok,
                         box_clearance_min_m=margin, all_positions_proved=margin > 1.e-8,
                         common_mae_m={name: float(np.mean(np.abs(a[name][c]-truth[c]))) for name in METHODS}))
    n = sum(t["pass_case"] for t in rows)
    bad = sum(t["dangerous"] for t in rows)
    return dict(revision=REV, sha256=pin, n=len(rows), qualified=n, dangerous=bad, axis_bound_m=bound,
                proceed=len(rows) == 5 and n >= 4 and bad == 0, cases=rows)


if __name__ == "__main__":
    import sys
    target = HERE/"first.json"
    v = first(*joined())
    if sys.argv[1:] == ["--create"]:
        with target.open("xb") as f:
            f.write(asjson(v))
    else:
        check(target.read_bytes() == asjson(v), "first decision differs")
    print(v["qualified"], v["dangerous"], v["proceed"])
