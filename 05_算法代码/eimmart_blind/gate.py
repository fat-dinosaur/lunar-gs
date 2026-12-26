"""E020 五例准入。原六法与首峰唯一决定 proceed，十法只记录扩展项。"""
from math import isfinite

if __package__:
    from .seals import IDS, N, require
else:
    from seals import IDS, N, require

MIN_COUNT = (4*N*N+4)//5  # ceil(0.8 * 129**2) = 13313


def gate(result, height_m, bias_px, count6, support6, count10, support10):
    """第二景行偏为 observed − nominal。不得用表面中心或稀疏估计替代 chosen。"""
    require(isfinite(height_m) and isfinite(bias_px), "nonfinite reference")
    require(0 <= count10 <= count6 <= N*N and (not support10 or support6),
            "inconsistent support")
    chosen = result["chosen"]
    dz = db = None
    danger = peak_ok = False
    if chosen is not None:
        dz = float(chosen["height_m"]-height_m)
        db = float(chosen["bias_px"]-bias_px)
        require(isfinite(dz) and isfinite(db), "nonfinite selected peak")
        # Retain dangerous first peaks even on a subsequent dense rejection.
        danger = abs(dz) > 40. or abs(db) > 4.
        peak_ok = result["status"] == "ok" and abs(dz) <= 20. and abs(db) <= 1.
    qualified = bool(peak_ok and count6 >= MIN_COUNT and support6)
    extended = bool(qualified and count10 >= MIN_COUNT and support10)
    return dict(status=result["status"], error_m=dz, error_px=db, dangerous=danger,
                common6=count6, support6=support6, common=count10, support10=support10,
                qualified=qualified, qualified10=extended, extension_lost=qualified and not extended)


def decision(split, rows):
    require(split in IDS and tuple(r["key"] for r in rows) == IDS[split], "wrong denominator")
    require(all(not (r["qualified10"] and not r["qualified"]) and
                not (r["qualified"] and r["dangerous"]) for r in rows), "contradictory verdict")
    six = sum(r["qualified"] for r in rows)
    ten = sum(r["qualified10"] for r in rows)
    bad = sum(r["dangerous"] for r in rows)
    return dict(split=split, n=len(rows), qualified=six, qualified10=ten, dangerous=bad,
                extension_losses=six-ten, primary="common6",
                proceed=(six >= 4 and bad == 0) if split == "test" else None,
                extension_pass=(ten >= 4 and bad == 0) if split == "test" else None)
