"""Generate only analytic probabilities and constructed score-level examples.

No images, surfaces, training, official observations or external inputs.
Run with --check to compare local tables, or --write to regenerate them.
"""

import argparse
from csv import writer
from fractions import Fraction as Q
from functools import lru_cache
from io import StringIO
from math import comb, fsum
from pathlib import Path

from decision import (ALPHA, CAL_ALPHA, PM, Case, assess, cutoffs, e003_algebra,
                      p_joint, threshold, upper_bound)


@lru_cache(maxsize=1024)
def mass(n, p):
    """Small prospective design grids. Float probabilities, not used to decide tests."""
    if not 0 <= p <= 1 or n < 0:
        raise ValueError("invalid binomial law")
    return tuple(comb(n, k)*p**k*(1-p)**(n-k) for k in range(n+1))


def lower(n, p, k):
    return fsum(mass(n, p)[:max(0, k+1)])


def joint_power(n, w, h, r, both, alpha=ALPHA):
    """Model with 0 or 4 credits only, plus a distribution-free power bound."""
    if not (0 <= both <= min(h, r) and 0 <= w and w+h+r-both <= 1):
        raise ValueError("infeasible overlap")
    u, b, c = cutoffs(n, alpha)
    a = (u+3)//4
    # Reflect W to 1-W. Failure in integer slots means sum U <= u-1.
    fail_gain = upper_bound(n, 1-Q(str(w)), 4*n-u+1)
    pw = fsum(mass(n, w)[a:])
    ph, pr = lower(n, h, b), lower(n, r, c)
    terms = []
    # Condition on number of H, then R within H, then R outside H.
    for i in range(b+1):
        for j in range(min(i, c)+1):
            for k in range(min(n-i, c-j)+1):
                m = mass(n, h)[i] * mass(i, both/h if h else 0)[j]
                m *= mass(n-i, (r-both)/(1-h) if h < 1 else 0)[k]
                rest = 1-h-r+both
                terms.append(m * fsum(mass(n-i-k, w/rest if rest > 0 else 0)[a:]))
    return (u, b, c, pw, ph, pr, float(fail_gain),
            max(0., ph+pr-1-float(fail_gain)), fsum(terms))


def artificial():
    """Hand-specified summaries, with one triple duplicated across diameters."""
    def k(e=0, ok=True, mae=40, bias=0):
        return Case("K", ok, e, mae, bias)

    def g(e=0, ok=True, mae=40, bias=0):
        return Case("G", ok, e, mae, bias)

    r, x = Case("R"), Case("X")
    clean = (k(), k(), k())
    wrong = (k(-220, False), k(160, False), k())
    fixed = (g(-40), g(20), k())
    return {
        "keep": (clean, clean),
        "fix_PM": (wrong, fixed),
        "correct_common_mode": ((k(-160, False), k(-160), k()), (g(), g(), k())),
        "cancel": ((k(-300, False), k(100, False), k()),
                   (g(-310), g(-110), g(10))),
        "shift_bias": (wrong, (g(-40, mae=140, bias=120), g(20), k())),
        "label_only": ((k(-60, False), k(60, False), k()), (g(-60), g(60), k())),
        "depth_only": ((k(-220), k(160), k()), fixed),
        "false_M": (wrong, (g(-40), g(20, False), k())),
        "lost_F": (clean, (k(), k(), r)),
        "avoid_wrong_M": ((k(), k(210, False), k()), (k(), r, k())),
        "partial_damage": ((k(), k(210, False), k()), (g(200), r, k())),
        "refuse_everything": (wrong, (r, r, r)),
        "failed_run": (wrong, (x, g(20), k())),
        "rare_offset": (clean, (g(mae=2040, bias=2000),)*3),
        "within_cap": (clean, (g(mae=65, bias=25),)*3),
    }


def case_table():
    yield ("construction", "E003_rule", "U", "W", "H", "R", "qualified",
           "delivered_of_6", "correct_delivered_of_6", "fault_types")
    for name, (b, s) in artificial().items():
        b, s = b*2, s*2
        first = assess(b, s)
        yield (name, int(e003_algebra(b, s)), first["U"], float(first["W"]),
               int(first["H"]), int(first["R"]), int(first["Y"]),
               sum(c.sent for c in s), sum(c.correct is True for c in s),
               "+".join(sorted({reason[0] for reason in first["reasons"]})) or "-")


def mixtures():
    """T-sized deterministic ledgers. Never interpret the old rule count as an E003 test."""
    compositions = {
        "depth_only": {"depth_only": 288},
        "cancel": {"cancel": 288},
        "label_only": {"label_only": 48},
        "rare_cost": {"fix_PM": 48, "rare_offset": 7},
        "hide_hard": {"fix_PM": 48, "avoid_wrong_M": 20},
        "lose_F": {"fix_PM": 48, "lost_F": 8},
        "one_slot": {"only_8P": 41},
    }
    prototypes = {key: (b*2, s*2) for key, (b, s) in artificial().items()}
    # Only one of the four P/M slots is corrected in these blocks.
    clean, _ = prototypes["keep"]
    prototypes["only_8P"] = ((Case("K", False, -220, 40, 0),)+clean[1:],
                             (Case("G", True, -40, 40, 0),)+clean[1:])
    for name, counts in compositions.items():
        mix = dict(counts, keep=288-sum(counts.values()))
        u = h = r = old = delta = 0
        for key, count in mix.items():
            b, s = prototypes[key]
            out = assess(b, s)
            u += out["U"]*count
            h += out["H"]*count
            r += out["R"]*count
            old += e003_algebra(b, s)*count
            delta += sum(int(bool(s[i].correct))-int(bool(b[i].correct)) for i in PM)*count
        yield name, old, u, h, r, delta/1152, float(p_joint(288, u, h, r))


def power_table():
    yield ("scenario", "n", "alpha", "pW", "pH", "pR", "pHR", "min_U", "max_H", "max_R",
           "all4_gain_power", "power_H", "power_R", "gain_failure_bound",
           "joint_lower", "all4_joint_power")
    settings = [
        ("design", .18, .015, .04, .01),
        ("overlap0", .18, .015, .04, 0.),
        ("overlap_all_H", .18, .015, .04, .015),
        ("lower_gain", .15, .02, .05, .01),
        ("near_harm_limit", .18, .04, .04, .01),
        ("near_coverage_limit", .18, .015, .08, .01),
        ("win_null", .10, 0., 0., 0.),
        ("harm_null", .30, .05, 0., 0.),
        ("incomplete_null", .30, 0., .10, 0.),
        ("three_confirmatory", .18, .015, .04, .01),
    ]
    for key, *rates in settings:
        alpha = ALPHA/3 if key == "three_confirmatory" else ALPHA
        for n in ((32, 64, 96, 128, 160, 192, 224, 240, 248, 256, 288, 320) if key == "design"
                  else (288,)):
            yield (key, n, float(alpha), *rates, *joint_power(n, *rates, alpha))


def calibration_table():
    yield ("route_exposures", "max_bad", "qualify_at_risk_0.01", "qualify_at_risk_0.05",
           "qualify_at_risk_0.10")
    for m in (1, 32, 60, 61, 72, 82, 83, 96, 102, 115, 120, 136, 152, 160, 180, 200, 240, 288, 384):
        k = threshold(m, Q(1, 10), False, CAL_ALPHA)
        yield (m, k, *(lower(m, p, k) for p in (.01, .05, .1)))


@lru_cache(maxsize=512)
def cal_cap(m):
    return threshold(m, Q(1, 10), False, CAL_ALPHA) if m else -1


def gate_power(n, keep, update, bad_k, bad_g):
    """Screening probability of one fixed recipe under an iid single-case model."""
    if not (0 <= keep < 1 and 0 <= update <= 1-keep):
        raise ValueError("invalid route probabilities")
    pk = mass(n, keep)
    good_k = [lower(m, bad_k, cal_cap(m)) for m in range(n+1)]
    good_g = [lower(m, bad_g, cal_cap(m)) for m in range(n+1)]
    sent_min = (9*n+9)//10
    return fsum(pk[k] * good_k[k] * mass(n-k, update/(1-keep))[g] * good_g[g]
                for k in range(n+1) for g in range(max(0, sent_min-k), n-k+1))


def tables():
    for name, rows in (("cases.csv", case_table()), ("power.csv", power_table()),
                       ("calibration.csv", calibration_table())):
        out = StringIO()
        csv = writer(out, lineterminator="\n")
        for row in rows:
            csv.writerow(format(v, ".12g") if isinstance(v, float) else v for v in row)
        yield name, out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in tables():
        path = Path(__file__).resolve().parent / name
        if args.write:
            path.write_text(content, encoding="utf8", newline="\n")
        if args.check and path.read_text(encoding="utf8") != content:
            raise ValueError(f"mismatch in {name}")
        print(name, "rows", len(content.splitlines())-1)
    print("T=288 cutoffs", cutoffs(288))
    for row in mixtures():
        print(*row)
    for tally in ((161, 7, 19), (161, 8, 0), (161, 0, 20), (160, 0, 0)):
        print(tally, "joint p", float(p_joint(288, *tally)))
    for update, bad in ((.34, .005), (.34, .01), (.34, .05), (.10, .005)):
        print("C=384 update, risk, pass", update, bad,
              gate_power(384, .99-update, update, bad, bad))
