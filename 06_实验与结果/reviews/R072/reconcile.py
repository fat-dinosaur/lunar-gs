"""Rebuild the published claims from the independent cost ledger."""
import csv
from fractions import Fraction
from io import StringIO
import json

from .public import PAIRS, check, compact, sha

PARTS = ("summary.json", "channel.json", "horizontal.json", "contrasts.csv", "strata.csv", "report.md")
TRADITIONAL = {"traditional_vs_gs": "reverse", "prior_vs_traditional": "forward",
               "traditional_vs_stereo": "reverse", "traditional_vs_p_gs": "reverse"}


def _csv(table):
    buf = StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(table[0].keys())
    writer.writerows(r.values() for r in table)
    return buf.getvalue().encode("utf-8")


def _claims(groups, extension):
    main = groups["same_disc"]["common6"]["pairs"]["prior_vs_gs"]["5"]
    tests = groups["same_disc"]["common"]["pairs"]
    forward = {k: v["5"]["passes"] for k, v in tests.items()}
    six = {k: v for k, v in forward.items() if k.endswith("_vs_p_gs")}
    three = {k: v for k, v in forward.items() if k not in six}
    four = {k: tests[k]["5"]["passes" if sign == "forward" else "reverse_passes"]
            for k, sign in TRADITIONAL.items()}
    check(len(six) == 6 and len(three) == 3 and len(four) == 4, "claim inventory")
    decisions = dict(primary=main["passes"], primary_reverse=main["reverse_passes"],
                     secondary=all(six.values()) if extension else None,
                     traditional=all(four.values()) if extension else None)
    return dict(primary=main, conclusions=decisions, additional=three,
                secondary=dict(extension=extension, flags=six, all_pass=extension and all(six.values())),
                traditional=dict(extension=extension, directions=TRADITIONAL.copy(), flags=four,
                                 all_pass=extension and all(four.values())))


def _pairs(groups, extension):
    rows, discrepancies, public = [], {}, []
    for mask, a, b in PAIRS:
        name = a + "_vs_" + b
        g = groups["same_disc"][mask]
        values = g["pairs"][name]
        r = values["5"]
        q, fp = r["exact"], r["binary64"]
        delta = Fraction(fp["net_m"]) - Fraction(q["net_m"])
        changed = [k for k in ("passes", "reverse_passes") if fp[k] != q[k]]
        discrepancies[name] = dict(net_error_m=float(delta), changed=changed,
                                   passes=fp["passes"], reverse_passes=fp["reverse_passes"])
        scope = "primary" if mask == "common6" else "extension" if extension else "diagnostic"
        row = dict(mask=mask, comparator=a, candidate=b, scope=scope,
                   original=g["original"], predicted=g["predicted"], available=g["available"],
                   coverage=r["coverage"], orbits=r["orbits"],
                   risk_before_m=g["methods"][a]["service5"], risk_after_m=g["methods"][b]["service5"],
                   cap1_m=values["1"]["net_m"], cap5_m=r["net_m"], cap20_m=values["20"]["net_m"],
                   exact_coverage=q["coverage"], exact_net_m=q["net_m"], positive_m=r["positive_m"],
                   negative_m=r["negative_m"], cancellation=r["cancellation"],
                   conditional_raw_m=r["conditional_raw_m"], potential_low_m=r["potential_low_m"],
                   potential_high_m=r["potential_high_m"], leave_min_m=r["leave_one_min_m"],
                   leave_max_m=r["leave_one_max_m"], passes=q["passes"], reverse=q["reverse_passes"],
                   fp_net_m=fp["net_m"], fp_passes=fp["passes"], fp_reverse=fp["reverse_passes"],
                   fp_differs=bool(changed))
        rows.append(row)
        # Whitelist only aggregate values. No per-window, per-orbit or reference vector.
        public.append(dict(mask=mask, comparator=a, candidate=b, scope=scope,
                           original=row["original"], predicted=row["predicted"],
                           available=row["available"], orbits=q["orbits"], coverage=q["coverage"],
                           before_m=g["exact"]["service5"][a], after_m=g["exact"]["service5"][b],
                           net_m=q["net_m"], leave_min_m=q["leave_one_min_m"],
                           leave_max_m=q["leave_one_max_m"], passes=q["passes"],
                           reverse_passes=q["reverse_passes"], fp_differs=bool(changed)))
    return rows, discrepancies, public


def _display(body, table, conclusions, loss):
    def flag(v):
        return "仅诊断" if v is None else "支持" if v else "不支持"

    lines = body.decode("utf8").splitlines()
    expected = (f"原六法 GS 优于 prior 的预定判据为**{flag(conclusions['primary'])}**，反向为"
                f"**{flag(conclusions['primary_reverse'])}**。十法 p_gs 六项联合为"
                f"**{flag(conclusions['secondary'])}**，稳健局部平面四项联合为"
                f"**{flag(conclusions['traditional'])}**。")
    check(len(lines) > 20 and lines[0] == "# E022 双右相对高差评分" and lines[4] == expected and
          lines[-1].startswith(f"同帧可评边从六法到十法减少 {loss} 条。"), "report verdict")
    data = []
    for r in table:
        cells = [r["comparator"] + " → " + r["candidate"], str(r["available"]),
                 format(r["coverage"], ".4%"), format(r["cap5_m"], ".7f"),
                 f"[{r['leave_min_m']:.6f}, {r['leave_max_m']:.6f}]",
                 flag(r["passes"]), flag(r["reverse"]), "有" if r["fp_differs"] else "无"]
        data.append("|" + "|".join(cells) + "|")
    check([line for line in lines if line.startswith("|")][:12][2:] == data, "report scores")


def verify(meta, reasons, groups, strata, audit, files):
    check(type(files) is dict and set(files) == {*PARTS, "audit.json"} and
          all(type(data) is bytes and 0 < len(data) < 4_000_000 for data in files.values()), "bundle")
    manifest = json.loads(files["audit.json"])
    scope = manifest["scope"]
    check(scope in ("ten", "six") and manifest["mode"] == "settlement", "mode")
    extension = scope == "ten"
    claims = _claims(groups, extension)
    conclusions = claims["conclusions"]
    expected = dict(schema="E022.aperture_score.1", scope=scope, mode="settlement",
                    stations=364, beams=3374, same=5648, cross=8179, strict_contrasts=10, strata=1352,
                    conclusions=conclusions,
                    files={k: dict(sha256=sha(files[k]), bytes=len(files[k])) for k in PARTS})
    for k in ("protocol_sha256", "job_sha256", "eligible_sha256", "eligible_count", "receipts_sha256"):
        expected[k] = meta[k]
    check(compact(expected) + b"\n" == files["audit.json"], "manifest or verdict")
    table, differences, pairs = _pairs(groups, extension)
    summary = dict(**meta, **claims, groups=groups, crosscheck=audit, fp_comparison=differences,
                   reference_reasons=reasons, scope=scope, mode="settlement")
    check(compact(summary) + b"\n" == files["summary.json"], "full settlement")
    check(_csv(strata) == files["strata.csv"], "strata")
    check(_csv(table) == files["contrasts.csv"], "contrasts")
    _display(files["report.md"], table, conclusions, groups["same_disc"]["loss_to_common"]["available"])
    return dict(schema="E022.R072.1", verified=True, scope=scope, audit_sha256=sha(files["audit.json"]),
                job_sha256=meta["job_sha256"], receipts_sha256=meta["receipts_sha256"],
                eligible_sha256=meta["eligible_sha256"], eligible_count=meta["eligible_count"],
                contrasts=pairs, conclusions=conclusions, traditional_flags=claims["traditional"]["flags"],
                checks=dict(windows=364, frames=883, points=3374, same=5648, cross=8179,
                            strata=len(strata), comparisons=audit["comparisons"],
                            strict_pairs=len(pairs), fp_differences=sum(p["fp_differs"] for p in pairs),
                            pressure="manifest_only", admission="external"))
