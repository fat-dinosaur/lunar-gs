"""R397 已公开轻量证据一致性检查。无参数时不打开实物。"""
import sys
import evidence as e


def main():
    a = e.load(e.HERE/"results.json")
    case = e.load(e.HERE/"regression.json")
    receipt = e.load(e.REC/"E079/candidates.json")
    e.need(not receipt["training_allowed"] and not receipt["allow_after_native_check"] and
           not receipt["roles"] and receipt["sparse_equal"] is None and
           receipt["max_abs_error"] is None and a["seal"]["pins"] == list(e.PINS), "abort")
    e.need(a["seal"]["total"] == 162 and a["seal"]["selection"] == 154, "inventory")
    e.need(0 < a["queries"]["wrap"] <= a["queries"]["qcount"] and
           a["queries"]["changed_safe"] == a["queries"]["false_found"] == 0, "scope")
    e.need(case["physical"]["full_canvas_max_abs"][0] > 1.e-7 >=
           case["physical"]["full_canvas_max_abs"][1], "fixture")
    e.need(a["max_safe"] == (2**31-1)//13581, "overflow")
    for role in e.ARMS:
        r = a["arms"][role]
        c = r["full"]
        e.need(r["A_equal"] and r["B_within"] == (role not in ("joint", "ncc_raw")), "conditions")
        e.need(c["over"] == sum(c["over_by_eye"]) == c["over_single"]+c["over_overlap"]
               and r["over_safe"] == c["over_outside"] == 0, "positions")
        e.need(sum(c["old_counts"]) == a["events"] == receipt["events"], "old events")
        e.need(c["naive_vs_third"] <= 1.e-7 and r["wide_vs_third"] <= 1.e-7 and
               r["wide_vs_ref"] <= 1.e-7, "diagnostic agreement")
        if c["over"]:
            ray = r["ray"]
            e.need(len(ray["new"]) == 1, "single maximum")
            atom = ray["new"][0]
            g, h, t, b = atom["gray"], atom["effective_alpha"], atom["T"], atom["B"]
            physical = ray["old"]+h*t*(g-b)
            tail = ray["old"]+h*ray["T_end"]*g
            e.need(max(abs(physical-ray["full"]), abs(tail-ray["sealed"]),
                       abs(abs(physical-tail)-c["sealed_vs_naive"])) <= 1.e-12, "witness")
            e.need(abs(physical-tail) <= h*(t-ray["T_end"])+1.e-12, "opacity bound")
        for q in ("q_all", "q_support", "q_over"):
            if r[q]:
                e.need(sorted(r[q]) == r[q] and r[q][-1] <= c["sealed_vs_naive"], "quantiles")
                if q == "q_all" or c["over"]:
                    e.need(r[q][-1] == c["sealed_vs_naive"], "domain maximum")
    local = a["arms"]["joint"]["local"]
    for key in ("peak_certificates", "order_certificates"):
        for x, y in local[key]:
            e.need(x["recorded"] >= y["recorded"] and
                   x["upper"]+1.e-8 < y["fixed"]-y["rounding"], "fixed slot inequalities")
    e.need(len({x["anchor"] for x, y in local["peak_certificates"]}) ==
           local["inconsistent_anchors"] == 7, "anchors")
    if len(sys.argv) > 1:
        d = e.open_data()
        e.need(d.seal["total"] == 162, "inventory")
        for arm in e.ARMS:
            d.fixed(arm)
        e.need(e.load(d.out/"results.json") == a, "output")
        print("sealed 162 files and field identities OK")
    print("R397 summary OK; E079 remains blocked")


if __name__ == "__main__":
    main()
