"""Verify E029 B.md numerical statements after independent recomputation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables import identity, contrasts, flat_effects, check, ZONES, EM, ED, alg

cases, test, _ = identity()
report, flat, _ = contrasts(cases, test)
for m, expected, positive in (
        ("transport", (99.905, 94.733, 101.686), (8, 8, 8)),
        ("negative", (-334.233, -320.288, -339.038), (0, 0, 0)),
        ("shift", (8.032, -48.294, 27.436), (5, 0, 8))):
    triples = []
    for k in cases:
        if k[-1] != "P":
            continue
        for t in (0, 1):
            other, b = test[k+(m, t)], test[k+("zero", t)]
            triples.append((k, t, [float(b[z])-float(other[z]) for z in ZONES]))
    counts = [sum(q[j]>EM for _, _, q in triples) for j in range(3)]
    nominal = [q for k, t, q in triples if k[2]==t==0]
    print(m, "positive whole/inner/outer", counts, "nominal",
          [sum(q[j]>EM for q in nominal) for j in range(3)], "/", len(nominal))
    print("whole-positive with worse inner", sum(q[0]>EM and q[1]<-EM for _,_,q in triples))
    for j, z in enumerate(ZONES):
        row = report["P","zero",m,"both",z]
        check(round(1e6*row["mse_improvement"],3)==expected[j] and
              row["mse_positive_groups"]==positive[j], "B.md lines 15-17")
        print(z, 1e6*row["mse_improvement"], row["mse_positive_groups"])
    if m == "shift":
        check(counts[1]==30 and sum(q[0]>EM for q in nominal)==2, "shift")
    else:
        check(all((1 if m=="transport" else -1)*q[0]>EM for _, _, q in triples), "polarity")

for w, ref, expected in [
    ("P","splat",[103,11,4,10,0,10.318,7]), ("P","height",[45,15,9,59,0,-.194,3]),
    ("M","zero",[0,0,27,101,0,-8.034,0]), ("F","zero",[0,0,33,95,0,-6.597,1])]:
    r = report[w,ref,"transport","both","mse"]
    stats = [r[k] for k in alg[:5]]+[round(1000*r["d_improvement_m"],3),r["mse_positive_groups"]]
    print(w, ref, stats)
    check(stats==expected, "B.md lines 25-28")

wins = [r for r in flat if r["gain"]>EM and abs(r["depth_m"])>ED]
s = flat_effects(flat)["both_both"]
check((len(wins),s["n_clean"],s["both_zones"],s["positive"]) == (60,38,30,39), "flat counts")
check(min(s["group_counts"])>0, "groups")
clean = [r for r in wins if not r["noise"]]
print("max clean gain", max(r["gain"] for r in clean))
print("max clean mm", 1000*max(abs(r["depth_m"]) for r in clean))
print("max noisy", max((r for r in wins if r["noise"]), key=lambda r: abs(r["depth_m"])))
print("nominal example", next(r for r in flat if r["group"]==7 and r["world"]=="F"
      and r["law"]=="lambert" and r["rotate"]==r["b_turn"]==0 and r["noise"]==.002))
print("negated P below -1 m", sum(float(v["depth"]) < -1 for k,v in test.items()
                                 if k[4:6]==("P", "negative")))
print("nominal >10 mm", [(r["world"],r["depth_m"]) for r in wins
                         if r["b_turn"]==0 and abs(r["depth_m"])>.01])
print("B nominal, A nominal flat wins", sum(r["rotate"]==r["b_turn"]==0 for r in wins))
print("smallest over-threshold MSE gain", min(r["gain"] for r in wins))

# Interpretive check only, not part of the author's three reference contrasts.
for candidate in ("shift", "negative"):
    for z in ZONES:
        dv = [(k, t, float(test[k+(candidate,t)][z])-float(test[k+("transport",t)][z]))
              for k in cases if k[-1]=="P" for t in (0,1)]
        print(candidate, z, "on-site better", sum(v>EM for _,_,v in dv), "/", len(dv),
              "nominal", sum(v>EM and k[2]==t==0 for k,t,v in dv), "min gap", min(x[2] for x in dv))
print("distinct B pair hashes among flat counterexamples",
      len({test[(r["group"],r["law"],r["rotate"],r["noise"],r["world"],"transport",r["b_turn"])]
           ["b_img_sha"] for r in wins}))
print("flat positive differences >10 mm", [(r["world"],r["b_turn"],r["depth_m"])
      for r in wins if r["depth_m"]>.01])

# Nominal B and both arms nominal are different denominators.
for selected in ("B0", "A0B0"):
    q = [r for r in wins if not r["b_turn"] and (selected=="B0" or not r["rotate"])]
    print(selected, "wins", len(q), "positive", sum(r["depth_m"]>ED for r in q),
          "max positive mm", 1000*max(r["depth_m"] for r in q))
for w in "PMF":
    print("negated",w,"positive", sum(float(v["depth"])>0 for k,v in test.items()
                                      if k[4:6]==(w,"negative")))
for w in "MF":
    print("flat pair wins", w, {str(t):sum(r["world"]==w and r["b_turn"]==t for r in wins)
                                 for t in (0,1)})
print("mask full support row slots", len(test)*882)
