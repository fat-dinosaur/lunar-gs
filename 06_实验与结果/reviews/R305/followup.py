"""Post-hoc R305 comparison of new answers across the two downward changes."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from predict import HERE, RANGES, np, need
from data import locked,station
from migration import count
from report import totals,render


def analyze(q,states,dt,zt,fb):
    old = states["base"]
    e = q & old.gross & old.edge
    live = q & old.valid
    row = dict(n=count(e),base=count(live),precision_diff=0)
    families = []
    for arm,(lo,hi) in RANGES.items():
        state = states[arm]
        z = fb*16/np.where(state.valid,state.code,16).astype(float)
        diff = (abs(z-zt)>1.) ^ state.gross
        row["precision_diff"] += count(q,state.valid,diff)
    for prefix in ("H","N"):
        a,b,c = (states[prefix+m] for m in ("32","48","96"))
        valid = e & a.valid & b.valid
        bad = valid & a.gross & b.gross
        equal = bad & (abs(b.code-a.code)<=16)
        move = bad & (abs((b.code-a.code)-256)<=16)
        interior = ~a.edge & ~b.edge
        limited = live & ~old.gross & ((zt>fb/96+1.)|(zt<fb/RANGES[prefix+"96"][1]-1.))
        need(not count(limited,c.valid,~c.gross),"closed-range bound")
        need(not count(equal,move),"distinct modes")
        fields = dict(xor32=count(e,a.valid,a.gross^(a.code<1024)),
                      xor48=count(e,b.valid,b.gross^(b.code<1024)),both=count(valid),
                      both_bad=count(bad),stable=count(equal),exact=count(bad,a.code==b.code),
                      stable_inside=count(equal,interior),stable_48edge=count(equal,b.edge),
                      moved=count(move),moved_exact=count(bad,b.code-a.code==256),
                      moved_inside=count(move,interior),other=count(bad,~equal,~move),
                      limited=count(limited),lost=count(limited,~c.valid),bad=count(limited,c.gross),
                      ref_lt96=count(live,dt<96))
        row.update({prefix+"_"+k:v for k,v in fields.items()})
        families.append((valid,bad,equal,move,interior))
    h,n = families
    row.update(all_four=count(h[0],n[0]),wrong_four=count(h[1],n[1]),
               stable_four=count(h[2],n[2]),moved_four=count(h[3],n[3]),
               stable_inside_four=count(h[2],n[2],h[4],n[4]),
               moved_inside_four=count(h[3],n[3],h[4],n[4]))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create",action="store_true")
    args = p.parse_args()
    seal,info,rows = locked()
    out = []
    for s in "ABC":
        for k,areas,states,y,x,dt,zt,fb,gap in station(s,seal,info,rows):
            for a,q in areas.items():
                out.append(dict(pair=k,area=a,**analyze(q,states,dt,zt,fb)))
            del states
    totals(out,("area",))
    body = render(out)
    file = HERE/"followup.csv"
    if args.create:
        with file.open("x",encoding="utf-8",newline="") as f:
            f.write(body)
    else:
        need(file.read_text("utf-8")==body,"follow-up reproduction")
    print(len(out),"rows")


if __name__=="__main__":
    main()
