"""Locate the slope and direction exceptions seen in the post hoc comparison."""
from rebuild import PKG, PUBLIC, SEED, emit, sha, json, roots
from worlds import family
import numpy as np


def main():
    seed = bytes.fromhex(SEED.read_text("ascii"))
    seal = (PKG/"prediction.json").read_bytes()
    assert sha(seal)==roots()[1]
    ids = json.loads(seal)["predictions"]
    edge = []
    refused = []
    counts = dict(active=0,zero_proposal=0,missed=0,overshoot=0,undershoot=0)
    row,col = np.indices((33,33))
    for g in range(64):
        for scene,k,raw,z,h,*_ in family(seed,g):
            assert raw==(PUBLIC/"inbox"/(k+".bin")).read_bytes()
            payload = (PKG/"outputs"/(k+".bin")).read_bytes()
            assert sha(payload)==ids[k]
            pr,_,_,single,guard,lo,hi = np.frombuffer(payload,"<f8").reshape(7,33,33)
            safe = (np.minimum(row,32-row)>=1)&(np.minimum(col,32-col)>=2.25+abs(z)/2)
            assert np.array_equal(safe, (row>=1)&(row<=31)&(col>=3)&(col<=29))
            assert np.array_equal(pr!=z,safe)
            counts["active"] += int(safe.sum())
            counts["zero_proposal"] += int((~safe).sum())
            w = np.clip(z,lo,hi)
            for a in (z,h/64,lo,hi,w):
                assert (abs(np.diff(a,axis=1))<=.25).all()
            assert ((guard>=np.minimum(z,w))&(guard<=np.maximum(z,w))).all()
            assert np.array_equal(guard,np.clip(pr,np.minimum(z,w),np.maximum(z,w)))
            counts["missed"] += int(((guard==z)&(w!=z)).sum())
            counts["overshoot"] += int(((pr!=guard)&(guard!=z)).sum())
            counts["undershoot"] += int(((guard!=w)&(guard!=z)).sum())
            def locate(i,j,length):
                rec = dict(group=g,scene=scene,key=k,row=int(i),col=int(j))
                for m,v in (("truth",h/64),("initial",z),("proposal",pr),("single",single),
                            ("guard",guard),("projection",w),("lower",lo),("upper",hi)):
                    rec[m] = v[i,j:j+length].tolist()
                return rec
            for i,j in np.argwhere((guard==z)&(w!=z)):
                refused.append(locate(i,j,1))
            for m,v in (("guard",guard),("single",single)):
                dx = abs(np.diff(v,axis=1))
                for i,j in np.argwhere(dx>.25):
                    edge.append(dict(method=m,difference=float(dx[i,j]),**locate(i,j,2)))
    edge.sort(key=lambda x:-x["difference"])
    print(counts,len(edge),edge[0],refused)
    emit("witness.json",dict(counts=counts,edges=edge,missed=refused))


if __name__=="__main__":
    main()
