"""Read and verify all committed outputs. No image products leave the worktree."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from source import parser, station, verify, check
from baseline import summarize
from compare import compare
from features import key, cache
import numpy as np
import ledger
import paired
import link


def main():
    p = parser()
    p.add_argument("--cached",action="store_true",help="reuse the three local flag arrays after checking hashes")
    args = p.parse_args()
    rows,br,ov = [],[],[]
    for s in "ABC":
        a = station(args,s)
        base,bridge,overlap = summarize(a)
        rows.extend(base)
        br.extend(bridge)
        ov.append(overlap)
        path = key(a)
        if not args.cached:
            v = cache(a)
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open("xb") as out:
                    np.save(out,v,allow_pickle=False)
            check(np.array_equal(v,np.load(path,allow_pickle=False)),s,"cache")
            del v
        del a
    compare(rows,br)
    verify({"baseline.csv":rows,"bridge.csv":br,"overlap.csv":ov},args.create)
    verify(link.audit(args),args.create)
    verify(ledger.audit(args),args.create)
    verify(paired.audit(args),args.create)


if __name__=="__main__":
    main()
