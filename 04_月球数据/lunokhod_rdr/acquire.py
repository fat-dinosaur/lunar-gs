"""Acquire opaque, record-aligned windows only, after all detached labels have passed."""
from freeze import CACHE, ORBITS, contract, need
from labels import verify
from transport import PDS, NoMultipart, put


def filename(w):
    return w["product"].lower()+f'.{w["first_record"]}-{w["last_record"]}.bin'


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--fetch",required=True,action="store_true")
    p.add_argument("--single",action="store_true")
    p.add_argument("--probe",action="store_true")
    args = p.parse_args()
    win,pts,kernels = contract()
    _,labels = verify(win,pts,kernels)
    client = PDS()
    step = 1 if args.single else 8
    for o in ORBITS:
        pending = [w for w in win if w["orbit"]==o and not (CACHE/filename(w)).exists()]
        while pending:
            group = pending[:step]
            spans = [(w["byte_start"],w["byte_end"]) for w in group]
            url = labels[o]["url"][:-4]+".dat"
            try:
                parts = client.get(url,spans,labels[o]["file_bytes"])
            except NoMultipart:
                need(len(group)>1,"multipart fallback")
                print("endpoint does not support multiple ranges",flush=True)
                step = 1
                continue
            need(len(parts)==len(group),"window count")
            for w,data in zip(group,parts):
                need(len(data)==w["nbytes"],"window length")
                put(filename(w),data)
            del pending[:step]
            print(o,"remaining",len(pending),flush=True)
            if args.probe:
                return


if __name__=="__main__":
    main()
