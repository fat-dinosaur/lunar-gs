"""Independent PI read-back of the pre-score E074 disparity changes. No labels."""
import argparse
args = argparse.ArgumentParser(description=__doc__)
args.add_argument("run", help="sealed R364 output directory")
from pathlib import Path
import numpy as np
p=Path(args.parse_args().run)
def read(s):
    with np.load(p/(s+'.npz'),allow_pickle=False) as a:
        return {k:a[k] for k in ('d','winner','zeroed','fallback') if k in a.files}
a=read("field"); good=np.isfinite(a["d"]); assert good.sum()==464937
new=good & ~np.isfinite(read("photo_zero")["d"])
assert new.sum()==1983 and np.array_equal(read("zer")['d'][new],a['d'][new])
for name in ('photo','zero','depth','ablation'):
    t=read(name)
    assert np.array_equal(np.isfinite(t['d']), good) and np.array_equal(t['d'][new],a['d'][new])
    dx=np.abs(a['d'][good]-t['d'][good])
    if name == 'ablation':
        cross=(a['zeroed']!=t['zeroed'])[good]
        print('unequal slope fallback',int(cross.sum()),'over 1 px',int((cross & (dx>1)).sum()),
              'over 4 px',int((cross & (dx>4)).sum()))
    print(name, 'any/switch/>0.01/>1/>4',int((dx>0).sum()), int((a['winner'][good]!=t['winner'][good]).sum()), int((dx>.01).sum()),int((dx>1).sum()),int((dx>4).sum()))
print('same masks and same backup equals zer in all matches', new.sum())
