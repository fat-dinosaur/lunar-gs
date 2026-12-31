"""Local only. --root is the authorized parent of R384, R387 and R391."""
import argparse
from pathlib import Path
import sys
import json
from hashlib import sha256
import os
for k in ('OMP','OPENBLAS','MKL','BLIS','NUMEXPR'):
    os.environ[k+'_NUM_THREADS']='1'
os.environ['MPLBACKEND']='Agg'
os.environ['CUDA_VISIBLE_DEVICES']=''
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    out=args.root/'R395'
    if out.is_symlink() or out.is_junction() or out.resolve().is_relative_to(HERE):
        raise ValueError('unsafe output')
    out.mkdir(exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(out/'mpl')
    from source395 import extract, require
    from render395 import audit
    from poster import products
    data=extract(args.root)
    info,ray=audit(data)
    require(info['geometry_sha256']=='9a79781e44882f48a1843a9092e17251488c744a86c48113233426c1fd3841ce',
            'independently checked geometry')
    def emit(name,raw):
        f=out/name
        require(not f.is_symlink(),'link')
        if args.check:
            require(f.read_bytes()==raw,name+' differs')
        else:
            f.write_bytes(raw)
        print(name,len(raw),sha256(raw).hexdigest())
    raw=(json.dumps(info,indent=2,allow_nan=False)+'\n').encode()
    emit('audit.json',raw)
    if args.check:
        require((HERE/'audit.json').read_bytes()==raw,'audit differs')
    from viewer395 import build
    emit('observer.html',build(data))
    for name,content in products(data):
        emit(name,content)


if __name__=='__main__':
    main()
