"""Offline render and verification of the sealed E076 prediction illustration."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys
import os

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
for k in ('MKL','OPENBLAS','BLIS','NUMEXPR','OMP'):
    os.environ[k+'_NUM_THREADS']='1'
os.environ['MPLBACKEND']='Agg'
os.environ['CUDA_VISIBLE_DEVICES']=''


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('run','zer','photo','output'):
        cli.add_argument('--'+k, type=Path, required=True)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    folder=args.output.resolve()
    if folder.name!='R379-viewer' or folder.parent!=args.run.resolve().parent or folder.is_relative_to(args.zer.resolve()):
        raise ValueError('use the R379-viewer sibling of the sealed run')
    folder.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(folder/'mpl')
    from evidence import read, require
    from surface import objects
    from plate import figure, products
    states, near, marks, uv, windows, audit=read(args.run,args.zer,args.photo)
    scene=objects(states,near)
    fig, geometry=figure(scene,uv,windows,audit,marks)
    audit['render']=geometry
    def save(name,data):
        path=folder/name
        if args.check:
            require(path.read_bytes()==data, name+' differs')
        else:
            require(not path.is_symlink(),'output symlink')
            path.write_bytes(data)
        print(name, len(data), sha256(data).hexdigest())
    for name, data in products(fig):
        save(name,data)
    summary=(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    save('audit.json',summary)
    if args.check:
        require(summary==(HERE/'audit.json').read_bytes(),'published audit')


if __name__=='__main__':
    main()
