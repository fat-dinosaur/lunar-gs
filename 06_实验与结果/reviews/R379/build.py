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


def observer(scene, center, audit):
    import numpy as np
    from surface import ORI, LOW, HIGH, RAMP, basis, layout
    B = basis(*ORI)
    shift, span = layout(scene, B, 1.4)
    package = dict(anchor=center.tolist(), low=LOW, high=HIGH, colors=RAMP.tolist(),
                   offset=(B.T@np.r_[shift, 0.]).tolist(), angles=ORI, span=span,
                   changes=[e['id'] for e in audit['examples'] if e['reason']=='move'], scene={})
    for key, group in scene.items():
        package['scene'][key] = [
            dict(id=o['id'], p=o['p'].tolist(), LT=o['L'].T.tolist(),
                 Q=np.linalg.inv(o['L']@o['L'].T).tolist(), z=o['z'], a=o['a'], gray=o['gray'])
            for o in group]
    shell=(HERE/'near.html.in').read_text(encoding='utf8')
    return shell.replace('__DATA__',json.dumps(package,allow_nan=False,separators=(',',':'))).encode()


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
    save('observer.html',observer(scene,states['base']['xyz'][marks[0]],audit))
    summary=(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    save('audit.json',summary)
    if args.check:
        require(summary==(HERE/'audit.json').read_bytes(),'published audit')


if __name__=='__main__':
    main()
