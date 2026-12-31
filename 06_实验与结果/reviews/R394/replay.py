"""One synthetic-only re-run against the fixed signatures. No model assets."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import subprocess

HERE = Path(__file__).resolve().parent


def call(script, *args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/script),*map(str,args)],
                   cwd=HERE,check=True)


def same(root,*files):
    for f in files:
        if (root/f).read_bytes()!=(HERE/f).read_bytes():
            raise AssertionError('replay mismatch '+f)


def check_keys():
    import numpy as np
    from hard import L
    a = np.array([158123,158124,158125,493184,493185,986369],dtype='i4')
    for j in (0,13580):
        b = L.safe.encode(a,np.int32(j),986370,13581)
        assert b.dtype==np.int64 and b.min()<2**31<=b.max()
        assert b.tolist()==[13581*int(i)+j for i in a]


def main():
    if os.environ.get('CONDA_DEFAULT_ENV')!='py312' or sys.version_info[:2]!=(3,12):
        raise SystemExit('requires py312')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    check_keys()
    call('audit/check.py')
    with TemporaryDirectory(dir=HERE) as folder:
        root = Path(folder)
        call('hard.py',root/'hard.json')
        same(root,'hard.json')
        data = root/'generated'
        call('blind/make.py',data)
        call('predict.py',data/'inputs',root/'lock')
        same(root,'lock/predictions.json')
        call('score.py',data,root/'lock',root/'result')
        same(root,*(f'result/{f}' for f in ('all.csv','metrics.csv','decisions.csv','geometry.csv','totals.json')))
        print('byte-identical fields, traces, hard case and tables')


if __name__=='__main__':
    main()
