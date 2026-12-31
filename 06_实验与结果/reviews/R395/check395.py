"""Independent arithmetic replay, without images, reference or rendering modules."""
import argparse
import hashlib
import json
from pathlib import Path
import os
for key in ('OMP','OPENBLAS','NUMEXPR','MKL','BLIS'):
    os.environ[key+'_NUM_THREADS']='1'
import numpy as np

HERE=Path(__file__).resolve().parent


def check(root):
    audit=json.loads((HERE/'audit.json').read_bytes())
    raw=(HERE.parent/'R387/manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=audit['manifest']:
        raise ValueError('manifest')
    hashes=json.loads(raw)['files']
    a,b=np.deg2rad([65,28])
    ca,sa,cb,sb=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
    B=np.array([[1,0,0],[0,cb,-sb],[0,sb,cb]])@np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]])
    f,baseline=4161.221,176.252
    K=np.array([[f,0,1445.077],[0,f,984.186],[0,0,1]])
    R=K.copy()
    R[0,2]=1654.136
    records={}
    for stage in ('initial','final'):
        name='nearest/'+stage+'.npz'
        with (root/'R387'/name).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=hashes[name]:
                raise ValueError('field')
            stream.seek(0)
            with np.load(stream,allow_pickle=False) as n:
                xyz=n['xyz'].astype(float)*1000
                s=n['scale'].astype(float)*1000
                q=n['quat'].astype(float)
                np.testing.assert_array_equal(n['id'],np.arange(196608))
                np.testing.assert_array_equal(n['parent'],-1)
                np.testing.assert_array_equal(n['born'],0)
        left=K@xyz.T
        right=R@(xyz-[baseline,0,0]).T
        l,v=left[:2]/left[2]
        u,t=right[:2]/right[2]
        np.testing.assert_array_equal(v,t)
        np.testing.assert_allclose(f*baseline/(l-u+209.059),xyz[:,2],rtol=0,atol=1e-9)
        if stage=='initial':
            rows,cols=np.divmod(np.arange(196608),512)
            np.testing.assert_allclose([l,v],[1184+cols,802+rows],rtol=0,atol=.002)
        for case in audit['sample']:
            j=case['root']
            w,x,y,z=q[j]/np.linalg.norm(q[j])
            C=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            L=B@(np.eye(3)+2*(w*C+C@C))*s[j]
            radii=np.linalg.svd(L[:2],compute_uv=False)
            S=L@L.T
            h=np.sqrt(S[2,2]-S[2,:2]@np.linalg.solve(S[:2,:2],S[:2,2]))
            records[j,stage]=[format(val,'.8f') for val in (l[j],v[j],u[j],xyz[j,2],*radii,h)]
    rows=[records[case['root'],stage] for case in audit['sample'] for stage in ('initial','final')]
    if hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()!=audit['geometry_sha256']:
        raise ValueError('geometry mismatch')
    print('Full camera and identity checks, eight geometry tuples verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    check(parser.parse_args().root)
