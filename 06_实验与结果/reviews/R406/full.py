"""Camera-sized, entirely manufactured regression. No external file inputs."""
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
import sys
import run as app
from run import api, make, w, ev, model, need, HERE, np


def smoke():
    t = perf_counter()
    k = api.Stereo(2880,432,4161.221,4161.221,1445.077,216.186,.176252,1654.136)
    grid = (384,512)
    y,x = np.indices(grid,dtype=np.int64)
    D = 360.+.25*y-.15*x+20.*(x>256)
    D[192:194,0:16] = 208.
    old = np.where(((x+2*y)%4)==0,D,np.nan)
    data = make.Input(k,w.CORE,np.full((2,432,2880),112,dtype=np.uint8),old,-202,1166)
    data.check()
    p = make.pack(data,D,slope=make.gradient(D))
    base = make.lift(data,p)
    context = (*data.masks(),w.domains(data))
    choices,stats = model.optimise(data,base)
    score_time = perf_counter()-t
    with TemporaryDirectory(dir=HERE) as tmp:
        role = app.one(data,base,p,choices,'dual',Path(tmp)/'dual',context)
    need(role['audit']['kernels']==196608 and role['views']['left']['proxy']['unread']==0,
         'manufactured coverage')
    # A 32-bit concatenated key would be unsafe. The score only uses separated indices.
    a = np.array([158124,158125,1244159],dtype=np.int64)
    n = 13581
    need((a*np.int64(n)).tolist()==[int(x)*n for x in a],'width check')
    return dict(artificial_only=True,elapsed=app.timing(t),peak_bytes=w.peak(),prepare_s=score_time,
                role=role,proxy=stats)


if __name__=='__main__':
    q=smoke()
    if len(sys.argv)==2:
        w.save_json(Path(sys.argv[1]),q)
    print(q['elapsed'],q['peak_bytes'],q['role']['audit'])
