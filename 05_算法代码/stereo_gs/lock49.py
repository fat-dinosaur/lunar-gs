"""Freeze E049 forecasts independently of the scan and of any score."""
from pathlib import Path
import hashlib, json, sys

ROOT=Path(__file__).resolve().parents[2]
REC=ROOT/'06_实验与结果/records'
KEYS=tuple(f'{i}_{j}' for i in 'ABC' for j in (30,270))
INIT=('sgbm','photo')
TOPS=tuple(range(80,1100,192))
ARMS=('X','N','M','G')

def load(f):
    return json.loads(f.read_text('utf8'))

def save(f,v):
    f.write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False)+'\n',
                 encoding='utf8',newline='\n')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1024*1024):
            h.update(b)
    return h.hexdigest()

def need(ok,message):
    if not ok:
        raise ValueError(message)

def signature(src):
    meta=load(src/'settings.json')
    need(meta['keys']==list(KEYS) and meta['tops']==list(TOPS) and meta['height']==96
         and meta['steps']==80 and meta['arms']==list(ARMS),'settings')
    need(all(sha(ROOT/k)==v for k,v in meta['code'].items()),'changed training input')
    blocks={}
    for k in KEYS:
        for init in INIT:
            for top in TOPS:
                tag=f'{k}_{init}_{top}'
                b=src/tag
                d=load(b/'done.json')
                need((d['key'],d['source'],d['top'])==(k,init,top),'condition')
                need(set(d['files'])=={m+'.npz' for m in ('init',*ARMS)},'arms')
                need(all(sha(b/j)==v for j,v in d['files'].items()),'incomplete '+tag)
                blocks[tag]={'files':d['files'],'kernels':d['count'],'completion':sha(b/'done.json')}
    return dict(blocks=blocks,settings=meta,settings_sha256=sha(src/'settings.json'),
                signed_inputs=sha(REC/'E044/predictions.json'))

if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('TRAIN_DIR FRESH_LOCK')
    path=Path(sys.argv[2])
    need(not path.exists(),'reuse of path')
    out=signature(Path(sys.argv[1]))
    path.parent.mkdir(exist_ok=True,parents=True)
    save(path,out)
    print(len(out['blocks']),sum(b['kernels'] for b in out['blocks'].values()),sha(path))
