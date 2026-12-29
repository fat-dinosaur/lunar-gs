"""Registered common-checkpoint experiment. Diagnostics are part of the forecast seal."""
from archive_adapter import run, need, REC, sha, load

ARMS=('C0S1','C1S1','C0S0','C1S0','XYZ','QSA','REP')
AUX=REC/'E067/diagnostics.json'


def decide(rows):
    lock=load(REC/'E067/predictions.json')['files']
    need(sha(AUX)==lock[AUX.name],'diagnostics fingerprint')
    d=load(AUX)
    need(d['frozen_equals_mid'] and all(d['branches'][k]['clone_matches'] for k in ARMS),'clone')
    before=d['common']['mid']['patch']
    patch={k:d['branches'][k]['final']['patch'] for k in ARMS}
    m,a,b,c,h=[rows[k] for k in ('mid','C0S1','C1S1','C0S0','C1S0')]
    half=all(b[f]-m[f]<=.5*(a[f]-m[f]) for f in ('fine_capped_mm','x4f_capped_mm'))
    holds=(half and b['main_fail']<=5800 and b['fine_capped_mm']<=16 and b['x4f_capped_mm']<=3.7 and
           patch['C1S1']<=before)
    refuted=(a['fine_capped_mm']-b['fine_capped_mm']<.4 and
             a['x4f_capped_mm']-b['x4f_capped_mm']<.3 and patch['C1S1']>before)
    topology=c['x4f_capped_mm']<=3.6 and a['x4f_capped_mm']-c['x4f_capped_mm']>=.7
    return dict(split='development',cases=rows,patch=dict(mid=before,**patch),
                color_supported=holds,color_refuted=refuted,topology_signal=topology,
                residual=h['fine_capped_mm']>16.5 and h['x4f_capped_mm']>4.)


if __name__=='__main__':
    data={'mid':('C0S1','mid'),**{m:(m,'final') for m in ARMS}}
    run('E067',data,('9d4e6489','7e65f43f','73dab2e2'),decide,[AUX])
