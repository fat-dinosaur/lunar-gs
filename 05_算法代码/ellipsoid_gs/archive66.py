"""R342 path changes with appearance and support controlled."""
from archive_adapter import run, need, REC

NAMES=('paths','local','both_paths','both_local','geo_paths','geo_local','alpha_paths','alpha_local')
PAIRS={'native':('paths','local'),'common':('both_paths','both_local'),
       'local_appearance':('geo_paths','both_local'),'paths_appearance':('both_paths','geo_local')}


def decide(rows):
    gates={}
    for label,(left,right) in PAIRS.items():
        a,b=rows[left+'_final'],rows[right+'_final']
        if label!='native':
            need(a['count']==b['count'],'different field budget')
        gates[label]=(a['main_capped_mm']<=.98*b['main_capped_mm'] and a['main_fail']<=b['main_fail'] and
                      a['x4f_capped_mm']<=b['x4f_capped_mm'] and a['half_answered']>=.99*b['half_answered'])
    return dict(split='development',cases=rows,gates=gates,passed=all(gates.values()))


if __name__=='__main__':
    data={m+'_'+p:(m+'/adaptive',p) for m in NAMES for p in ('init','mid','final')}
    run('E066',data,('e6e192d7','01a81b55','50c3cd74'),decide,[REC/'E066/starts.json'])
