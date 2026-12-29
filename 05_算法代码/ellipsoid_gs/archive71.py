"""E071: what part of the path benefit needs a volumetric matching kernel?"""
from archive_adapter import run, need, REC

NAMES=('solid_paths','sheet_paths','solid_local','sheet_local','same_solid_paths','same_sheet_paths','same_solid_local','same_sheet_local','full','hard')


def decide(rows):
    gates={}
    improvement={}
    for group,prefix in [('native',''),('matched','same_')]:
        for k in ('solid','sheet'):
            left=prefix+k+'_paths_final'
            right=prefix+k+'_local_final'
            a,b=rows[left],rows[right]
            if prefix:
                need(a['count']==b['count']==rows['same_solid_local_final']['count'],'field budget')
            tag=group+'_'+k
            gates[tag]=(a['main_capped_mm']<=.98*b['main_capped_mm'] and a['main_fail']<=b['main_fail'] and
                        a['x4f_capped_mm']<=b['x4f_capped_mm'] and a['half_answered']>=.99*b['half_answered'])
            improvement[tag]=b['main_capped_mm']-a['main_capped_mm']
    f,h=rows['full_final'],rows['hard_final']
    forecast=f['main_fail']<9500 and f['fine_capped_mm']<150
    extra=(f['main_capped_mm']<h['main_capped_mm'] and f['main_fail']<=h['main_fail'] and
           f['fine_capped_mm']<=h['fine_capped_mm'])
    return dict(split='development',cases=rows,gates=gates,improvement_mm=improvement,
                delta_mm=improvement['matched_solid']-improvement['matched_sheet'],
                necessity_counterexample=gates['matched_sheet'],forecast=forecast,tier2=extra)


if __name__=='__main__':
    data={m+'_'+p:(m+'/adaptive',p) for m in NAMES for p in ('init','mid','final')}
    run('E071',data,('cdedf034','7c691514','dca24491'),decide,[REC/'E071/starts.json'])
