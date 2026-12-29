"""Registration 18db86db. All gates use the terminal stage only."""
from archive_adapter import run


def decide(rows):
    r=rows['C']
    check={}
    for key in ('A','D'):
        t=rows[key]
        check[key]=(r['fine_capped_mm']<=.95*t['fine_capped_mm'] and
                    r['x4f_capped_mm']<=.95*t['x4f_capped_mm'] and
                    r['main_fail']<=t['main_fail'] and
                    r['half_answered']>=.99*t['half_answered'])
    strict={k:(rows[k]['fine_capped_mm']<=14.5 and rows[k]['x4f_capped_mm']<=5.2 and
               rows[k]['main_fail']<=5800) for k in ARMS}
    return dict(split='development',cases=rows,gates=check,passed=all(check.values()),
                joint=strict,any_joint=any(strict.values()))


ARMS=('F','A','M','D','C','T','P','CP')
if __name__=='__main__':
    data={m+s:(m,p) for m in ARMS for p,s in [('mid','60'),('final','')]}
    run('E064',data,('18db86db','b25237a4','12c336e8'),decide)
