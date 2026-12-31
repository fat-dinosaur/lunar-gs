"""从已提交的 E075 总锁演算全图分母和资源分账。不读取任何原始输入。"""
import csv
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOCK = HERE.parents[1]/'records/E075/predictions.json'


def tables(data):
    cfg,counts,report = data['config'],data['counts'],data['contrasts']
    total = cfg['shape'][0]*cfg['shape'][1]
    expected = set(k for k,v in cfg['arms'].items() if v['slope'] not in data['disabled'])
    assert set(counts)==expected
    assert data['prediction_one']['n']==report['trained__flip']['usable']['n']
    first = report['trained__flip']['usable']
    assert data['prediction_one']['swap']==first['swap']
    assert data['prediction_one']['pass_one']==(100*first['swap']>=first['n'])
    rows = []
    for name in sorted(counts,key=lambda k:(cfg['arms'][k]['policy']!='strict',k)):
        c = counts[name]
        assert c['total']==total==sum(c['reasons'].values())==c['answered']+c['missing']
        assert c['slots']==counts['trained']['slots'] and c['samples']==196*sum(c['slots'])
        assert c['answered']==sum(c['winners'])+sum(c['fallback'].values()) and c['lost']==0
        assert c['active']+c['zeroed']==total
        assert c['reasons']['accepted']==sum(c['winners'])
        rows.append(dict(arm=name,**cfg['arms'][name],answered=c['answered'],missing=c['missing'],
                         wins=sum(c['winners']),refined=c['refined'],fallback0=c['fallback']['0'],
                         fallback1=c['fallback']['1'],fallback4=c['fallback']['4'],
                         input_valid=c['input_valid'],active=c['active'],zeroed=c['zeroed'],
                         eligible=c['eligible'],competes=c['competes'],penalized=c['penalized']['proposed'],
                         entered=c['entered']['proposed'],left=c['left']['proposed'],
                         entered_win=c['entered']['winner'],left_win=c['left']['winner'],
                         tap_slots=c['tap_slots'],sample_pairs=c['samples'],
                         seconds=data['seconds']['match_'+name]))
    pairs = []
    for key,p in report.items():
        core = p['usable']
        assert p['full']['n']==total and core['n']==first['n']
        for layer in ('finite','active'):
            for k in core:
                assert sum(x[k] for x in p[layer].values())==core[k]
        assert core['n']==sum(core[k] for k in ('support_gained','support_lost','both_answer','both_missing'))
        assert core['distinct']+core['coincident']==core['swap']
        assert core['gt1']<=core['gt01']<=core['moved']<=core['both_answer']
        pairs.append(dict(pair=key,**core))
    costs = data['seconds']
    totals = {}
    for k,v in costs.items():
        tag = ('geometry' if k.startswith(('spectrum','render_','reload_lift_')) else
               'match' if k.startswith('match_') else 'io' if k.startswith('io_') else
               'identity' if k=='identity_inputs' else 'photo' if k in
               ('image','absolute_and_stereo','simple','append_once') else 'changes')
        totals[tag] = totals.get(tag,0.)+v
    totals['other'] = data['elapsed_seconds']-sum(totals.values())
    assert totals['other']>=0.
    return rows,pairs,totals


def main(create=False):
    data = json.loads(LOCK.read_text(encoding='utf8'))
    rows,pairs,costs = tables(data)
    for name,table in [('arms',rows),('changes',pairs)]:
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=table[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)
        path = HERE/(name+'.csv')
        if create:
            with path.open('x',encoding='utf8',newline='\n') as f:
                f.write(buf.getvalue())
        assert path.read_bytes()==buf.getvalue().encode('utf8')
    print(len(rows),len(pairs),{k:round(v,4) for k,v in costs.items()})


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--create']):
        raise SystemExit('rows.py [--create]')
    main(bool(sys.argv[1:]))
