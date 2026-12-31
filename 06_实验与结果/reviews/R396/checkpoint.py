"""核对失败断点及已有轻量日志。只读盘点，不加载 NPZ、不重渲、不续跑。"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUBLIC = HERE.parents[1]/'records/E079/candidates.json'


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(ok):
    if not ok:
        raise ValueError('checkpoint mismatch')


def inspect(out):
    sel, failure = read(HERE/'selection.json'), read(HERE/'failure.json')
    need(failure['training_allowed'] is False and failure['stage']=='audit')
    need(failure['frames'][1]==['birth79.py', 139])
    need(failure['selection']==sha(HERE/'selection.json'))
    need(all(sha(ROOT/k)==v for k,v in sel['config']['code'].items()))
    inventory = {p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
    need(inventory==dict(failure['files'], **{'failure.json':sha(HERE/'failure.json')}))
    need(inventory['selection.json']==failure['selection'] and 'candidates.json' not in inventory)
    need(all(inventory[k]==v for k,v in sel['files'].items()))
    methods = sel['config']['methods']
    extras = set(failure['files'])-set(sel['files'])
    need(extras == {'selection.json'} | {m+'/'+s for m in methods[:3]
                                        for s in ('counterfactual.json','cpu.npz')})
    need(methods[3]=='joint')
    info = read(out/'anchors.json')
    n = len(info['cells'])
    stats = {}
    for m in methods:
        rows = read(out/m/'trace.json')
        need(len(rows)==(0 if m=='keep' else n))
        stats[m] = dict(Counter(r['reason'] for r in rows))
    act = read(out/'guard'/'counterfactual.json')
    need(len(act['near'])==stats['guard']['birth'])
    need(sum(info['events_by_eye'])==info['events'])
    need(sum(t['events'] for t in info['tiles'])==info['accounting']['written'])
    need(max(t['events'] for t in info['tiles'])==info['accounting']['max_resident'])
    need(sorted(j for t in info['tiles'] for j in t['anchors'])==list(range(n)))
    return dict(id='E079',schema='E079.failure.v1',status='aborted_during_audit',
                protocol='cd6043b9',implementation='fe1b7cdf',precheck='d5c6fbc1',
                selection_commit='fe750e55',selection=failure['selection'],
                failure_sha256=sha(HERE/'failure.json'),selection_files=len(sel['files']),
                checkpoint_files=len(inventory),candidate_lock_created=False,
                training_allowed=False,allow_after_native_check=False,roles={},
                failed_arm='joint',stage='audit',error='ValueError: sparse insertion',
                failed_check='array_equal(fast, prediction) AND max_abs_error <= 1e-7',
                sparse_equal=None,max_abs_error=None,completed_view_files=methods[:3],
                not_reached=methods[4:],partial_decisions=stats,
                events=info['events'],events_by_eye=info['events_by_eye'],batches=len(info['tiles']),
                accounting=info['accounting'],anchors=n,raw=sum(info['raw']),legal=sum(info['legal']),
                old_trials=sum(x['choices'] for x in info['retint']),
                old_status=dict(Counter(x['reason'] for x in info['retint'])),
                guard_no_near=sum(not v for v in act['near']),
                guard_retint_wins=sum(v['explains'] for v in act['retint']),
                selection_resource=sel['resource'],charged_seconds=failure['elapsed_s'],
                peak_bytes=max(failure['peak_bytes'],sel['resource']['peak_bytes']))


if __name__ == '__main__':
    receipt = inspect(Path(sys.argv[1]))
    need(receipt==read(PUBLIC))
    print('checked failure inventory', receipt['checkpoint_files'], 'training blocked')
