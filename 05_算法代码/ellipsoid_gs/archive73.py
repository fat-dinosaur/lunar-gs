"""E073 重锁与两个对照，沿用 R333 判据及 E071 的逐行检查。"""
import io
import sys
from pathlib import Path
from archive_adapter import run, REC, need, load, save, sha, CHALLENGE, HERE

ARMS = ('zer', 'filter', 'global')
STAGES = ('init', 'mid', 'final')
TABLE = {k+'_'+p: (k+'/adaptive', p) for k in ARMS for p in STAGES}
HOME = REC/'E073'


def decide(rows):
    starts = load(HOME/'starts.json')
    for key, a in rows.items():
        n = a['main_n']
        need((n, a['fine_n'], a['x4f_n']) == (75660, 50703, 47778), key)
        answered = n-a['main_missing']
        wrong = a['main_fail']-a['main_missing']
        need(0 <= wrong <= answered, 'bad answered count')
        a.update(answered=answered, gt1_answered=wrong, fail_rate=a['main_fail']/n,
                 gt1_answered_rate=wrong/answered if answered else None)
    for name in ARMS:
        need(rows[name+'_init']['count'] == starts['rows'][name], 'initial roots')
    i, z, f, g = (rows[k] for k in ('zer_init','zer_final','filter_final','global_final'))
    delta_f = f['fine_capped_mm'] - z['fine_capped_mm']
    delta_g = g['main_fail'] - z['main_fail']
    gates = dict(roots=10000 <= i['count'] <= 18000, unique=starts['duplicates']['zer'] == 0,
                 init_answered=i['answered'] > 0 and 50*i['gt1_answered'] <= i['answered'],
                 fine=z['fine_capped_mm'] <= 65, x4=z['x4f_capped_mm'] <= 18,
                 failures=z['main_fail'] <= 3500,
                 complete=z['main_complete_mae_mm'] is not None and z['main_complete_mae_mm'] <= 220,
                 vs_filter=delta_f >= 40, vs_global=delta_g >= 1500)
    return dict(split='development', cases=rows, gates=gates, forecast=all(gates.values()),
                filter_minus_zer_fine_mm=delta_f, global_minus_zer_fail=delta_g)


def score(polar, root, target):
    """从获准照片还原原始双目初值，只给 R333 通过全包指纹的数据。"""
    import cv2
    import numpy as np
    sys.path[:0] = [str(CHALLENGE), str(HERE.parent/'terrain_splat/src')]
    import score333 as evaluator
    from terrain_splat.dual import stereo
    need(not target.exists(), 'new scores only')
    need(sha(root/'predictions.json') == sha(HOME/'predictions.json'), 'not sealed')
    lock = load(HOME/'predictions.json')
    need(lock['starts'] == sha(HOME/'starts.json'), 'wrong starts')
    need(all(sha(root/k) == v for k, v in lock['files'].items()), 'altered field')
    paths = {k: root/s/(p+'_view.npz') for k,(s,p) in TABLE.items()}
    digests = {k: lock['files'][v.relative_to(root).as_posix()] for k,v in paths.items()}
    photo = polar/'run/inputs/A_30.npz'
    x = evaluator.fields(photo, evaluator.INPUT, ('left','right','valid_left','valid_right','K','baseline_m'))
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    d = stereo(x['left'], x['right'], x['valid_left'], x['valid_right'])
    buf = io.BytesIO()
    np.savez(buf, disparity_px=d, depth_m=x['K'][0,0]*float(x['baseline_m'])/d)

    class Rebuilt:
        def read_bytes(self):
            return buf.getvalue()

    class Restricted:
        def __truediv__(self, key):
            return {'run/inputs/A_30.npz': photo, 'run/predictions/A_30.npz': Rebuilt(),
                    'eval/A.npz': polar/'eval/A.npz'}[key]

    # batch 原样核对三份输入，包括内存中重算的 SGBM 全文件 SHA-256。
    save(target, evaluator.batch(Restricted(), paths, digests))


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == 'score':
        score(*map(Path,sys.argv[2:]))
    else:
        run('E073', TABLE, ('25c13f15', '37133635', 'baaa94cd'), decide, [HOME/'starts.json'])
