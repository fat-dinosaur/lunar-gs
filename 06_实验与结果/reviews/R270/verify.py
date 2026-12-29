"""Check R270 public digests, signed-depth bounds and count identities without imagery."""
from pathlib import Path
from hashlib import sha256
import csv
import itertools
import json
import math

HERE = Path(__file__).resolve().parent


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    with (HERE/(name+'.csv')).open(encoding='utf8') as stream:
        return [{k: int(v) if v.isdecimal() else v for k, v in r.items()}
                for r in csv.DictReader(stream)]


def main():
    pose = HERE.parents[1]/'records'/'E042'/'poses.json'
    lock = json.loads((HERE/'lock.json').read_text(encoding='utf8'))
    archived = json.loads((HERE.parent/'R267'/'freeze.json').read_text(encoding='utf8'))
    for name, key in lock['sha256'].items():
        if name.endswith('.npz'):
            if name != 'B_30_seed.npz':
                verify(key == archived['files'][name], name)
            continue
        path = {'poses.json': pose, 'camera.py': HERE.parent/'R264'/'camera.py'}.get(name, HERE/name)
        verify(sha256(path.read_bytes()).hexdigest() == key, name)
    tr = json.loads(pose.read_text(encoding='utf8'))['B']['30']['transform']
    f, b = lock['fx_px'], lock['baseline_m']
    # E042 optical centre rounded to 1e-6 px. Third column of R is the A axis in B.
    depths = []
    for u, v, d in itertools.product([430, 683], [307, 562], [275.25, 311.5625]):
        xyz = [(u-966.209648)*b/d, (v-600.082390)*b/d, f*b/d]
        depths.append(sum((xyz[i]-tr[i][3])*tr[i][2] for i in range(3)))
    verify(max(depths) < 0 and all(math.isclose(fn(depths), reported, abs_tol=1.e-10)
                                 for fn, reported in zip([min, max], lock['corner_z_m'])), 'corners')
    cov = {(r['test'], r['group']): r for r in read('coverage')}
    verify(cov['A_270', 'high']['n'] == 1983 and cov['A_270', 'high']['front'] == 0, 'z')
    for r in cov.values():
        verify(r['both_valid'] <= r['stereo'] <= r['left'] <= r['front'] <= r['n'], r)
        verify(r['both_valid'] <= r['left_valid'] <= r['left'], r)
    for r in read('matches')+read('photo'):
        verify(r['valid'] == cov[r['test'], r['group']]['both_valid'], r)
        if 'measured' in r:
            verify(r['farther']+r['agree']+r['nearer'] == r['measured'] <= r['valid'], r)
        else:
            verify(r['beats_both'] <= r['offset_n'] <= r['texture'] <= r['valid'], r)
            verify(r['far32']+r['near32'] <= r['paired'] <= r['texture'], r)
    search = {}
    for r in read('search'):
        losses = r['alt_farther_wins']+r['alt_nearer_wins']
        verify(r['wins']+r['ties']+losses == r['compared'] <= r['n'], r)
        verify(r['wins_both'] <= r['wins'] and r['loses_both'] <= losses, r)
        if r['gap_px'] == 32:
            search[r['direction'], r['group']] = r['wins']
    for r in read('cross'):
        verify(r['orig_both']+r['proposal_both']+r['split']+r['tie'] == r['paired'] <= r['n'], r)
        a, b = [search[direction, r['group']] for direction in ('LR', 'RL')]
        verify(a+b-r['n'] <= r['joint32_wins'] <= min(a, b), r)
    print('R270 public checks passed')


if __name__ == '__main__':
    main()
