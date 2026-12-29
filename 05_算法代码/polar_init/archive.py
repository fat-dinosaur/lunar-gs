"""Rebuild E044 checks and six development rows from public statistics only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / '06_实验与结果/records/E044'
PROTOCOL = ROOT / '06_实验与结果/protocols/E044.json'
METHODS = ('sgbm', 'edge', 'plane', 'photo')
FIELDS = ('median_abs_disparity_px', 'median_abs_mm', 'mae_mm', 'rmse_mm',
          'bias_mm', 'p95_abs_mm', 'p99_abs_mm', 'gross', 'new_gross',
          'rescued100', 'within20', 'retained20')


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def signature(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2,
                               sort_keys=True) + '\n', encoding='utf8', newline='\n')


def check(s, base):
    n = base['n']
    matrix = s['migration']
    if (s['n'] != n or len(matrix) != 4 or len(s['strata']) != 4
            or any(len(r) != 4 or min(r) < 0 for r in matrix)
            or sum(r[3] for r in matrix) != s['gross']
            or sum(r[3] for r in matrix[:3]) != s['new_gross']
            or s['rescued100'] > base['gross'] - matrix[3][3]
            or s['retained20'] > min(s['within20'], base['within20'])
            or s['shape']['n'] != base['shape']['n']
            or s['shape']['strong'] != base['shape']['strong']):
        raise ValueError('Inconsistent counts')
    for k, (counts, group) in enumerate(zip(matrix, s['strata'])):
        if (sum(counts) != group['n'] or group['n'] != base['strata'][k]['n']
                or group['gross'] != counts[3]):
            raise ValueError('Inconsistent migration')
    for groups in [s['strata']] + [[s['groups'][g], s['groups']['non_' + g]]
                                  for g in ('edge', 'anchor', 'reverse_border')]:
        if any(sum(item[k] for item in groups) != s[k] for k in
               ('n', 'improved', 'unchanged', 'worse', 'gross', 'new_gross',
                'rescued100', 'within20', 'retained20')):
            raise ValueError('Inconsistent partition')
        if (any(a['n'] != a['improved'] + a['unchanged'] + a['worse'] for a in groups)
                or abs(sum(a['n'] * (a['mae_mm'] or 0) for a in groups)/n - s['mae_mm']) > 1e-8):
            raise ValueError('Inconsistent group errors')


def build():
    protocol = load(PROTOCOL)
    original = load(PROTOCOL.with_name('E042.json'))
    keys = [f'{s}_{sun}' for s in 'ABC' for sun in (30, 270)]
    if (protocol['id'] != 'E044' or protocol['kind'] != 'observation'
            or protocol['split'] != 'development' or protocol['series'] != keys
            or list(protocol['roles']) != ['development']
            or protocol['roles'] != original['roles'] or protocol['cluster'] != original['cluster']
            or protocol['scan_role'] != 'scoring only'):
        raise ValueError('Invalid roles')
    inputs = load(SOURCE.parent / 'E042/predictions.json')['views']
    previous = load(SOURCE.parent / 'E042/scores.json')
    forecasts = load(SOURCE / 'predictions.json')['views']
    scores = load(SOURCE / 'scores.json')
    diagnosis = load(SOURCE / 'diagnosis.json')
    if any(set(source) != set(keys) for source in (scores, forecasts, diagnosis)):
        raise ValueError('Incomplete views')
    rows = []
    for key in keys:
        old, frozen = inputs[key], forecasts[key]
        s = scores[key]['methods']
        q = scores[key]['q']
        expected = previous[key[0]]['views'][key]['sgbm']
        base, photo = s['sgbm'], s['photo']
        n = base['n']
        if (old['input_sha256'] != frozen['input_sha256']
                or old['prediction_sha256'] != frozen['sgbm_sha256']
                or old['predicted_roi'] != frozen['predicted_roi']
                or sum(frozen['radii_roi'].values()) != old['predicted_roi']
                or not 0 < n <= q == previous[key[0]]['q']
                or any(base[k] != v for k, v in expected.items())
                or base['unchanged'] != n or s['edge']['groups']['non_edge']['unchanged']
                != base['groups']['non_edge']['n']):
            raise ValueError(f'Invalid E042 baseline for {key}')
        gate = (all(photo[k] < base[k] for k in ('mae_mm', 'rmse_mm', 'gross'))
                and photo['median_abs_mm'] <= base['median_abs_mm'])
        beat = all(photo['mae_mm'] < s[m]['mae_mm'] for m in ('edge', 'plane'))
        row = dict(id=key, reference=q, predicted=n, coverage=n/q,
                   gate=int(gate), beats_both_mae=int(beat))
        groups = diagnosis[key]['groups']
        radii = diagnosis[key]['radii']
        if (sum(v['n'] for v in groups.values()) != n or sum(v['n'] for v in radii.values()) != n
                or groups['new']['n'] != photo['new_gross']
                or sum(v['new'] for v in radii.values()) != photo['new_gross']
                or groups['remain']['n'] + groups['exit']['n'] != base['gross']
                or groups['remain']['n'] + groups['new']['n'] != photo['gross']
                or any(not 0 <= g['usable'] <= g['sampled'] <= g['n'] for g in groups.values())):
            raise ValueError('Inconsistent post-hoc diagnosis')
        for m in METHODS:
            check(s[m], base)
            row.update({m + '_' + k: s[m][k] for k in FIELDS})
            row.update({m + '_shape_' + k: v for k, v in s[m]['shape'].items()})
        rows.append(row)
    means = {k: statistics.fmean(row[k] for row in rows)
             for k in rows[0] if k not in ('id', 'gate', 'beats_both_mae')}
    summary = dict(id='E044', kind='observation', split='development', physical_terrains=1,
                   source=protocol['cluster'], pairs=len(rows), equal_pair_means=means,
                   engineering_gate_passed=sum(row['gate'] for row in rows),
                   beats_both_mae=sum(row['beats_both_mae'] for row in rows))
    return rows, summary


def write_tables(out):
    rows, summary = build()
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'trials.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, '.12g') if isinstance(v, float) else v
                             for k, v in row.items()})
    write_json(out / 'summary.json', summary)


def manifest(out):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT)

    files = [*PROTOCOL.parent.glob('E044*'), PROTOCOL.with_name('E042.json'),
             *Path(__file__).resolve().parent.glob('*.py'),
             *(ROOT / '05_算法代码/polar' / (f + '.py') for f in ('stereo', 'geometry', 'fetch')),
             SOURCE / 'diagnosis.json',
             *(SOURCE.parent / exp / (n + '.json') for exp in ('E042', 'E044')
               for n in ('predictions', 'scores'))]
    inputs = {p.relative_to(ROOT).as_posix(): signature(p) for p in sorted(files)}
    if git('status', '--porcelain', '--', *inputs):
        raise ValueError('Commit source files first')
    for path, sig in inputs.items():
        if hashlib.sha256(git('show', 'HEAD:' + path)).hexdigest() != sig:
            raise ValueError(path)
    write_json(out / 'manifest.json', dict(
        schema=1, id='E044', kind='observation', rows=len(build()[0]), inputs=inputs,
        dirty_inputs=False, revision=git('rev-parse', 'HEAD').decode().strip(),
        outputs={n: signature(out / n) for n in ('summary.json', 'trials.csv')},
        run=dict(split='development', source='POLAR Terrain 11', table_replay='public statistics'),
        environment=dict(python=platform.python_version(), os=platform.system())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--manifest', action='store_true')
    args = parser.parse_args()
    write_tables(args.out)
    if args.manifest:
        manifest(args.out)
