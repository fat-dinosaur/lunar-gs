"""Replay six development rows from public POLAR statistics. Standard library only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / '06_实验与结果/records/E042'
PROTOCOL = ROOT / '06_实验与结果/protocols/E042.json'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    protocol = load(PROTOCOL)
    entries = load(ROOT / '04_月球数据/polar/slice.json')
    members = [x['member'] for x in entries]
    if (protocol['id'] != 'E042' or protocol['kind'] != 'observation'
            or protocol['roles'] != {'development': members}
            or len(set(members)) != 16 or protocol['split'] != 'development'):
        raise ValueError('Invalid source roster')
    predictions, poses, scores, checks = (load(SOURCE / name) for name in
        ('predictions.json', 'poses.json', 'scores.json', 'checks.json'))
    tables = []
    for site in 'ABC':
        item = scores[site]
        expected = next(x['sha256'] for x in entries if x['name'] == site + '.xyz')
        if item['scan_sha256'] != expected:
            raise ValueError(site)
        for sun in (30, 270):
            key = f'{site}_{sun}'
            v = item['views'][key]
            photo, s, flat = v['photometry'], v['sgbm'], v['constant_disparity']
            feat = predictions['views'][key]['feature_check']
            tail = checks['tails'][key]
            n, q = v['predicted_in_q'], item['q']
            if (not 0 < n <= q <= item['roi_left'] <= item['roi']
                    or {s['n'], flat['n'], tail['all']['n']} != {n}
                    or n/q != v['coverage']
                    or v['both_lights']['n'] > n):
                raise ValueError(f'Invalid denominators in {key}')
            low, center, high = photo['median_zncc_minus8_zero_plus8']
            passed = (item['in_both_fraction'] >= .7 and item['closure_n'] > 0
                      and item['closure_max_px'] <= .05 and q >= 10000
                      and photo['n'] >= 500 and center > max(low, high)
                      and n/q >= .5 and s['median_abs_disparity_px'] <= 2)
            if v['pass'] != passed:
                raise ValueError(f'Gate mismatch in {key}')
            tables.append(dict(
                id=key, site=site, sun_deg=sun, roi=item['roi'], reference=q, predicted=n,
                coverage=v['coverage'], median_abs_vertical_px=feat['median_abs_dy_px'],
                patches=photo['n'], zncc_minus8=low, zncc_center=center, zncc_plus8=high,
                median_abs_disparity_px=s['median_abs_disparity_px'], bias_mm=s['bias_mm'],
                mae_mm=s['mae_mm'], rmse_mm=s['rmse_mm'], median_abs_mm=s['median_abs_mm'],
                p95_abs_mm=s['p95_abs_mm'], constant_mae_mm=flat['mae_mm'],
                constant_rmse_mm=flat['rmse_mm'], common_n=v['both_lights']['n'],
                common_mae_mm=v['both_lights']['mae_mm'], above_1m=tail['gross']['n'],
                above_1m_share=tail['gross']['fraction_total_abs_error'], gate=int(passed)))
        if tables[-2]['common_n'] != tables[-1]['common_n']:
            raise ValueError('Inconsistent shared support')
    ranges = {k: [min(r[k] for r in tables), max(r[k] for r in tables)]
              for k in ('median_abs_disparity_px', 'coverage', 'median_abs_mm', 'mae_mm')}
    summary = dict(id='E042', kind='observation', split='development',
                   source='NASA Ames POLAR Terrain 11', physical_terrains=1,
                   stations=3, lights_per_station=2, pairs=len(tables),
                   engineering_gate_passed=sum(r['gate'] for r in tables), ranges=ranges,
                   mae_below_constant=sum(r['mae_mm'] < r['constant_mae_mm'] for r in tables),
                   rmse_below_constant=sum(r['rmse_mm'] < r['constant_rmse_mm'] for r in tables),
                   posthoc_separation_m={s: poses[s]['pooled']['distance_m'] for s in 'BC'})
    return tables, summary


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2,
                               sort_keys=True) + '\n', encoding='utf8', newline='\n')


def write_tables(out):
    rows, summary = build()
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'trials.csv').open('w', encoding='utf8', newline='') as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v, '.12g') if isinstance(v, float) else v for k, v in row.items()})
    write_json(out / 'summary.json', summary)


def manifest(out):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, encoding='utf8').strip()

    files = [*PROTOCOL.parent.glob('E042*'), *Path(__file__).resolve().parent.glob('*.py'),
             ROOT / '04_月球数据/polar/slice.json',
             *(SOURCE / (name + '.json') for name in ('predictions', 'poses', 'scores', 'checks'))]
    inputs = {f.relative_to(ROOT).as_posix(): signature(f) for f in sorted(files)}
    if git('status', '--porcelain', '--', *inputs):
        raise ValueError('Commit source files first')
    for path, sha in inputs.items():
        git_bytes = subprocess.check_output(['git', 'show', 'HEAD:' + path], cwd=ROOT)
        if hashlib.sha256(git_bytes).hexdigest() != sha:
            raise ValueError(f'Input differs from committed bytes: {path}')
    write_json(out / 'manifest.json', dict(
        schema=1, id='E042', kind='observation', rows=len(build()[0]), inputs=inputs,
        dirty_inputs=False, revision=git('rev-parse', 'HEAD'),
        outputs={n: signature(out / n) for n in ('summary.json', 'trials.csv')},
        run=dict(split='development', source='POLAR Terrain 11', table_replay='public statistics'),
        environment=dict(python=platform.python_version(), os=platform.system())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--manifest', action='store_true', help='Require clean committed inputs')
    args = parser.parse_args()
    write_tables(args.out)
    if args.manifest:
        manifest(args.out)
