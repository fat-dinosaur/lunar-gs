"""Check public R264 tables and recompute predeclared gate without photographs."""
import csv
import hashlib
import itertools
from pathlib import Path
import sys

EXPECTED = {
    'epipolar.csv': '0a38e79c01a5e68f6c83a7cff814bae5ee2c714f1eada8e5856659ce6f4fbb6d',
    'reprojection.csv': '8351081507827efb263ac65911e35a35c74a162c5624f3f7de07c41d7c4c6bf8',
    'stereo.csv': 'ff04e2a7d8405d7fe449e8d65dc036dc92ba527fbd0dcec355e78a3b4a8c3476',
}


def rows(path, filename, keys, expected):
    f = path / filename
    if hashlib.sha256(f.read_bytes()).hexdigest() != EXPECTED[filename]:
        raise ValueError('Digest mismatch for ' + filename)
    with f.open(encoding='utf8') as src:
        table = list(csv.DictReader(src))
    out = {tuple(row[key] for key in keys): row for row in table}
    if len(out) != expected or len(out) != len(table):
        raise ValueError('Missing or duplicate condition')
    for row in table:
        if not 0 <= int(row['within']) <= int(row['n']) - int(row['invalid']):
            raise ValueError(row)
    return out


def enough(row):
    return int(row['n']) >= 30 and 2 * int(row['within']) >= int(row['n'])


def verify(path):
    base = ['branch', 'lamp', 'model']
    epi = rows(path, 'epipolar.csv', base + ['pair', 'eye'], 96)
    repro = rows(path, 'reprojection.csv', base + ['direction', 'depth'], 240)
    rows(path, 'stereo.csv', ['view'], 6)
    for (branch, lamp, model, direction, method), row in repro.items():
        pair = ''.join(sorted(direction))
        e = epi[branch, lamp, model, pair, 'L']
        if (int(row['missing']) + int(row['n']) != int(e['n']) or row['matches'] != e['n']
                or row['behind'] != row['invalid']
                or row['n'] != repro[branch, lamp, 'other', direction, method]['n']):
            raise ValueError(row)
    for (branch, lamp, model, pair, eye), row in epi.items():
        ctrl = epi[branch, lamp, 'other', pair, eye]
        fields = ['n', 'grid_src', 'grid_dst', 'outside_src', 'outside_dst']
        if eye == 'L' and model == 'scale80':
            fields.extend(['median_px', 'p90_px', 'within'])
        if any(row[k] != ctrl[k] for k in fields):
            raise ValueError(row)
    for pair, lamp in itertools.product(('AB', 'AC', 'BC'), ('30', '270')):
        eye = epi['raw', lamp, 'other', pair, 'R']
        r = [repro['raw', lamp, 'other', d, 'sgbm'] for d in (pair, pair[::-1])]
        passed = (min(int(eye['grid_src']), int(eye['grid_dst'])) >= 6
                  and all(map(enough, [eye] + r)))
        print(pair, lamp, 'pass' if passed else 'fail',
              *(f"{row['within']}/{row['n']}" for row in [eye] + r))


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
