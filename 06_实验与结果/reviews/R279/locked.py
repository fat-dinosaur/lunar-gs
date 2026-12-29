"""R279 离线身份核查。先完整核实预测，再由调用者开启旧扫描。"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = ROOT / '06_实验与结果' / 'records'
TMP = ROOT / 'local' / 'r279'
LAB = ROOT.parent / 'dec29-lab' / 'local'
POL = ROOT.parent / 'dec29-polar' / 'local' / 'polar'
INI = ROOT.parent / 'dec29-real-init' / 'local' / 'polar_init' / 'run' / 'predictions'
RUN = LAB / 'e57' / 'run'
PAIRS = ('A_30', 'A_270', 'B_30', 'B_270')
STARTS = tuple(range(80, 1041, 192))
LOCKS = {
    'E042': '9f772fe01dcba22b5c5acb1c9a2229905c0a6177a1e7101d817e24ec07b7df0a',
    'E044': '61550e23fc28d2f041b25bf163895507079fd8f7cd8c93af5b8bbdce973e7350',
    'E049': 'ec6bb243e41a6ee0e411427fba47f306f3708c1891e9b525d8d9db2936edd71e',
    'E056': 'e1c66fce35c17baa3f8ed59a63315c672d4e7db1782f7424c20042a5ec6b359a',
    'E057': 'b58294f0ae42729e678c618f8d50b0b960f1f8dc932a7e72b8dd284df83f3ef9',
}


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked(path, expected):
    require(digest(path) == expected, f'bad SHA-256 {path.name}')


def load(path):
    def unique(items):
        require(len(dict(items)) == len(items), 'duplicate JSON key')
        return dict(items)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2,
                               sort_keys=True) + '\n', encoding='utf8', newline='\n')


def gate():
    db = {}
    for key, sha in LOCKS.items():
        file = REC / key / 'predictions.json'
        checked(file, sha)
        db[key] = load(file)
    checked(RUN / 'predictions.json', LOCKS['E057'])
    cur = db['E057']
    cfg = cur['settings']
    require(load(RUN / 'settings.json') == cfg, 'settings')
    require(cfg['keys'] == list(PAIRS) and cfg['pools'] == ['T', 'P'], 'roles')
    require(cfg['fields'] == ['D', 'F', 'V', 'I', 'X', 'C_m2'], 'fields')
    for f in ('E042/poses.json', 'E044/predictions.json', 'E056/predictions.json'):
        checked(REC / f, cfg['code']['06_实验与结果/records/' + f])
    blocks = cur['blocks']
    require(set(blocks) == {f'{k}_{y}' for k in PAIRS for y in STARTS}, 'blocks')
    for pair in PAIRS:
        station, lamp = pair.split('_')
        other = ('B' if station == 'A' else 'A') + '_' + lamp
        opposite = '270' if lamp == '30' else '30'
        view = db['E042']['views'][pair]
        photo = db['E044']['views'][pair]
        require(view['input_sha256'] == photo['input_sha256'], 'image')
        require(view['prediction_sha256'] == photo['sgbm_sha256'], 'S')
        checked(POL / 'run' / 'inputs' / (pair + '.npz'), view['input_sha256'])
        checked(POL / 'run' / 'predictions' / (pair + '.npz'), view['prediction_sha256'])
        checked(INI / (pair + '.npz'), photo['prediction_sha256'])
        for start in STARTS:
            name = f'{pair}_{start}'
            row = blocks[name]
            require(load(RUN / (name + '.json')) == row, name + ' receipt')
            require((row['key'], row['partner'], row['pose_B'], row['top']) ==
                    (pair, other, opposite, start), name + ' roles')
            checked(RUN / (name + '.npz'), row['sha256'])
            prev = db['E056']['blocks'][name]
            require(row['n'] == prev['n'], name + ' support')
            # E056 只验封包散列，后续解码仅取 T。
            checked(LAB / 'e56' / 'run' / (name + '.npz'), prev['output'])
            for init in ('photo', 'sgbm'):
                key = f'{pair}_{init}_{start}'
                checked(LAB / 'e49' / 'run' / key / 'init.npz',
                        db['E049']['blocks'][key]['files']['init.npz'])
    return cur


if __name__ == '__main__':
    print('locked', len(gate()['blocks']), LOCKS['E057'])
