"""在当前 py312 内依次启动隔离的 CPU 子进程。只重放同一个人工清单。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(HERE/script), *map(str, args)],
                   cwd=HERE, check=True)


def same(tmp, *files):
    for filename in files:
        if (tmp/filename).read_bytes() != (HERE/filename).read_bytes():
            raise ValueError(f"replay differs: {filename}")


def replay(folder, extra):
    data, archive = folder/'artifacts', folder/'archive'
    run('test386.py')
    run('blind/make.py', data)
    run('predict.py', data/'inputs', archive)
    same(folder, 'archive/predictions.json')
    run('audit.py', data, archive, folder/'results')
    same(folder, 'results/trials.csv', 'results/decisions.csv', 'results/summary.json')
    if extra:
        run('contrast.py', 'predict', data, folder/'post')
        same(folder, 'post/seals.json', 'post/pair.json')
        run('contrast.py', 'score', data, folder/'post', folder/'comparison')
        same(folder, 'comparison/controls.csv', 'comparison/ablation.json', 'comparison/boundary.json')
    print('R386 lock and numerical tables identical', 'with post-hoc controls' if extra else '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--post', action='store_true')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or os.environ.get('CONDA_DEFAULT_ENV') != 'py312':
        raise SystemExit('conda py312 required')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    with tempfile.TemporaryDirectory(dir=HERE) as directory:
        replay(Path(directory), args.post)
