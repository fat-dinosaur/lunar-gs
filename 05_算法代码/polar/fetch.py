"""Fetch the fixed NASA POLAR subset by byte range. No whole-archive fallback."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib

import requests

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / '04_月球数据/polar/slice.json'
BASE = 'https://ti.arc.nasa.gov/dataset/IRG_PolarDB/PolarDB_download/'
URL = BASE + 'Terrain11_FreshCrater.zip'
TOTAL = 927427278


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def get_member(session, entry, out):
    path = out / entry['name']
    if path.exists():
        if digest(path) != entry['sha256']:
            raise ValueError(f'Existing file differs: {path}')
        return
    start = entry['start']
    end = start + entry['compressed'] - 1
    span = f'{start}-{end}'
    headers = {'Range': f'bytes={span}', 'Accept-Encoding': 'identity'}
    with session.get(URL, headers=headers, stream=True, timeout=(15, 120)) as response:
        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {span}/{TOTAL}':
            raise ValueError(f'Unexpected range {response.status_code} for {path.name}')
        chunk = response.content
    if len(chunk) != entry['compressed']:
        raise ValueError(f'Incomplete download of {path.name}')
    data = zlib.decompress(chunk, -15)
    if len(data) != entry['size'] or f'{zlib.crc32(data):08x}' != entry['crc32']:
        raise ValueError(f'ZIP metadata mismatch for {path.name}')
    sha = hashlib.sha256(data).hexdigest()
    if sha != entry.get('sha256', sha):
        raise ValueError(f'Digest mismatch for {path.name}')
    path.write_bytes(data)
    print(path.name, sha, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=('images', 'scans'))
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with requests.Session() as session:
        for entry in json.loads(INDEX.read_text(encoding='utf8')):
            if entry['name'].endswith('.xyz') == (args.role == 'scans'):
                get_member(session, entry, args.out)


if __name__ == '__main__':
    main()
