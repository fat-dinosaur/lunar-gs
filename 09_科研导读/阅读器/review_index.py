"""Regenerate the reading index from archived headings without running research code."""
from collections import defaultdict
from pathlib import Path
import argparse
import re
import os

BOOK = Path(__file__).resolve().parent.parent
ROOT = BOOK.parent
REVIEWS = ROOT / '06_实验与结果' / 'reviews'
EXCEPTIONS = {
    'R088': ('PLAN.md', '登记与同目录分篇'),
    'R099': ('REVIEW.md', '交叉审查'),
    'R102': ('FINITE.md', '分篇，旁有其他证明'),
    'R127': ('PLAN.md', '登记'),
    'R132': ('PLAN.md', '登记'),
    'R178': ('PLAN.md', '登记'),
    'R187': ('SKETCH.md', '未完成草稿'),
}
DOMAINS = {'01': '基础', '02': '高斯与成像', '03': '先例与论证',
           '04': '数据与相机', '05': '算法', '06': '图解'}


def relative(path):
    return os.path.relpath(path, BOOK).replace(os.sep, '/')


def heading(path):
    with path.open(encoding='utf-8-sig') as f:
        return f.readline().strip()


def make_index():
    parts = defaultdict(list)
    for folder in sorted(REVIEWS.iterdir()):
        if folder.is_dir() and re.fullmatch('R[0-9]{3}(_comparison)?', folder.name):
            name, text = EXCEPTIONS.get(folder.name, ('README.md', '专题原文'))
            path = folder / name
            code = folder.name[:4]
            if folder.name.endswith('_comparison'):
                text = '封存后核对'
            parts[code].append((path, text))
    for area in sorted(ROOT.glob('0[1-6]_*')):
        for path in sorted(area.rglob('README.md')):
            if REVIEWS in path.parents or not path.is_file():
                continue
            match = re.match(r'^#\s+(R\d{3})\b', heading(path))
            if match:
                parts[match[1]].append((path, DOMAINS[area.name[:2]]))
    expected = {f'R{i:03}' for i in range(1, 231)}
    pairs = {'R003', 'R008', 'R119', 'R137', 'R193'}
    if set(parts) != expected or any(len(v) != 1 + (k in pairs) for k, v in parts.items()):
        raise ValueError('请先复核新增或缺失的专题，再更新讲义。' + str(sorted(expected ^ set(parts))))
    out = [
        '# 按编号查专题记录',
        '',
        '从 R001 到 R230，按编号排列。**这里收的是入口，编号不代表论文、独立成果数或完成时间。** 有些只登记了打算做的事，有些已被后来的反例限制。先读同页的假设、证据状态和更正。五个编号另有复核、查新或图解入口，都放在各自同一行。',
        '',
        '只想试一次，可以从 [R230](../06_实验与结果/reviews/R230/README.md) 反查最近的拒判。'
        '想按经过来读，回到[年表](科研年表.md)，要找实验则查[工作索引](证据索引.md)。'
        '阅读器可以直接搜编号和标题，普通文档用 Ctrl+F。'
    ]
    for i, (code, group) in enumerate(sorted(parts.items())):
        if i % 20 == 0:
            out.extend(['', f'## {code} 到 R{min(230, i + 20):03}', '',
                        '| 编号 | 原始标题与入口 | 读前提示 |', '|---|---|---|'])
        entries, notes = [], []
        for path, note in group:
            title = re.sub(r'^#\s*(?:R\d{3})?[\s·.、—:：-]*', '', heading(path))
            if not title or any(ch in title for ch in '[]|<>'):
                raise ValueError(f'请人工检查标题 {path}')
            entries.append(f'[{title}]({relative(path)})')
            if note == '登记' and (path.parent / 'main.tex').is_file():
                note += '与[工作稿](' + relative(path.parent / 'main.tex') + ')'
            notes.append(note)
        out.append('| ' + code + ' | ' + ' / '.join(entries) + ' | ' + ' / '.join(notes) + ' |')
    out += ['', '[返回学习入口](README.md) · [查实验](证据索引.md) · [索引生成说明](阅读器/README.md)']
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--check', action='store_true')
    output = BOOK / '专题记录.md'
    index = make_index()
    if args.parse_args().check:
        if output.read_text(encoding='utf-8') != index:
            raise SystemExit('专题记录与原始标题不一致。')
    else:
        output.write_text(index, encoding='utf-8', newline='\n')
    print('230 个专题编号，含五个双入口，题头已核对。')
