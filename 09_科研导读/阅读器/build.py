"""Compile a local reading copy and, optionally, a portable copy. No network."""
import argparse
import base64
from html import escape
import json
import os
from pathlib import Path
import re
import struct
from urllib.parse import quote, unquote, urlsplit

import mistune
from bs4 import BeautifulSoup
from review_index import BOOK, ROOT, make_index

HERE = Path(__file__).resolve().parent
OUTPUT = BOOK / '从这里开始.html'
SOURCE_ROOT = 'https://github.com/fat-dinosaur/lunar-gs/'
PAGES = [
    ('home', 'README.md', '从这里开始', '读前指引'),
    ('story', '在月球照片旁写下米数之前.md', '读完整故事', '25～30 分钟'),
    ('panorama', '全景导读.md', '全景导读', '50～60 分钟'),
    ('labs', '图解练习.md', '图解练习', '4 道小题'),
    ('c1', '分章/01_从照片到高度.md', '从照片到高度', '12 分钟'),
    ('c2', '分章/02_从高斯到坑深.md', '从高斯到坑深', '13 分钟'),
    ('c3', '分章/03_怎样算赢.md', '怎样算赢', '15 分钟'),
    ('c4', '分章/04_实拍的十五扇窗.md', '实拍的十五扇窗', '实拍开发'),
    ('c5', '分章/05_第三张照片.md', '第三张照片', '理论构造'),
    ('c6', '分章/06_两位研究者的分歧.md', '两位研究者的分歧', '研讨记录'),
    ('c7', '分章/07_数学支线.md', '数学支线', '可选读'),
    ('c8', '分章/08_轮到你决策.md', '轮到你决策', '12～18 分钟'),
    ('timeline', '科研年表.md', '真实时间线', '按归档时间'),
    ('words', '术语速查.md', '术语速查', '随手查'),
    ('e', '证据索引.md', '工作与证据', 'E000～E040'),
    ('r', '专题记录.md', '专题原文', 'R001～R230'),
    ('edits', '编校说明.md', '两轮编校与纠错', '8 处辨析'),
    ('teaching', '导师手册.md', '导师的交接', '教学说明'),
]
LOOKUP = {BOOK / file: key for key, file, *rest in PAGES}
MARKDOWN = mistune.create_markdown(escape=True, plugins=['table'])
NAV = {'home': '开始阅读', 'c1': '分章细读', 'timeline': '随读随查', 'edits': '关于这本导读'}
SIDE_LINK = {'c1': 1, 'c2': 2, 'c3': 3, 'c6': 4}
# Two equivalent reading routes. Do not send someone who finished the story
# straight back to the same material in the panorama.
AFTER = {'home': 'story', 'story': 'labs', 'panorama': 'labs', 'labs': 'c1',
         'c8': 'timeline', 'timeline': 'e', 'words': 'home', 'r': 'home',
         'edits': 'home', 'teaching': 'home'}


def read_file(name):
    return (HERE / name).read_text(encoding='utf-8')


def r230_rows():
    # Transcribe only the already rounded j=0 table from the archived report.
    raw = (ROOT / '06_实验与结果/reviews/R230/README.md').read_text(encoding='utf-8')
    result = {}
    for row in raw.splitlines():
        cells = [s.strip() for s in row.strip('|').split('|')]
        if len(cells) == 5 and cells[0] in ('均匀', '正相', '反相'):
            result[cells[0]] = [[float(x) for x in field.split('/')] for field in cells[3:]]
    if list(result) != ['均匀', '正相', '反相'] or any(len(side) != 2 for pair in result.values() for side in pair):
        raise ValueError('R230 首例表变更，请先核实。')
    return json.dumps(result, ensure_ascii=False)


def resolve_link(source, href):
    ref = urlsplit(href)
    if ref.scheme == 'https':
        return None, href
    if ref.scheme or ref.netloc or '\\' in href or ref.query:
        raise ValueError((source.name, href))
    path = (source.parent / unquote(ref.path)).resolve()
    if path == OUTPUT:
        return None, '#' + (ref.fragment or 'home')
    if not path.is_relative_to(ROOT) or not path.exists():
        raise FileNotFoundError((source.name, href))
    rel = path.relative_to(ROOT)
    if any(p.startswith('.') or p == 'local' for p in rel.parts):
        raise ValueError('Only public sources are allowed')
    if path in LOOKUP and not ref.fragment:
        return None, '#' + LOOKUP[path]
    return path, ('#' + ref.fragment) if ref.fragment else ''


def render(key, file, title, eyebrow, portable, image_paths):
    source = BOOK / file
    raw = source.read_text(encoding='utf-8')
    if key == 'r' and make_index() != raw:
        raise ValueError('请检查索引。')
    dom = BeautifulSoup(MARKDOWN(raw), 'html.parser')
    if len(dom.find_all('h1')) != 1:
        raise ValueError(source.name)
    for tag in dom.find_all(['img', 'a']):
        img = tag.name == 'img'
        attr = 'src' if img else 'href'
        path, suffix = resolve_link(source, tag[attr])
        if img:
            if not path or path.suffix != '.png' or not tag.get('alt') or suffix:
                raise ValueError(tag)
            image_paths.add(path)
            with path.open('rb') as stream:
                if stream.read(8) != b'\x89PNG\r\n\x1a\n':
                    raise ValueError(path.name)
                stream.seek(16)
                width, height = struct.unpack('>II', stream.read(8))
            tag['width'], tag['height'] = str(width), str(height)
            tag['src'] = ('data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
                          if portable else quote(os.path.relpath(path, BOOK).replace(os.sep, '/')))
            tag['decoding'] = 'async'
            tag['loading'] = 'lazy'
            button = dom.new_tag('button', type='button')
            button['class'] = 'image-open'
            button['aria-label'] = '放大图版　' + tag['alt']
            button['title'] = '点击看原图'
            tag.wrap(button)
            continue
        if path is None:
            tag['href'] = suffix
        else:
            destination = path
            if path.is_dir() and (path / 'README.md').is_file():
                destination = path / 'README.md'
            repo_url = (SOURCE_ROOT + ('tree/' if destination.is_dir() else 'blob/') +
                        'main/' + quote(destination.relative_to(ROOT).as_posix()) + suffix)
            if portable:
                tag['href'] = repo_url
            else:
                tag['href'] = quote(os.path.relpath(destination, BOOK).replace(os.sep, '/')) + suffix
                tag['data-web'] = repo_url
        if not tag['href'].startswith('#'):
            tag['target'] = '_blank'
            tag['rel'] = 'noopener noreferrer'
            tag['class'] = 'source'
            tag['title'] = ('在 GitHub 打开' if tag['href'].startswith('https://github.com/')
                            else '在新窗口查看原文件')
    if key == 'home':
        # The cover uses a browser-specific introduction.
        dom.h1.decompose()
        for p in list(dom.find_all('p')):
            if p.get_text().startswith('在电脑上阅读'):
                p.decompose()
        for p in list(dom.find_all('p'))[:3]:
            p.decompose()
    if key == 'labs':
        dom.find('p').string = '先猜，再试。前三张图是教学示意。最后一张只读取已经归档的模拟数值，不改动任何判据。'
    for i, h in enumerate(dom.find_all('h2'), 1):
        h['id'] = f'{key}-s{i}'
        h['tabindex'] = '-1'
        if key == 'labs':
            widget = dom.new_tag('div')
            widget['class'] = 'widget'
            widget['id'] = f'lab{i}'
            h.find_next_sibling('p').insert_after(widget)
    if key in ('e', 'r'):
        groups = []
        for row in dom.select('tbody tr'):
            number = row.td.get_text(strip=True)
            row['id'] = number
            groups.append(number)
        k, count, off = ('E', 41, 0) if key == 'e' else ('R', 230, 1)
        if groups != [f'{k}{n:03}' for n in range(off, off+count)]:
            raise ValueError(('索引不全或重号', groups))
    for table in dom.find_all('table'):
        wrapper = dom.new_tag('div', tabindex='0', role='region')
        wrapper['aria-label'] = '表格，可横向滑动'
        wrapper['class'] = 'table-scroll'
        table.wrap(wrapper)
        for th in table.find_all('th'):
            th['scope'] = 'col'
    for p in dom.select('p'):
        st = p.find('strong', recursive=False)
        if st and p.contents[0] == st and st.get_text(strip=True).rstrip('。') in ('解析','解释','参考回答','一种有力的追问'):
            box = dom.new_tag('details')
            box['class'] = 'answer'
            summary = dom.new_tag('summary')
            summary.string = '展开对照思路'
            box.append(summary)
            p.wrap(box)
        if len(p.contents) == 1 and p.em:
            p['class'] = 'aside-text'
    positions = {x[0]: i for i, x in enumerate(PAGES)}
    next_key = AFTER.get(key, PAGES[(positions[key]+1) % len(PAGES)][0])
    chapter = (f'第 {int(key[1:]):02} 章' if key in SIDE_LINK or re.fullmatch(r'c\d', key)
               else title)
    prefix = (read_file('cover.html') if key == 'home' else
              f'<div class="tagline"><span>{chapter}</span>{eyebrow}</div>')
    if key in ('e', 'r'):
        prompt = '试试 E030、浅坑、激光' if key == 'e' else '试试 R230、同像、反例'
        counter = (f'<div class="filter"><input type="search" aria-label="筛选表格" placeholder="{prompt}">'
                   '<output aria-live="polite"></output></div>')
        first = dom.h2
        first.insert_before(BeautifulSoup(counter, 'html.parser'))
    extra = (f'<a class="pill" href="#labs-s{SIDE_LINK[key]}">动手试一试 ↗</a>'
             if key in SIDE_LINK else '')
    footer = (f'<footer>{extra}<a class="forward" href="#{next_key}">'
              f'{"回到" if next_key == "home" else "接着读"}　{PAGES[positions[next_key]][2]} →</a></footer>')
    return (f'<article id="{key}" data-name="{title}"'+(' hidden' if key != 'home' else '') +
            f'>\n{prefix}\n{dom}\n{footer}\n</article>')


def compile_html(portable):
    nav, contents, paths = [], [], set()
    for page in PAGES:
        key, _, label, _ = page
        if key in NAV:
            nav.append(f'<h2>{NAV[key]}</h2>')
        num = f'0{key[1]}' if re.fullmatch(r'c\d', key) else ''
        mark = {'home':'⌂','story':'◇','panorama':'◎','labs':'✧','timeline':'◷',
                'words':'文','e':'E','r':'R','edits':'✓','teaching':'✎'}.get(key, num)
        nav.append(f'<a href="#{key}"><i aria-hidden="true">{mark}</i>{escape(label)}</a>')
        contents.append(render(*page, portable, paths))
    html = read_file('layout.html')
    for var, value in {
        'STYLE': read_file('reader.css'), 'NAV': '\n'.join(nav), 'PAGES': '\n'.join(contents),
        'DATA': r230_rows(), 'JS': read_file('reader.js'), 'LABS': read_file('labs.js'),
        'EDITION': ('单文件版 · 原始档案在 GitHub' if portable else '仓库版 · 原始档案在本机'),
        'LINK_SWITCH': ('' if portable else '<label><input id="online" type="checkbox"> 原始记录在 GitHub 打开</label>')
    }.items():
        assert html.count('@@' + var + '@@') == 1, var
        html = html.replace('@@' + var + '@@', value)
    # Static checks are limited to the book. No external resource or research execution.
    doc = BeautifulSoup(html, 'html.parser')
    ids = [n['id'] for n in doc.select('[id]')]
    if len(ids) != len(set(ids)):
        raise ValueError('不唯一的定位符')
    for link in doc.find_all('a', href=True):
        if link['href'].startswith('#') and link['href'][1:] not in ids:
            raise ValueError(link['href'])
    assert not doc.select('script[src],link[rel=stylesheet],iframe,img[src^="http"]')
    assert len(doc.select('article')) == len(PAGES) and len(doc.select('article h1')) == len(PAGES)
    assert len(doc.select('.widget')) == 4
    print(f'{len(PAGES)} 篇，{len(doc.select("article a"))} 处正文链接，{len(paths)} 张原图。')
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portable', type=Path, help='另存一份含全部原图的独立 HTML 到 local 目录。')
    parser.add_argument('--check', action='store_true', help='只比对已有阅读版')
    args = parser.parse_args()
    targets = [(OUTPUT, False)]
    if args.portable:
        extra = args.portable.resolve()
        if not extra.is_relative_to(ROOT / 'local') or extra.suffix.lower() != '.html':
            parser.error('单文件版须放在 local 目录内，并使用 html 后缀。')
        targets.append((extra, True))
    for output, portable in targets:
        src = compile_html(portable)
        if args.check:
            if src != output.read_text(encoding='utf-8'):
                raise SystemExit('阅读器与讲义不同步。')
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(src, encoding='utf-8', newline='\n')
        print(output.name, len(src.encode('utf-8')), 'bytes')


if __name__ == '__main__':
    main()
