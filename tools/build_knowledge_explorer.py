"""Rebuild the offline explorer using its curated volume data and shared UI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'app' / 'web'
DEFAULT_HTML = ROOT / '古籍评测集/医家类/太醫院校註婦人良方大全/知識圖譜_可視化_改進版.html'
sys.path.insert(0, str(ROOT))

from ocr.normalize import search_mapping


def read_volume(html):
    embedded = re.search(r'<script type="application/json" id="kgx-data">\s*(.*?)</script>', html, re.S)
    if embedded:
        data = json.loads(embedded[1])
        return data['graph'], data['pages']
    graph = json.loads(re.search(r'^const G = (.*);$', html, re.M)[1])
    pages = json.loads(re.search(r'^const PAGES = (.*);$', html, re.M)[1])
    return graph, pages


def clean_graph(graph):
    for node in graph['nodes']:
        if node['id'] in ('H012', 'H013') and node['type'] == '醫家':
            node['type'] = '醫案／患者'
        if node.get('alias'):
            aliases = (term.strip() for term in re.split(r'[、，,；;／/]+', node['alias']))
            node['alias'] = '、'.join(dict.fromkeys(term for term in aliases if term and term != node['name']))
    counts = {}
    for node in graph['nodes']:
        counts[node['type']] = counts.get(node['type'], 0) + 1
    graph['meta']['types'] = counts


def attach_scans(destination, pages, scan_dir, annotations):
    groups = json.loads(annotations.read_text(encoding='utf-8'))['groups'] if annotations.is_file() else []
    for key, page in pages.items():
        if not re.fullmatch(r'p\d+', key):
            continue
        number = int(key[1:])
        image = scan_dir / f'page_{number}.png'
        if not image.is_file():
            continue
        page['image'] = Path(os.path.relpath(image, destination.parent)).as_posix()
        sha256 = hashlib.sha256(image.read_bytes()).hexdigest()
        if groups:
            page['marks'] = [
                {'bbox': item['main_bbox'], 'subject': item['main_text'], 'quote': item['main_text']}
                for item in groups
                if item['book'] == '思濟堂方書' and item['page'] == number and item['image_sha256'] == sha256
                and item.get('main_bbox') and item.get('main_text')
            ]
        elif page.get('scan_sha256') != sha256:
            page.pop('marks', None)
        page['scan_sha256'] = sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path, nargs='?', default=DEFAULT_HTML)
    parser.add_argument('--scans', type=Path, default=ROOT / '古籍评测集/医家类/思濟堂方書')
    parser.add_argument('--annotations', type=Path,
                        default=ROOT.parent / 'output/dual_tracks/stage1/normalized_annotations.json')
    args = parser.parse_args()
    destination = args.html.resolve()
    graph, pages = read_volume(destination.read_text(encoding='utf-8-sig'))
    clean_graph(graph)
    attach_scans(destination, pages, args.scans.resolve(), args.annotations)
    payload = json.dumps({'graph': graph, 'pages': pages, 'mapping': search_mapping()},
                         ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    css = (WEB / 'knowledge-explorer.css').read_text(encoding='utf-8')
    script = (WEB / 'knowledge-explorer.js').read_text(encoding='utf-8')
    title = '《思濟堂方書》卷之一 · 知識圖譜'
    html = f'''<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>:root {{background:#f7f0df}} body {{margin:0}}\n{css}</style>
</head>
<body>
<main id="explorer" class="kgx-standalone"></main>
<script type="application/json" id="kgx-data">{payload}</script>
<script>
{script}
const volume = JSON.parse(document.getElementById('kgx-data').textContent);
KnowledgeExplorer.mount(document.getElementById('explorer'), {{
  ...volume, meta: volume.graph.meta, book: {{title: '《思濟堂方書》卷之一'}}
}}, {{mapping: volume.mapping}});
</script>
</body>
</html>
'''
    destination.write_text(html, encoding='utf-8')
    print(f'{destination}: {len(graph["nodes"])} nodes, {len(graph["edges"])} relations, '
          f'{len(pages)} pages, {sum(len(page.get("marks", [])) for page in pages.values())} scan marks')


if __name__ == '__main__':
    main()
