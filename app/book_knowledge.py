"""书级知识载荷及 SQLite 版本控制的 JSON 物化缓存。"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from app import store
from graph.book_aggregate import build_book_knowledge

_LOG = logging.getLogger(__name__)
_FORMAT_VERSION = 3
_REPLACE_RETRY_DELAYS = (0.015, 0.03, 0.05)


def _is_recoverable_replace_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, 'winerror', None) in (5, 32)


def _cache_path(book_id: str) -> Path:
    if (not isinstance(book_id, str) or book_id in ('', '.', '..', '__unassigned__')
            or '/' in book_id or '\\' in book_id or Path(book_id).name != book_id):
        raise ValueError('无效的书籍 ID')
    root = store.PATHS.store_dir
    # 并发首次发布可能在两次 resolve 之间创建目录。重查时仍须同时满足两层目录约束。
    for attempt in range(2):
        path = store._within_root(root, f'books/{book_id}/knowledge.json')
        book_path = store._within_root(root / 'books', f'{book_id}/knowledge.json')
        if path is not None and path == book_path:
            return path
        if attempt == 0:
            time.sleep(_REPLACE_RETRY_DELAYS[0])
    raise ValueError('书籍缓存路径超出安全根目录')


def _valid(payload, book_id, revision):
    if not isinstance(payload, dict) or payload.get('cache_format_version') != _FORMAT_VERSION:
        return False
    book = payload.get('book')
    graph = payload.get('graph')
    unresolved = payload.get('unresolved')
    stats = payload.get('stats')
    return (isinstance(book, dict) and book.get('book_id') == book_id
            and type(payload.get('knowledge_revision')) is int
            and payload['knowledge_revision'] == revision
            and isinstance(stats, dict)
            and all(type(stats.get(k)) is int and stats[k] >= 0 for k in
                    ('page_count', 'formula_count', 'formula_group_count', 'node_count', 'edge_count',
                     'curated_count', 'stale_curation_count', 'pending_review_count', 'pending_generate_count', 'pending_update_count'))
            and isinstance(payload.get('formulas'), list)
            and isinstance(payload.get('entities'), list)
            and isinstance(payload.get('curations'), list)
            and isinstance(payload.get('cross_page_hints'), list)
            and isinstance(graph, dict) and isinstance(graph.get('nodes'), list)
            and isinstance(graph.get('links'), list)
            and isinstance(unresolved, dict)
            and all(isinstance(unresolved.get(k), list) for k in
                    ('audits', 'formula_differences', 'graph_conflicts')))


def get_book_knowledge(book_id: str) -> dict | None:
    """读取有效缓存，缺失、损坏或过期时重算；书不存在返回 None。"""
    path = _cache_path(book_id)
    before = store.get_knowledge_revision(book_id)
    if before is None:
        return None
    try:
        with path.open('r', encoding='utf-8') as stream:
            cached = json.load(stream)
    except (OSError, ValueError, UnicodeError):
        cached = None
    after = store.get_knowledge_revision(book_id)
    if after is None:
        return None
    if before == after and _valid(cached, book_id, after):
        return cached
    return refresh_book_knowledge(book_id)


def refresh_book_knowledge(book_id: str) -> dict | None:
    """从一致的 SQLite 快照重算并尝试发布；书不存在返回 None。

    计算和临时文件写入在事务外；仅持有短写锁检查版本并替换文件。
    计算期间发生变更时丢弃结果并从新的快照重算。
    """
    path = _cache_path(book_id)
    while True:
        snapshot = store.read_knowledge_snapshot(book_id)
        if snapshot is None:
            return None
        payload = build_book_knowledge(snapshot)
        payload['cache_format_version'] = _FORMAT_VERSION
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                             prefix='.knowledge-', suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            for attempt in range(len(_REPLACE_RETRY_DELAYS) + 1):
                replace_error = None
                conn = store.connect()
                try:
                    conn.execute('BEGIN IMMEDIATE')
                    row = conn.execute('SELECT knowledge_revision FROM books WHERE book_id=?', (book_id,)).fetchone()
                    if row is None:
                        conn.rollback()
                        return None
                    if int(row[0]) != payload['knowledge_revision']:
                        conn.rollback()
                        break
                    try:
                        os.replace(temporary, path)
                    except OSError as exc:
                        conn.rollback()
                        replace_error = exc
                    else:
                        temporary = None
                        conn.commit()
                        return payload
                except BaseException:
                    conn.rollback()
                    raise
                finally:
                    conn.close()
                if not _is_recoverable_replace_error(replace_error) or attempt == len(_REPLACE_RETRY_DELAYS):
                    raise replace_error
                time.sleep(_REPLACE_RETRY_DELAYS[attempt])
            continue
        except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
            _LOG.warning('书籍知识缓存发布失败：%s：%s', book_id, exc, exc_info=True)
            # 即使文件系统失败，也不能返回已知过时的计算结果。
            current = store.get_knowledge_revision(book_id)
            if current is None:
                return None
            if current != payload['knowledge_revision']:
                continue
            return payload
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    _LOG.warning('清理书籍知识临时文件失败：%s', temporary, exc_info=True)
