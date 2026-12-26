"""A current, non-publishing projection shared by the table and semantic graph routes."""
from __future__ import annotations

from app.semantic_jobs import live_version, read_state
from app.semantic_source import SourceError
from graph.semantic_book import build_semantic_graph


class GraphVersionChanged(SourceError):
    """A later write superseded the complete read. Retry with a new snapshot."""


def current_graph(book_id, *, mode="occurrence", visibility="all"):
    state = read_state(book_id, None, graph_summary=False)
    model = state["current"]
    graph = build_semantic_graph(model, book_id, mode=mode, visibility=visibility, test_only=state["test_only"])
    graph.update(version=state["version"], stale=state["stale"],
                 job_id=model["job"]["job_id"] if model else None,
                 revision=model["job"]["revision"] if model else None)
    if live_version(book_id)["version"] != state["version"]:
        raise GraphVersionChanged("抽取、复核或原文已变化，请重新加载当前图谱。")
    return dict(scope="semantic", source="semantic", book=dict(book_id=book_id, title=state["title"]),
                version=state["version"], graph=graph, stale=state["stale"], test_only=state["test_only"],
                reviews=model["review_counts"] if model else {})
