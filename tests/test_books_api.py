# -*- coding: utf-8 -*-
"""书籍 API 的隔离集成契约；由监督者运行。"""
import asyncio
from contextlib import closing
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import quote

from app import main, store


async def _request(method, path, payload=None, query=b""):
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else b""
    messages = []
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    # ASGI path 已被服务器解码，raw_path 保留浏览器 encodeURIComponent 的编码。
    from urllib.parse import unquote
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "http_version": "1.1", "method": method, "scheme": "http",
             "path": unquote(path), "raw_path": path.encode(), "query_string": query,
             "headers": [(b"content-type", b"application/json")],
             "server": ("test", 80), "client": ("test", 1), "root_path": ""}
    await main.app(scope, receive, send)
    return messages[0]["status"], json.loads(b"".join(m.get("body", b"") for m in messages))


class BooksApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        paths = SimpleNamespace(store_dir=root, db_path=root / "test.sqlite", ensure_dirs=lambda: None)
        patcher = patch.object(store, "PATHS", paths)
        patcher.start()
        self.addCleanup(patcher.stop)
        state = patch.dict(main._STATE, {"page_id": None, "ocr": None, "graph": None,
                                        "last_ingest": None}, clear=False)
        state.start()
        self.addCleanup(state.stop)
        store.init_db()

    def request(self, method, path, payload=None, query=b""):
        return asyncio.run(_request(method, path, payload, query))

    def create(self, title):
        status, data = self.request("POST", "/api/books", {"title": title})
        self.assertEqual(status, 200)
        return data["book"]["book_id"]

    def page(self, page_id, book_id="", page_no=0):
        with closing(store.connect()) as conn, conn:
            conn.execute("INSERT INTO pages(page_id,book_id,page_no,created_at,image_path) VALUES(?,?,?,?,?)",
                         (page_id, book_id, page_no, "2020", ""))

    def test_single_page_graph_preserves_scan_evidence_and_scope(self):
        from app.schemas import Block, OCRResult, Triple

        book = self.create("原书")
        bbox = [10, 15, 47, 72]
        for number, page_id in enumerate(("书页/甲", "书页/乙"), 1):
            block = Block.from_dict({"page_id": page_id, "line_id": "L1",
                "text": "桂枝汤含甘草", "bbox": bbox})
            triple = Triple.from_dict({"page_id": page_id, "line_id": "L1", "bbox": bbox,
                "head": "桂枝汤", "relation": "组成", "tail": "甘草", "quote": "桂枝汤含甘草"})
            store.save_page(OCRResult(page_id=page_id, blocks=[block]), triples=[triple],
                            book_id=book, page_no=number)
        status, graph = self.request("GET", "/api/pages/" + quote("书页/乙", safe="") + "/graph")
        self.assertEqual((status, graph["book_id"], graph["page_no"]), (200, book, 2))
        self.assertEqual(graph["page_ids"], ["书页/乙"])
        self.assertEqual(len(graph["links"]), 1)
        evidence = graph["links"][0]["evidences"][0]
        self.assertEqual((evidence["page_id"], evidence["book_id"], evidence["bbox"]),
                         ("书页/乙", book, bbox))
        self.assertEqual(self.request("GET", "/api/pages/missing/graph")[0], 404)

    def test_directory_edit_order_and_consistent_knowledge(self):
        book = self.create("原书")
        self.page("p1", book, 2)
        self.page("p2", book, 5)
        self.page("散页")
        # 插入种子直接走 SQL，显式更新知识版本。
        with closing(store.connect()) as conn, conn:
            store._touch_books(conn, book)
        status, detail = self.request("GET", f"/api/books/{book}")
        self.assertEqual(status, 200)
        self.assertEqual([p["page_id"] for p in detail["pages"]], ["p1", "p2"])
        self.assertEqual(detail["next_page_no"], 6)
        status, result = self.request("PATCH", f"/api/books/{book}",
                                      {"title": "新书", "author": "作者", "page_order": ["p2", "p1"]})
        self.assertEqual(status, 200)
        self.assertEqual(result["book"]["title"], "新书")
        self.assertEqual([p["page_id"] for p in result["pages"]], ["p2", "p1"])
        _, listing = self.request("GET", "/api/books")
        _, knowledge = self.request("GET", f"/api/books/{book}/knowledge")
        summary = listing["books"][0]
        for key in ("page_count", "formula_count", "node_count", "edge_count"):
            self.assertEqual(summary[key], knowledge["stats"][key])
        self.assertEqual(summary["updated_at"], knowledge["book"]["updated_at"])
        self.assertEqual(summary["page_count"], 2)
        self.assertEqual([p["page_id"] for p in listing["unassigned_pages"]], ["散页"])
        _, all_pages = self.request("GET", "/api/pages")
        _, filtered = self.request("GET", "/api/pages", query=f"book_id={book}".encode())
        self.assertEqual(len(all_pages["pages"]), 3)
        self.assertEqual(len(filtered["pages"]), 2)
        _, unassigned = self.request("GET", "/api/pages", query=b"book_id=__unassigned__")
        self.assertEqual(len(unassigned["pages"]), 1)

    def test_moves_errors_legacy_paths_and_deletions(self):
        a, b = self.create("甲"), self.create("乙")
        legacy = "旧书/page_1"
        self.page(legacy, a, 1)
        snapshot = store.PATHS.store_dir / "pages" / "旧书" / "page_1.json"
        snapshot.parent.mkdir(parents=True)
        snapshot.write_text(json.dumps({"page": {"page_id": legacy, "blocks": [], "notes": ["原始记录"]},
                                        "entities": [], "triples": [], "is_demo": True},
                                       ensure_ascii=False), encoding="utf-8")
        self.page("occupied", b, 1)
        with closing(store.connect()) as conn, conn:
            store._touch_books(conn, a, b)
        path = "/api/pages/" + quote(legacy, safe="")
        status, data = self.request("PATCH", path, {"book_id": b, "page_no": 1})
        self.assertEqual((status, data["code"]), (409, "page_no_conflict"))
        status, data = self.request("PATCH", f"/api/books/{a}", {"title": "不应保存", "page_order": []})
        self.assertEqual((status, data["code"]), (400, "missing_page"))
        self.assertEqual(store.get_book(a).title, "甲")
        self.assertEqual(store.list_pages(a)[0]["page_id"], legacy)
        for payload in ({"book_id": b, "page_no": True}, {"book_id": 7}, {"book_id": b, "extra": 1}):
            self.assertEqual(self.request("PATCH", path, payload)[0], 422)
        self.assertEqual(self.request("PATCH", path, {"book_id": "missing"})[1]["code"], "book_not_found")
        status, ocr = self.request("GET", path + "/ocr")
        self.assertEqual(status, 200)
        self.assertEqual(ocr["page"]["notes"], ["原始记录"])
        self.assertEqual(self.request("GET", path + "/unresolved")[0], 200)
        status, moved = self.request("PATCH", path, {"book_id": b})
        self.assertEqual((status, moved["previous_book_id"], moved["page_no"]), (200, a, 2))
        for book, count in ((a, 0), (b, 2)):
            self.assertEqual(self.request("GET", f"/api/books/{book}/knowledge")[1]["stats"]["page_count"], count)
        self.assertEqual(self.request("PATCH", path, {"book_id": ""})[1]["page_no"], 0)
        self.assertEqual(self.request("DELETE", f"/api/books/{b}")[0], 200)
        self.assertEqual(len(store.list_pages("__unassigned__")), 2)
        self.assertEqual(self.request("PATCH", path, {"book_id": a})[0], 200)
        main._STATE.update({"page_id": legacy, "last_ingest": "最近", "graph": object()})
        self.assertEqual(self.request("DELETE", f"/api/books/{a}", query=b"delete_pages=true")[0], 200)
        self.assertIsNone(store.get_page(legacy))
        self.assertIsNone(main._STATE["page_id"])
        self.assertIsNone(main._STATE["last_ingest"])
        self.assertEqual(self.request("GET", f"/api/books/{a}")[1]["code"], "book_not_found")

    def test_delete_page_refresh_and_strict_requests(self):
        book = self.create("书")
        self.page("p", book, 1)
        with closing(store.connect()) as conn, conn:
            store._touch_books(conn, book)
        self.request("GET", f"/api/books/{book}/knowledge")
        for payload in ({"title": 1}, {"title": "书", "author": False}, {"title": "书", "x": 1}):
            self.assertEqual(self.request("POST", "/api/books", payload)[0], 422)
        self.assertEqual(self.request("PATCH", f"/api/books/{book}", {"title": None})[0], 422)
        self.assertEqual(self.request("DELETE", f"/api/books/{book}", query=b"delete_pages=1")[0], 422)
        self.assertEqual(len(store.list_books()), 1)
        main._STATE.update({"page_id": "p", "last_ingest": "最近"})
        self.assertEqual(self.request("DELETE", "/api/pages/p")[0], 200)
        self.assertIsNone(main._STATE["last_ingest"])
        self.assertEqual(self.request("GET", f"/api/books/{book}/knowledge")[1]["stats"]["page_count"], 0)


class GraphScopeApiTests(unittest.TestCase):
    """验证图谱范围、出处和删除后的默认镜像。"""

    def setUp(self):
        from app.schemas import GraphData, GraphNode, Triple
        self.GraphData, self.GraphNode = GraphData, GraphNode
        self.pages = []
        for page_id, book_id, page_no, demo in (
                ("甲页", "甲书", 1, False), ("乙页", "乙书", 2, True),
                ("散页", None, 0, False)):
            triple = Triple.from_dict({"page_id": page_id, "head": page_id + "方",
                "tail": page_id + "药", "relation": "组成", "entry_id": page_id + "方条",
                "line_id": "L1", "quote": page_id + "原文", "is_demo": demo})
            self.pages.append({"page": {"page_id": page_id, "book_id": book_id,
                                         "page_no": page_no, "is_demo": demo},
                               "blocks": [], "entities": [], "triples": [triple]})
        state = patch.dict(main._STATE, {"page_id": None, "ocr": None, "graph": None,
                                        "_deleted_graph": None}, clear=False)
        state.start()
        self.addCleanup(state.stop)

    def request(self, query=b""):
        return asyncio.run(_request("GET", "/api/graph", query=query))

    def test_book_and_all_scopes_preserve_provenance(self):
        from graph.book_aggregate import aggregate_graph
        from urllib.parse import urlencode
        def knowledge(book_id):
            if book_id not in ("甲书", "乙书"):
                main._book_not_found()
            graph = aggregate_graph({"pages": [p for p in self.pages
                                                if p["page"]["book_id"] == book_id]})
            return {"book": {"book_id": book_id, "title": book_id},
                    "knowledge_revision": 7, "graph": graph}
        with patch.object(main, "_knowledge", side_effect=knowledge), \
             patch.object(store, "read_knowledge_snapshot", return_value={"pages": self.pages}) as read:
            for book in ("甲书", "乙书"):
                status, result = self.request(urlencode({"book_id": book}).encode())
                self.assertEqual(status, 200)
                self.assertEqual(result["book"]["title"], book)
                self.assertEqual(result["knowledge_revision"], 7)
                expected = knowledge(book)["graph"]
                self.assertEqual({k: result[k] for k in expected}, expected)
            status, result = self.request(b"scope=all")
            self.assertEqual(status, 200)
            read.assert_called_once_with()
            self.assertEqual(set(result["page_ids"]), {"甲页", "乙页", "散页"})
            self.assertEqual(len(result["links"]), 3)
            self.assertEqual(len({link["scope"] for link in result["links"]}), 3)
            for link in result["links"]:
                page = next(p["page"] for p in self.pages if p["page"]["page_id"] == link["page_ids"][0])
                self.assertEqual(link["entry_id"], page["page_id"] + "方条")
                self.assertEqual(link["page_nos"], [page["page_no"]])
                evidence = link["evidences"][0]
                self.assertEqual((evidence["book_id"], evidence["page_is_demo"]),
                                 (page["book_id"], page["is_demo"]))
                self.assertEqual(link["is_demo"], page["is_demo"])
            self.assertEqual(self.request(b"book_id=missing")[0], 404)

    def test_invalid_ranges_and_legacy_responses(self):
        for query in (b"page_id=", b"book_id=", b"scope=", b"scope=unknown",
                      b"page_id=p&book_id=b", b"page_id=p&scope=all",
                      b"book_id=b&scope=all", b"page_id=&scope=all"):
            self.assertIn(self.request(query)[0], (400, 422))
        graph = self.GraphData(nodes=[self.GraphNode(id="旧", label="旧", page_id="旧页")])
        with patch.object(main, "load_graph_json", return_value=graph):
            status, result = self.request()
            self.assertEqual(status, 200)
            self.assertEqual(result["nodes"][0]["id"], "旧")
            self.assertIsNone(result["page_id"])
        triple = self.pages[0]["triples"][0]
        with patch.object(main, "_snapshot_objects", return_value=([], [triple])), \
             patch.object(store, "get_page", return_value={"is_demo": False}):
            status, result = self.request(b"page_id=other")
            self.assertEqual((status, result["page_id"], result["is_demo"]), (200, "other", False))
            self.assertEqual(result["links"][0]["relation"], "组成")
            self.assertIn("badge", result)
        with patch.object(main, "_snapshot_objects", return_value=([], [])):
            status, result = self.request(b"page_id=missing")
            self.assertEqual(status, 200)
            self.assertEqual(result["nodes"], [])
            self.assertIn("badge", result)

    def test_unrelated_valid_mirror_survives_deletion(self):
        graph = self.GraphData(nodes=[self.GraphNode(id="旧", label="旧", page_id="旧页")])
        main._STATE.update({"page_id": "甲页", "graph": self.GraphData()})
        with patch.object(main, "load_graph_json", return_value=graph), \
             patch.object(Path, "unlink") as unlink:
            main._clear_deleted_state({"甲页"})
            unlink.assert_not_called()
            self.assertEqual(self.request()[1]["nodes"][0]["id"], "旧")

    def test_deleted_page_cannot_return_mirror_or_all_facts(self):
        graph = self.GraphData(nodes=[self.GraphNode(id="甲页方", label="甲页方", page_id="甲页")])
        main._STATE.update({"page_id": "甲页", "graph": graph})
        def delete(page_id):
            self.pages[:] = [p for p in self.pages if p["page"]["page_id"] != page_id]
            return {"deleted": True, "book_id": "甲书"}
        with patch.object(main, "load_graph_json", return_value=graph), \
             patch.object(Path, "unlink", side_effect=OSError("不可写")), \
             patch.object(store, "delete_page", side_effect=delete), \
             patch.object(store, "list_pages", return_value=[]), \
             patch.object(main, "_refresh_books"), \
             patch.object(store, "read_knowledge_snapshot", side_effect=lambda: {"pages": self.pages}):
            status, _ = asyncio.run(_request("DELETE", "/api/pages/甲页"))
            self.assertEqual(status, 200)
            self.assertEqual(self.request()[1]["nodes"], [])
            result = self.request(b"scope=all")[1]
            self.assertNotIn("甲页", result["page_ids"])
            self.assertTrue(all("甲页" not in link["page_ids"] for link in result["links"]))


if __name__ == "__main__":
    unittest.main()
