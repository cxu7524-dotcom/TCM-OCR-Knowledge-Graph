"""Local workstation actions and cache transitions. All scans and transports are fixtures."""
import asyncio
import json
import os
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from app import main, semantic_auth as auth, semantic_jobs as jobs, semantic_routes as routes
from app import semantic_worker as worker, store, workstation
from app.semantic_db import database
from app.semantic_source import SourceError
from extract.deepseek_primary.usage import PrimaryClient
from tests import test_semantic_workflow as workflow
from tests.test_semantic_workflow import request


class WorkstationAccess(unittest.TestCase):
    def setUp(self):
        # Reuse the two-page temporary SQLite fixture without inheriting its test cases.
        self.f = workflow.SemanticWorkflow()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.cache = self.f.root / "receipts"
        self.transport = Mock(return_value=dict(status="ok", model=worker.FLASH, document=self.f.doc))
        for change in (patch.object(auth, "_workstation_key", ""),
                       patch.dict(os.environ, {"TCM_SEMANTIC_KEY": "fixture-only", "TCM_LLM_API_KEY": "",
                                  "TCM_SEMANTIC_LIVE": "1", "TCM_SEMANTIC_LIMIT": "4",
                                  "TCM_SEMANTIC_CACHE": str(self.cache)})):
            change.start()
            self.addCleanup(change.stop)

    def collect(self, job, item, info):
        client = PrimaryClient(self.cache, request_limit=4, offline=not job["live"],
                               origin="injected-test", transport=self.transport, sleeper=lambda _: None)
        return worker.collect_book(item, job["prompt"], client, info["attempts"].append)

    def submit(self, expected, req=None, **kw):
        payload = self.f.enter(**kw)
        with (patch.object(jobs._pool, "submit") as pool,
              patch.object(main, "generate_book", side_effect=AssertionError("unexpected rule fallback"))):
            result = asyncio.run(main.extract_book(self.f.book, payload, req or request()))
            pool.assert_called_once()
            self.assertIsNone(result["reused"])
            job = pool.call_args.args[1]
        with patch.object(jobs, "_collect", side_effect=self.collect):
            jobs._run(job)
        state = jobs.read_state(self.f.book, req)
        self.assertNotIn("fixture-only", json.dumps(state))
        self.assertEqual(state["last_job"]["status"], expected, state["last_job"])
        return state["last_job"]

    def confirm(self, expected):
        self.submit("needs_consent")
        self.transport.assert_not_called()
        return self.submit(expected, allow_cloud=True, public_text=True)

    def denied(self, req, payload, code, book=None):
        with patch.object(jobs._pool, "submit") as pool:
            with self.assertRaises(HTTPException) as error:
                jobs.start(book or self.f.book, payload, req)
            self.assertEqual(error.exception.status_code, code)
            pool.assert_not_called()

    def test_workstation_private_fallback_and_explicit_disable(self):
        for name in ("TCM_SEMANTIC_KEY", "TCM_LLM_API_KEY", "TCM_SEMANTIC_LIVE"):
            os.environ.pop(name)
        settings = {"TCM_LLM_API_KEY": "fixture-only"}
        with patch.object(workstation, "_user_setting", side_effect=lambda name: settings.get(name, "")):
            workstation.configure()
            self.assertEqual((auth.cloud_status(), auth.model_key()), ("ready", "fixture-only"))
            self.assertNotIn("TCM_SEMANTIC_KEY", os.environ)
            self.assertNotIn("TCM_LLM_API_KEY", os.environ)
            settings["TCM_SEMANTIC_LIVE"] = "0"
            workstation.configure()
            self.assertEqual(auth.cloud_status(), "offline")

    def test_launcher_opens_plain_url_without_review_code_or_bootstrap(self):
        with (patch.dict(os.environ, TCM_NO_BROWSER="0"),
              patch.object(workstation, "_user_setting", side_effect=lambda k: os.environ.get(k, "")),
              patch("uvicorn.Server") as server, patch("uvicorn.Config") as config,
              patch.object(workstation.webbrowser, "open") as browser,
              patch.object(workstation.threading, "Thread") as thread,
              patch("builtins.print") as output):
            os.environ.pop("TCM_SEMANTIC_REVIEWER", None)
            os.environ.pop("TCM_SEMANTIC_REVIEW_CODE", None)
            workstation.configure()
            self.assertTrue(auth.live_enabled())
            self.assertNotIn("TCM_SEMANTIC_REVIEWER", os.environ)
            self.assertNotIn("TCM_SEMANTIC_REVIEW_CODE", os.environ)
            server.return_value.started = True
            workstation.serve(main.app, 8100)
            thread.call_args.kwargs["target"]()
            self.assertEqual(config.call_args.kwargs["host"], "127.0.0.1")
            browser.assert_called_once_with("http://127.0.0.1:8100/")
            self.assertNotIn("审核码", str(output.call_args_list))
            self.assertNotIn("fixture-only", str(output.call_args_list))

    def test_local_writes_need_same_origin_without_identity(self):
        self.f.generate()
        command = self.f.command(self.f.t, "text")
        remote = request()
        remote.scope["client"] = ("192.0.2.1", 1234)
        for req in [remote, request(origin="https://other.example"), request(**{"x-forwarded-for":"127.0.0.1"}),
                    request(**{"sec-fetch-site":"cross-site"}), request(host="127.0.0.1:9000")]:
            self.denied(req, self.f.enter(), 403)
            with self.assertRaises(HTTPException) as error:
                routes.review(self.f.book, command, req)
            self.assertEqual(error.exception.status_code, 403)
        self.assertFalse(self.f.model()["audit"])

    def test_fresh_local_browser_can_review_and_publish_without_login(self):
        self.assertFalse(any("session" in route.path for route in routes.router.routes))
        self.f.generate()
        with patch.dict(os.environ, TCM_SEMANTIC_REVIEWER="unused", TCM_SEMANTIC_REVIEW_CODE="unused"):
            self.assertNotIn("operator", jobs.read_state(self.f.book, request()))
            self.assertEqual(auth.local_operator(request()), self.f.operator)
            for action in ("text", "semantic", "publish"):
                routes.review(self.f.book, self.f.command(self.f.t, action), request())
        state = self.f.model()
        self.assertTrue(state["facts"][self.f.t]["publish_approved"])
        self.assertEqual(len(state["audit"]), 3)
        self.assertTrue(all(e["operator"] == self.f.operator.name for e in state["audit"]))
        self.transport.assert_not_called()

    def test_local_review_does_not_authorize_online_analysis(self):
        fields = dict(job_id="test", request_id="fixture-1", revision=0, subject="x",
                      source_version="version", dependency_version="dependency")
        with self.assertRaises(ValidationError):
            routes.Decision(**fields, action="publish", publish_approved=True)
        self.submit("needs_consent")
        self.denied(request(), self.f.enter(allow_cloud=True, public_text=False), 403)
        self.transport.assert_not_called()

    def test_prior_check_is_bound_to_book_version_and_model(self):
        req = request()
        live = self.f.enter(allow_cloud=True, public_text=True)
        self.denied(req, live, 409)
        self.submit("needs_consent")
        other = store.create_book("隔离夹具乙").book_id
        self.denied(req, live, 409, other)
        other_stamp = jobs.live_version(other)["stamp"]
        self.denied(req, live.model_copy(update={"source_stamp": other_stamp}), 409, other)
        self.denied(req, live.model_copy(update={"prompt":"p2_primary"}), 409)
        with database(write=True) as conn:
            conn.execute("UPDATE pages SET content_version=content_version+1 WHERE page_id='scan-1'")
        self.denied(req, live, 409)
        self.denied(req, self.f.enter(allow_cloud=True, public_text=True), 409)
        self.transport.assert_not_called()

    def test_disabled_or_missing_service_explains_block_without_sending(self):
        for live, expected, fragment in [("0","offline","离线"), ("1","missing_key","未配置")]:
            with patch.dict(os.environ, TCM_SEMANTIC_LIVE=live, TCM_SEMANTIC_KEY=""):
                self.assertEqual(auth.cloud_status(), expected)
                result = self.submit("blocked")
                self.assertIn(fragment, result["message"])
                self.assertFalse(result["attempts"][0]["cache_hit"])
                self.denied(request(), self.f.enter(allow_cloud=True, public_text=True), 403)
        self.transport.assert_not_called()

    def test_authorized_miss_uses_one_request_without_review_and_reuses_saved(self):
        job = self.confirm("complete")
        self.assertEqual((job["prompt"], job["model"], job["consented_by"]),
                         ("p1", "DeepSeek-V4.1-Flash-1017", self.f.operator.name))
        self.assertFalse(job["attempts"][0]["cache_hit"])
        self.assertTrue(self.f.model()["formulas"])
        self.assertFalse(self.f.query()["answered"])
        self.assertFalse(self.f.model()["audit"])
        self.assertEqual(jobs.start(self.f.book, self.f.enter(), request())["reused"], "saved")
        self.transport.assert_called_once()

    def test_single_scan_whole_book_miss_and_empty_book_protection(self):
        with database(write=True) as conn:
            conn.execute("UPDATE pages SET book_id=NULL WHERE page_id='scan-2'")
        # The simulated reply must only cite the one scan still in this test book.
        form = self.f.doc["formulas"][0]
        form["rows"] = form["rows"][:1]
        form.pop("g")
        job = self.confirm("complete")
        self.assertEqual((job["pages"], job["windows"], job["formulas"]), (1, 1, 1))
        with database(write=True) as conn:
            conn.execute("UPDATE pages SET book_id=NULL WHERE page_id='scan-1'")
        result = self.submit("failed")
        self.assertIn("上传", result["message"])
        self.assertIsNone(self.f.model())
        self.transport.assert_called_once()

    def test_usable_schema_error_replays_offline_and_corruption_never_resends(self):
        self.f.doc["formulas"][0]["g"][0]["m"] = ""
        first = self.confirm("partial")
        self.assertIn("格式", first["message"])
        with patch.dict(os.environ, TCM_SEMANTIC_LIVE="0"):
            replay = self.submit("partial")
            self.assertTrue(replay["attempts"][0]["cache_hit"])
        self.f.approve(self.f.model()["formulas"][0]["title"])
        previous = self.f.model()["job"]
        self.assertGreater(previous["revision"], 0)
        again = self.submit("partial")
        self.assertTrue(again["kept_previous"])
        for path in self.cache.glob("*.json"):
            if path.name != "usage.json":
                path.write_text("{}", encoding="utf8")
        bad = self.submit("failed")
        self.assertEqual(bad["failures"], ["missing_or_corrupt_receipt"])
        self.assertFalse(bad["attempts"][0]["cache_hit"])
        self.assertIn("停止重复", bad["message"])
        self.assertEqual(self.f.model()["job"]["job_id"], previous["job_id"])
        self.transport.assert_called_once()

    def test_timeout_stays_failed_and_cannot_reconsume_consent(self):
        self.transport.side_effect = TimeoutError
        result = self.confirm("failed")
        self.assertIn("超时", result["message"])
        self.assertEqual(result["failures"], ["timeout"])
        self.denied(request(), self.f.enter(allow_cloud=True, public_text=True), 409)
        self.assertIsNone(self.f.model())
        self.transport.assert_called_once()

    def test_only_authorized_worker_gets_key_and_limit_cannot_expand(self):
        for live in (False, True):
            with (patch.object(jobs.subprocess, "Popen") as popen,
                  patch.dict(os.environ, TCM_SEMANTIC_REVIEW_CODE="obsolete")):
                child = popen.return_value.__enter__.return_value
                child.stdout = [b'["complete",[1]]']
                child.wait.return_value = 0
                jobs._collect(dict(live=live, prompt="p1", configuration="fixture"), {}, {})
                env = popen.call_args.kwargs["env"]
                self.assertNotIn("TCM_SEMANTIC_REVIEW_CODE", env)
                self.assertNotIn("TCM_SEMANTIC_KEY", env)
                self.assertEqual(env.get("TCM_LLM_API_KEY"), "fixture-only" if live else None)
                payload = json.loads(child.stdin.write.call_args.args[0])
                self.assertEqual((payload["limit"], payload["live"]), (4, live))
                self.assertNotIn("fixture-only", json.dumps(payload))
        with patch.dict(os.environ, TCM_SEMANTIC_LIMIT="65"), patch.object(jobs.subprocess, "Popen") as popen:
            with self.assertRaises(SourceError):
                jobs._collect(dict(live=True), {}, {})
            popen.assert_not_called()
