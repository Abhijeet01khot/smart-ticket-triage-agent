import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from access import account, accounts, LoginGate
from agent import generate_reply, run_triage_agent
from gemini_runtime import GeminiSession
from ml.feedback import nearest
from operations import analytics, deadline, sentiment
from tickets import TicketStore


class OperationsTests(unittest.TestCase):
    def setUp(self):
        self.store = TicketStore()
        self.addCleanup(self.store.close)
        self.message = "I have been charged twice for the same order"
        self.result = run_triage_agent(self.message, mode="Local ML", use_gemini=False)
        self.number = self.store.create(self.message, {}, self.result)

    def test_reviews_and_reversal(self):
        store = self.store
        store.review(self.number, 1, "refund", "P1")
        self.assertEqual(store.get(self.number)["decision"], self.result)
        with patch("agent._call_gemini_triage") as cloud, patch("agent.GEMINI_API_KEY", "fake"):
            decision = run_triage_agent(self.message + "!", mode="Auto", approved=store.approved())
            cloud.assert_not_called()
        self.assertEqual(decision["category"], "refund")
        self.assertEqual(decision["learned_from"]["ticket_id"], self.number)
        with self.assertRaises(ValueError):
            store.review(self.number, 1, "technical", "P1")
        self.assertEqual(store.get(self.number)["category"], "refund")
        store.review(self.number, 2, "refund", "P1", False)
        self.assertEqual(store.approved(), [])

    def test_uncertain_feedback_and_critical_guard(self):
        rows = [dict(id=1, message="My account was hacked", category="account", priority="P2")]
        self.assertIsNone(nearest("Unrelated question", rows))
        self.assertIsNone(nearest(rows[0]["message"], rows + [dict(rows[0], priority="P1")]))
        critical = run_triage_agent(rows[0]["message"], mode="Local ML", approved=rows)
        self.assertEqual(critical["priority"], "P0")
        i = self.store.create(rows[0]["message"], {}, critical)
        with self.assertRaises(ValueError):
            self.store.review(i, 1, "account", "P2")

    def test_access_control(self):
        users = accounts(json.dumps({"sam": account("agent", "only for testing accounts")}))
        gate = LoginGate()
        self.assertFalse(gate.verify(users, "sam", "incorrect"))
        self.assertTrue(gate.verify(users, "sam", "only for testing accounts"))
        self.store.role = "agent"
        with self.assertRaises(PermissionError):
            self.store.review(self.number, 1, "account", "P2")
        with self.assertRaises(PermissionError):
            self.store.usage_history()
        self.store.record_response(self.number, 1)
        with self.assertRaises(ValueError):
            self.store.record_response(self.number, 2)

    def test_weekend_and_first_response(self):
        start = datetime.fromisoformat("2026-12-18T10:30:00+00:00")  # Friday, 16:00 IST
        due = datetime.fromisoformat("2026-12-21T04:30:00+00:00")
        self.assertEqual(deadline(start, "billing"), due)
        row = dict(id=1, category="billing", priority="P1", created=start.isoformat(), status="Open")
        later = due.replace(hour=5)
        data = analytics([row, dict(row, responded=due.isoformat()), dict(row, responded=later.isoformat())], later)
        self.assertEqual(data["states"], {"Overdue": 1, "Met": 1, "Late": 1})
        self.assertIsNone(data["mean_hours"])
        self.assertEqual(len(data["trend"]), 30)
        self.assertEqual(sentiment("I am very frustrated"), "Frustrated")

    def test_resolution_time_after_reopen(self):
        store = self.store
        for version, status in enumerate(("Resolved", "Open", "Resolved", "Resolved"), start=1):
            with patch("tickets.timestamp", return_value=f"2026-12-22T0{version}:00:00+00:00"):
                store.update(self.number, version, status, "Test")
        rows = store.summaries()
        rows[0]["created"] = "2026-12-22T00:00:00+00:00"
        self.assertEqual(analytics(rows, datetime.now(timezone.utc))["mean_hours"], 3)

    @patch("agent.GEMINI_API_KEY", "fake")
    @patch.object(httpx.Client, "send")
    def test_sdk_draft_cache_and_storage(self, send):
        def reply(request, **kwargs):
            self.assertNotIn(b"private note", request.content)
            return httpx.Response(200, request=request, json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Thanks for reporting this charge."}]},
                                "finishReason": "STOP"}],
                "usageMetadata": {"totalTokenCount": 75}})
        send.side_effect = reply
        self.store.update(self.number, 1, "In progress", "private note")
        ticket = self.store.get(self.number)
        session = GeminiSession()
        body, usage = generate_reply(ticket, session)
        self.assertEqual(usage["route"], "Gemini", usage)
        self.assertIn("charge", body)
        self.store.save_draft(ticket, body, usage)
        self.assertEqual(self.store.get(self.number)["draft"], body)
        self.assertEqual(generate_reply(ticket, session)[1]["route"], "Cache")
        send.assert_called_once()
        self.assertEqual(sum(row["total_tokens"] for row in self.store.usage_history()), 75)

    @patch("agent.GEMINI_API_KEY", "fake")
    @patch.object(httpx.Client, "send")
    def test_quota_draft_failure(self, send):
        send.side_effect = lambda request, **kw: httpx.Response(
            429, request=request, json={"error": {"code": 429, "message": "private"}})
        ticket = self.store.get(self.number)
        body, usage = generate_reply(ticket, GeminiSession())
        self.assertFalse(body)
        self.assertEqual(usage["errors"], ["429"])
        self.store.save_draft(ticket, body, usage)
        self.assertIsNone(self.store.get(self.number)["draft"])
        self.assertEqual(len(self.store.usage_history()), 2)


class PrivateWorkspaceTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "team.sqlite3"
        self.enterContext(patch.dict(os.environ, TICKET_USERS="", TICKET_DATABASE_URL="",
                                     TICKET_DB_PATH=str(self.path), GEMINI_API_KEY=""))
        self.enterContext(patch("agent.GEMINI_API_KEY", ""))
        self.app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=20)

    def click(self, label):
        next(b for b in self.app.button if b.label == label).click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def login(self, name):
        self.app.text_input[0].input(name)
        self.app.text_input[1].input("passphrase for " + name)
        self.click("Sign in")

    def test_private_database_fails_closed(self):
        self.app.run()
        self.assertTrue(self.app.error)
        self.assertFalse(self.path.exists())

    def test_roles_review_and_reopen_database(self):
        os.environ["TICKET_USERS"] = json.dumps({r: account(r, "passphrase for " + r) for r in ("admin", "agent")})
        app = self.app.run()
        self.login("agent")
        self.assertNotIn("API usage", [b.label for b in app.button])
        app.text_area[0].input("I need a refund")
        self.click("Run triage and save")
        self.assertNotIn("Approve for learning", [b.label for b in app.button])
        self.click("Record first response")
        self.click("Sign out")
        self.login("admin")
        self.click("Ticket queue")
        self.click("View")
        self.click("Approve for learning")
        self.click("Analytics")
        self.assertEqual(app.metric[0].value, "100%")
        self.click("API usage")
        self.assertEqual(app.metric[0].value, "0")
        self.click("Sign out")
        self.assertFalse(app.metric)
        store = TicketStore(self.path)
        self.addCleanup(store.close)
        self.assertEqual(len(store.approved()), 1)
        self.assertTrue(store.get(1)["responded"])
