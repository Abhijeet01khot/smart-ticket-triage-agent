"""Run only against a disposable PostgreSQL test database with TLS enabled."""
import os
import unittest
from contextlib import closing

from agent import run_triage_agent
from tickets import TicketStore


@unittest.skipUnless(os.getenv("TRIAGE_TEST_POSTGRES"), "Disposable PostgreSQL URL not configured")
class PostgresTests(unittest.TestCase):
    def test_round_trip(self):
        url = os.environ["TRIAGE_TEST_POSTGRES"]
        message = "Where is my order?"
        result = run_triage_agent(message, use_gemini=False)
        with closing(TicketStore(postgres_url=url, actor="tester")) as db:
            number = db.create(message, {}, result)
            db.review(number, 1, "delivery", "P1")
            db.record_response(number, 2)
            db.save_draft(db.get(number), "Thanks for writing.", result["usage"])
            db.update(number, 4, "Resolved", "Delivered")
        with closing(TicketStore(postgres_url=url, actor="tester")) as db:
            self.assertEqual(db.execute("SELECT current_schema() AS name").fetchone()["name"], "smart_ticket")
            saved = db.get(number)
            self.assertEqual(saved["status"], "Resolved")
            self.assertEqual(saved["draft"], "Thanks for writing.")
            self.assertEqual(saved["version"], 5)
            self.assertTrue(saved["responded"])
            self.assertEqual(db.approved()[0]["id"], number)
            self.assertTrue(db.summaries()[0]["resolved"])
            self.assertEqual(len([r for r in db.usage_history() if r["id"] == number]), 2)
