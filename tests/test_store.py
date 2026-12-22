import tempfile
import unittest
from pathlib import Path

from agent import run_triage_agent
from tickets import TicketStore
from tools import search_similar_ticket_tool


class StoreTests(unittest.TestCase):
    def test_persistent_history_and_stale_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tickets.sqlite3"
            store = TicketStore(path)
            result = run_triage_agent("Website completely down", use_gemini=False)
            try:
                ticket_id = store.create("Website completely down", {}, result)
                self.assertEqual(store.get(ticket_id)["status"], "Needs review")
                store.update(ticket_id, 1, "Resolved", "Monitoring restored")
                with self.assertRaises(ValueError):
                    store.update(ticket_id, 1, "Open", "Stale edit")
            finally:
                store.close()
            reopened = TicketStore(path)
            try:
                saved = reopened.get(ticket_id)
                self.assertEqual(saved["status"], "Resolved")
                self.assertEqual(saved["decision"], result)
                self.assertEqual(len(saved["activity"]), 2)
                reopened.update(ticket_id, saved["version"], "Open", "Another report")
                self.assertEqual(reopened.summaries()[0]["status"], "Open")
            finally:
                reopened.close()

    def test_no_match_returns_no_case(self):
        self.assertIsNone(search_similar_ticket_tool("My keyboard is sticky")["output"]["best_match"])

    def test_session_isolation_and_validation(self):
        one, two = TicketStore(), TicketStore()
        self.addCleanup(one.close)
        self.addCleanup(two.close)
        result = run_triage_agent("Invoice request", use_gemini=False)
        ticket_id = one.create("Invoice request", {}, result)
        with self.assertRaises(ValueError):
            one.update(ticket_id, 1, "Resolved", "   ")
        with self.assertRaises(ValueError):
            one.update(ticket_id, 1, "Invalid", "Note")
        self.assertEqual(one.get(ticket_id)["version"], 1)
        self.assertEqual(two.summaries(), [])
