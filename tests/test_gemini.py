"""Use the installed Google SDK with a fake HTTP transport. Never use live credentials."""
import json
import unittest
from unittest.mock import patch

import httpx

import agent
from gemini_runtime import GeminiSession, RequestLimits

DECISION = {
    "category": "technical", "priority": "P1", "confidence": 0.88,
    "next_tool": "search_similar_ticket_tool", "reasoning": "Crash", "why": "Check logs.",
}


def reply(request, status=200, text=None):
    payload = {
        "candidates": [{"content": {"role": "model", "parts": [
            {"text": json.dumps(DECISION) if text is None else text}
        ]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 64,
                          "thoughtsTokenCount": 12, "totalTokenCount": 226},
    } if status == 200 else {"error": {"code": status, "message": "private diagnostic"}}
    return httpx.Response(status, json=payload, request=request)


class GeminiTests(unittest.TestCase):
    def setUp(self):
        self.session = GeminiSession()
        self.enterContext(patch.object(agent, "GEMINI_API_KEY", "fake-credential"))
        self.send = self.enterContext(patch.object(httpx.Client, "send"))
        self.sleep = self.enterContext(patch("gemini_runtime.time.sleep"))
        self.respond(200)

    def respond(self, *codes):
        statuses = iter(codes)
        self.send.side_effect = lambda request, **kw: reply(request, next(statuses))

    def triage(self, text="Unexpected app failure", **kwargs):
        kwargs.setdefault("session", self.session)
        return agent.run_triage_agent(text, **kwargs)

    def test_sdk_request_schema_and_usage(self):
        result = self.triage()
        self.assertEqual(result["usage"]["route"], "Gemini", result["usage"])
        self.assertEqual(self.send.call_count, 1)
        request = self.send.call_args.args[0]
        config = json.loads(request.content)["generationConfig"]
        self.assertEqual(config["responseMimeType"], "application/json")
        self.assertIn("priority", config["responseJsonSchema"]["required"])
        self.assertEqual(request.extensions["timeout"]["read"], 25)
        self.assertEqual(result["usage"]["total_tokens"], 226)
        self.assertEqual(result["usage"]["thinking_tokens"], 12)
        self.assertNotIn("fake-credential", json.dumps(result))

    @patch.object(agent, "load_models", return_value={})
    @patch.object(agent, "predict_labels", return_value={"category": "account", "priority": "P2"})
    def test_auto_local_and_critical(self, predict, load):
        result = self.triage("Please update my phone number", mode="Auto")
        self.assertEqual(result["usage"]["route"], "Local ML")
        self.assertEqual(result["next_tool"], "human_escalation_tool")
        self.assertEqual(result["usage"]["attempts"], 0)
        self.assertEqual(self.triage("Complete outage", mode="Auto")["priority"], "P0")
        predict.return_value = {"category": "billing", "priority": "P0"}
        self.assertEqual(self.triage("Payment failed", mode="Auto")["priority"], "P0")
        self.triage(mode="Local")
        self.send.assert_not_called()
        self.assertEqual(predict.call_count, 3)
        predict.return_value = {"category": "general", "priority": "P2"}
        self.assertEqual(self.triage(mode="Auto")["usage"]["route"], "Gemini")

    @patch.object(agent, "load_models", return_value={})
    @patch.object(agent, "predict_labels")
    def test_auto_routes_repeated_and_mixed_issues_to_gemini(self, predict, load):
        self.respond(200, 200)
        predict.return_value = {"category": "general", "priority": "P2"}
        self.triage("What are your plans and pricing?", mode="Auto")
        self.send.assert_not_called()
        predict.return_value = {"category": "billing", "priority": "P1"}
        self.triage("My payment failed", mode="Auto", metadata={"previous_tickets": 2})
        self.triage("My payment failed and the app crashed", mode="Auto")
        self.assertEqual(self.send.call_count, 2)

    @patch.object(agent, "load_models", return_value={})
    @patch.object(agent, "predict_labels", return_value={"category": "delivery", "priority": "P1"})
    def test_auto_disagreement_cache_and_offline(self, predict, load):
        message = "Please update my phone number"
        result = self.triage(message, mode="Auto")
        self.assertEqual(result["usage"]["route"], "Gemini")
        self.assertIn("disagree", result["usage"]["auto_reason"])
        self.assertEqual(self.triage(message, mode="Auto")["usage"]["route"], "Cache")
        with patch.object(agent, "GEMINI_API_KEY", ""):
            result = self.triage(message, mode="Auto")
            self.assertEqual(result["usage"]["route"], "Local ML")
        self.assertEqual(self.triage(message, mode="Auto", use_gemini=False)["usage"]["attempts"], 0)
        self.send.assert_called_once()

    @patch.object(agent, "load_models", side_effect=agent.ModelUnavailable())
    def test_auto_model_failure_stays_local(self, load):
        result = self.triage(mode="Auto")
        self.assertEqual(result["usage"]["errors"], ["local_ml"])
        self.assertEqual(result["next_tool"], "human_escalation_tool")
        self.send.assert_not_called()

    def test_do_not_retry_past_the_deadline(self):
        def unavailable(request, **kwargs):
            response = reply(request, 503)
            response.headers["retry-after"] = "120"
            return response

        self.send.side_effect = unavailable
        result = self.triage()
        self.assertEqual(result["usage"]["errors"], ["503"])
        self.sleep.assert_not_called()
        self.send.assert_called_once()

    def test_override_critical(self):
        self.assertEqual(self.triage("My account was hacked")["priority"], "P0")
        self.assertEqual(self.triage("My account was hacked")["next_tool"], "human_escalation_tool")

    def test_cache_isolation_expiry_and_metadata(self):
        self.respond(200, 200, 200, 200)
        self.triage()
        cached = self.triage()["usage"]
        self.assertEqual((cached["route"], cached["attempts"], cached["total_tokens"]), ("Cache", 0, 0))
        self.triage(metadata={"previous_tickets": 3})
        self.triage(session=GeminiSession())
        with patch("gemini_runtime.time.monotonic", return_value=10**12):
            self.triage()
        self.assertEqual(self.send.call_count, 4)

    def test_retry_service_failure_and_timeout_then_success(self):
        self.respond(503, 504, 200)
        usage = self.triage()["usage"]
        self.assertEqual(usage["errors"], ["503", "504"])
        self.assertEqual((usage["attempts"], usage["route"]), (3, "Gemini"))
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertGreater(self.sleep.call_args_list[1].args[0], self.sleep.call_args_list[0].args[0])

    def test_quota_error_pauses_calls(self):
        self.respond(429)
        result = self.triage()
        self.assertEqual(result["usage"]["errors"], ["429"])
        self.assertEqual(self.triage()["usage"]["errors"], ["cooldown"])
        self.assertEqual(result["next_tool"], "human_escalation_tool")
        self.assertNotIn("private diagnostic", json.dumps(result))
        self.send.assert_called_once()
        self.sleep.assert_not_called()

    def test_auth_failure_and_invalid_output_are_not_cached(self):
        self.respond(403)
        self.assertEqual(self.triage()["usage"]["errors"], ["403"])
        self.send.side_effect = lambda request, **kw: reply(request, text="bad json")
        usage = self.triage()["usage"]
        self.assertEqual(usage["errors"], ["invalid"])
        self.assertEqual(usage["total_tokens"], 226)
        self.sleep.assert_not_called()

    def test_timeout_budget_and_limit(self):
        self.send.side_effect = httpx.ReadTimeout("sensitive")
        self.session = GeminiSession(RequestLimits(user_rpm=2))
        usage = self.triage()["usage"]
        self.assertEqual(usage["errors"], ["timeout", "timeout", "user_limit"])
        self.assertIsNone(usage["total_tokens"])
        self.assertEqual(self.send.call_count, 2)

    def test_shared_user_and_server_limit_reset(self):
        limits = RequestLimits(user_rpm=1, app_rpm=2)
        with patch("gemini_runtime.time.monotonic", return_value=10):
            self.assertIsNone(limits.reserve("first"))
            self.assertEqual(limits.reserve("first"), "user_limit")
            self.assertIsNone(limits.reserve("second"))
            self.assertEqual(limits.reserve("third"), "app_limit")
        with patch("gemini_runtime.time.monotonic", return_value=70):
            self.assertIsNone(limits.reserve("first"))
