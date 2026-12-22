"""Keep provider errors private, bound outbound requests and reuse decisions per session."""
import json
import random
import threading
import time
from collections import deque
from uuid import uuid4

ERROR_MESSAGES = {
    "local_ml": "Local ML could not classify this message.",
    "400": "Gemini rejected the request. Check the key, model and request configuration.",
    "401": "Gemini authentication failed. Check the API key.",
    "403": "Gemini denied access. Check project permissions and key restrictions.",
    "404": "The configured model or endpoint was unavailable.",
    "429": "Gemini rate or quota limit reached. Check the project's limits in AI Studio.",
    "499": "The Gemini request was cancelled.",
    "500": "Gemini encountered an internal error.",
    "502": "Gemini returned a gateway error.",
    "503": "Gemini is temporarily unavailable.",
    "504": "The Gemini gateway timed out.",
    "timeout": "The request exceeded the local timeout.",
    "network": "Could not connect to Gemini.",
    "invalid": "Gemini returned an incomplete or invalid decision.",
    "sdk": "Install the project dependencies to enable Gemini.",
    "user_limit": "The local request limit for this user or session was reached.",
    "app_limit": "The app's request limit was reached.",
    "cooldown": "Gemini requests are paused after a rate or quota error.",
    "unknown": "The Gemini request failed unexpectedly.",
}
TRANSIENT = {"500", "502", "503", "504", "timeout", "network"}


def error_code(exc):
    code = str(getattr(exc, "code", ""))
    if code in ERROR_MESSAGES:
        return code
    if isinstance(exc, ImportError):
        return "sdk"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ValueError):
        return "invalid"
    if isinstance(exc, ConnectionError):
        return "network"
    # The SDK uses httpx for synchronous requests.
    if type(exc).__module__.startswith("httpx"):
        return "timeout" if "Timeout" in type(exc).__name__ else "network"
    return "unknown"


class RequestLimits:
    """One rolling window per server process. No ticket text or API keys."""
    def __init__(self, user_rpm=5, app_rpm=10):
        self.user_rpm = user_rpm
        self.app_rpm = app_rpm
        self.calls = deque()
        self.pause_until = 0
        self.lock = threading.Lock()

    def reserve(self, user):
        with self.lock:
            now = time.monotonic()
            while self.calls and self.calls[0][0] <= now - 60:
                self.calls.popleft()
            if now < self.pause_until:
                return "cooldown"
            if sum(owner == user for _, owner in self.calls) >= self.user_rpm:
                return "user_limit"
            if len(self.calls) >= self.app_rpm:
                return "app_limit"
            self.calls.append((now, user))
            return None

    def pause(self, seconds):
        with self.lock:
            self.pause_until = max(self.pause_until, time.monotonic() + seconds)


def new_usage(mode):
    return {
        "mode": mode, "route": "Local", "attempts": 0, "errors": [],
        "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "total_tokens": 0,
    }


def record_tokens(usage, response):
    info = response.usage_metadata
    for key, field in (
        ("input_tokens", "prompt_token_count"), ("output_tokens", "candidates_token_count"),
        ("thinking_tokens", "thoughts_token_count"), ("total_tokens", "total_token_count"),
    ):
        usage[key] = getattr(info, field, None)
    if info is not None and usage["thinking_tokens"] is None:
        usage["thinking_tokens"] = 0


class GeminiSession:
    """Only the limiter is shared. Cache validated decisions for 10 minutes."""
    def __init__(self, limits=None, user=None):
        self.limits = limits or RequestLimits()
        self.user = user or uuid4().hex
        self.cache = {}

    def decide(self, model, message, metadata, usage, generate):
        key = (model, message, json.dumps(metadata, sort_keys=True, ensure_ascii=False))
        now = time.monotonic()
        self.cache = {k: v for k, v in self.cache.items() if v[0] > now}
        if key in self.cache:
            usage["route"] = "Cache"
            return self.cache[key][1].copy()

        deadline = now + 40
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining < 1:
                break
            denied = self.limits.reserve(self.user)
            if denied:
                usage["errors"].append(denied)
                break
            usage["attempts"] += 1
            # Missing provider metrics are unknown, never a measured zero.
            for field in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens"):
                usage[field] = None
            try:
                decision = generate(min(int(remaining * 1000), 25000))
            except Exception as exc:
                code = error_code(exc)
                usage["errors"].append(code)
                header = getattr(getattr(exc, "response", None), "headers", {}).get("retry-after", "")
                retry_after = int(header) if header.isdigit() and len(header) < 8 else 0
                if code == "429":
                    self.limits.pause(max(60, retry_after))
                if code not in TRANSIENT or attempt == 2:
                    break
                delay = max(retry_after, 2 ** attempt + random.uniform(0, 0.25))
                if time.monotonic() + delay + 1 >= deadline or delay > 5:
                    break
                time.sleep(delay)
            else:
                usage["route"] = "Gemini"
                if len(self.cache) >= 64:
                    del self.cache[next(iter(self.cache))]
                self.cache[key] = (time.monotonic() + 600, decision.copy())
                return decision
        usage["route"] = "Fallback"
        return None
