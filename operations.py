"""First-response service levels, lifecycle metrics and local sentiment signals."""
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import mean
from zoneinfo import ZoneInfo

from tools import POLICY_KNOWLEDGE_BASE

OFFICE = ZoneInfo("Asia/Kolkata")


def sentiment(message):
    text = message.casefold()
    if re.search(r"\b(angry|frustrat\w*|upset|furious|unacceptable|terrible|disappoint\w*|not happy|worst|awful)\b", text):
        return "Frustrated"
    if re.search(r"\b(worr\w+|scared|panic\w*|anxious|concerned)\b", text):
        return "Concerned"
    if re.search(r"\b(thank\w*|happy|great|excellent|appreciate)\b", text):
        return "Positive"
    return "Neutral"


def deadline(created, category):
    remaining = timedelta(hours=POLICY_KNOWLEDGE_BASE[category]["hours"])
    clock = created.astimezone(OFFICE)
    while True:
        start = clock.replace(hour=9, minute=0, second=0, microsecond=0)
        end = start + timedelta(hours=8)
        if clock.weekday() < 5 and clock < end:
            clock = max(start, clock)
            if clock + remaining <= end:
                return (clock + remaining).astimezone(timezone.utc)
            remaining -= end - clock
        clock = start + timedelta(days=1)


def service_level(row, now):
    due = deadline(datetime.fromisoformat(row["created"]), row["category"])
    if row.get("responded"):
        status = "Met" if datetime.fromisoformat(row["responded"]) <= due else "Late"
    else:
        status = "Overdue" if now > due else "Pending"
    return due, status


def analytics(rows, now):
    states, created, closed = Counter(), Counter(), Counter()
    durations, pending = [], []
    for row in rows:
        start = datetime.fromisoformat(row["created"])
        created[start.astimezone(OFFICE).date()] += 1
        due, state = service_level(row, now)
        states[state] += 1
        if state in ("Pending", "Overdue"):
            pending.append({"Ticket": f"TKT-{row['id']:05d}", "Priority": row["priority"],
                            "First reply": state, "Due (IST)": due.astimezone(OFFICE).strftime("%Y-%m-%d %H:%M")})
        if row["status"] == "Resolved" and row["resolved"]:
            end = datetime.fromisoformat(row["resolved"])
            closed[end.astimezone(OFFICE).date()] += 1
            durations.append((end - start).total_seconds() / 3600)
    today = now.astimezone(OFFICE).date()
    days = [today - timedelta(days=i) for i in reversed(range(30))]
    return {
        "states": states, "mean_hours": mean(durations) if durations else None,
        "pending": sorted(pending, key=lambda x: x["Due (IST)"]),
        "trend": [{"Date": day.isoformat(), "Created": created[day], "Resolved": closed[day]} for day in days],
    }
