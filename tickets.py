"""SQLite ticket store. Each Streamlit session owns its connection."""
import json
import sqlite3
from datetime import datetime, timezone

STATUSES = ("Open", "Needs review", "In progress", "Resolved")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TicketStore:
    def __init__(self, path=":memory:"):
        # A Streamlit rerun can move a session to another script thread.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY,
                created TEXT NOT NULL,
                message TEXT NOT NULL,
                metadata TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                decision TEXT NOT NULL,
                status TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS activity (
                ticket_id INTEGER NOT NULL REFERENCES tickets(id),
                version INTEGER NOT NULL,
                changed TEXT NOT NULL,
                status TEXT NOT NULL,
                note TEXT NOT NULL,
                PRIMARY KEY (ticket_id, version)
            );
        """)

    def create(self, message, metadata, result):
        if not message.strip():
            raise ValueError("Enter a ticket message.")
        status = "Needs review" if result["next_tool"] == "human_escalation_tool" else "Open"
        now = timestamp()
        with self.db:
            ticket_id = self.db.execute(
                """INSERT INTO tickets
                (created, message, metadata, category, priority, decision, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (now, message.strip(), json.dumps(metadata), result["category"],
                 result["priority"], json.dumps(result), status),
            ).lastrowid
            self.db.execute("INSERT INTO activity VALUES (?, 1, ?, ?, ?)",
                            (ticket_id, now, status, "Ticket created"))
        return ticket_id

    def summaries(self):
        rows = self.db.execute("""
            SELECT id, created, message, category, priority, status
            FROM tickets ORDER BY id DESC
        """)
        return [dict(row) for row in rows]

    def usage_history(self):
        """Older tickets have no metrics. Never include message content in this view."""
        rows = self.db.execute("SELECT id, created, decision FROM tickets ORDER BY id DESC")
        return [
            {"id": row["id"], "created": row["created"], **usage}
            for row in rows if (usage := json.loads(row["decision"]).get("usage"))
        ]

    def get(self, ticket_id):
        row = self.db.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        if row is None:
            raise KeyError(ticket_id)
        ticket = dict(row)
        for field in ("metadata", "decision"):
            ticket[field] = json.loads(ticket[field])
        ticket["activity"] = [dict(event) for event in self.db.execute(
            "SELECT changed, status, note FROM activity WHERE ticket_id = ? ORDER BY version DESC",
            (ticket_id,),
        )]
        return ticket

    def update(self, ticket_id, version, status, note):
        if status not in STATUSES:
            raise ValueError("Unknown status.")
        if not note.strip():
            raise ValueError("Add a note describing the update.")
        with self.db:
            changed = self.db.execute(
                "UPDATE tickets SET status = ?, version = version + 1 WHERE id = ? AND version = ?",
                (status, ticket_id, version),
            )
            if not changed.rowcount:
                raise ValueError("Someone else updated this ticket. Refresh before trying again.")
            self.db.execute("INSERT INTO activity VALUES (?, ?, ?, ?, ?)",
                            (ticket_id, version + 1, timestamp(), status, note.strip()))

    def close(self):
        self.db.close()
