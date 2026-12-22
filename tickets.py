"""Ticket storage with immutable original decisions and versioned updates."""
import json
import sqlite3
from datetime import datetime, timezone

from ml.data import CATEGORIES, PRIORITIES

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None


class StorageUnavailable(Exception):
    pass


STORAGE_ERRORS = (StorageUnavailable, sqlite3.Error) + ((psycopg.Error,) if psycopg else ())

STATUSES = ("Open", "Needs review", "In progress", "Resolved")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TicketStore:
    def __init__(self, path=":memory:", *, actor="demo", role="admin", postgres_url=""):
        self.actor, self.role = actor, role
        self.postgres = bool(postgres_url)
        if self.postgres:
            if not psycopg:
                raise StorageUnavailable()
            self.db = psycopg.connect(postgres_url, row_factory=dict_row, autocommit=True,
                                      sslmode="require", connect_timeout=8, prepare_threshold=None)
        else:
            self.db = sqlite3.connect(path, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys=ON")
        try:
            self.initialize()
        except Exception:
            self.close()
            raise

    def execute(self, sql, args=()):
        return self.db.execute(sql.replace("?", "%s") if self.postgres else sql, args)

    def transaction(self):
        return self.db.transaction() if self.postgres else self.db

    def initialize(self):
        definition = """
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
            CREATE TABLE IF NOT EXISTS responses (
                ticket_id INTEGER PRIMARY KEY REFERENCES tickets(id),
                responded TEXT NOT NULL, actor TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reviews (
                ticket_id INTEGER PRIMARY KEY REFERENCES tickets(id),
                category TEXT NOT NULL, priority TEXT NOT NULL,
                approved INTEGER NOT NULL, actor TEXT NOT NULL, changed TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS drafts (
                ticket_id INTEGER NOT NULL REFERENCES tickets(id),
                version INTEGER NOT NULL, changed TEXT NOT NULL,
                category TEXT NOT NULL, priority TEXT NOT NULL,
                body TEXT NOT NULL, metrics TEXT NOT NULL,
                PRIMARY KEY (ticket_id, version)
            );
        """
        with self.transaction():
            if self.postgres:
                self.execute("SET search_path TO smart_ticket")
                # A pre-provisioned deployment can run with data access only.
                existing = self.execute("""
                    SELECT count(*) AS found FROM information_schema.tables
                    WHERE table_schema='smart_ticket'
                    AND table_name IN ('tickets', 'activity', 'responses', 'reviews', 'drafts')
                """).fetchone()
                if existing["found"] == 5:
                    return
                self.execute("CREATE SCHEMA IF NOT EXISTS smart_ticket")
                definition = definition.replace("id INTEGER PRIMARY KEY,", "id SERIAL PRIMARY KEY,")
            for statement in definition.split(";"):
                if statement.strip():
                    self.execute(statement)

    def create(self, message, metadata, result):
        if not message.strip():
            raise ValueError("Enter a ticket message.")
        status = "Needs review" if result["next_tool"] == "human_escalation_tool" else "Open"
        now = timestamp()
        with self.transaction():
            ticket_id = self.execute(
                """INSERT INTO tickets
                (created, message, metadata, category, priority, decision, status)
                VALUES (?, ?, ?, ?, ?, ?, ?) RETURNING id""",
                (now, message.strip(), json.dumps(metadata), result["category"],
                 result["priority"], json.dumps(result), status),
            ).fetchone()["id"]
            self.execute("INSERT INTO activity VALUES (?, 1, ?, ?, ?)",
                            (ticket_id, now, status, f"Ticket created by {self.actor}"))
        return ticket_id

    def summaries(self):
        rows = self.execute("""
            SELECT t.id, t.created, t.message, t.category, t.priority, t.status, r.responded,
                   (SELECT a.changed FROM activity a WHERE a.ticket_id=t.id AND a.status='Resolved'
                    AND EXISTS (SELECT 1 FROM activity p WHERE p.ticket_id=t.id
                                AND p.version=a.version-1 AND p.status<>'Resolved')
                    ORDER BY a.version DESC LIMIT 1) AS resolved
            FROM tickets t LEFT JOIN responses r ON t.id=r.ticket_id ORDER BY t.id DESC
        """)
        return [dict(row) for row in rows]

    def usage_history(self):
        """Older tickets have no metrics. Never include message content in this view."""
        self.require_admin()
        rows = self.execute("SELECT id, created, decision FROM tickets ORDER BY id DESC")
        history = [
            {"id": row["id"], "created": row["created"], **usage}
            for row in rows if (usage := json.loads(row["decision"]).get("usage"))
        ]

        for row in self.execute("SELECT ticket_id, changed, metrics FROM drafts ORDER BY version DESC"):
            history.append({"id": row["ticket_id"], "created": row["changed"], **json.loads(row["metrics"])})
        return sorted(history, key=lambda r: r["created"], reverse=True)

    def get(self, ticket_id):
        row = self.execute("SELECT t.*,r.responded FROM tickets t LEFT JOIN responses r ON r.ticket_id=t.id WHERE t.id=?", (ticket_id,)).fetchone()
        if row is None:
            raise KeyError(ticket_id)
        ticket = dict(row)
        for field in ("metadata", "decision"):
            ticket[field] = json.loads(ticket[field])
        ticket["activity"] = [dict(event) for event in self.execute(
            "SELECT changed, status, note FROM activity WHERE ticket_id = ? ORDER BY version DESC",
            (ticket_id,),
        )]
        review = self.execute("SELECT * FROM reviews WHERE ticket_id=?", (ticket_id,)).fetchone()
        ticket["review"] = dict(review) if review else None
        draft = self.execute("""SELECT body FROM drafts WHERE ticket_id=? AND category=? AND priority=?
                                AND body<>'' ORDER BY version DESC LIMIT 1""",
                             (ticket_id, ticket["category"], ticket["priority"])).fetchone()
        ticket["draft"] = draft["body"] if draft else None
        return ticket

    def require_admin(self):
        if self.role != "admin":
            raise PermissionError("Administrator access required.")

    def approved(self):
        rows = self.execute("""SELECT t.id, t.message, r.category, r.priority FROM tickets t
                               JOIN reviews r ON r.ticket_id=t.id WHERE r.approved=1 ORDER BY t.id DESC""")
        return [dict(r) for r in rows]

    def review(self, ticket_id, version, category, priority, approved=True):
        self.require_admin()
        if category not in CATEGORIES or priority not in PRIORITIES:
            raise ValueError("Choose a valid category and priority.")
        with self.transaction():
            ticket = self.get(ticket_id)
            if ticket["decision"]["priority"] == "P0" and priority != "P0":
                raise ValueError("Keep critical tickets at P0. Resolve the incident after review.")
            action = "Approved for learning" if approved else "Excluded from learning"
            self._event(ticket_id, version, ticket["status"], f"{action} · {category} / {priority}")
            self.execute("UPDATE tickets SET category=?, priority=? WHERE id=?", (category, priority, ticket_id))
            self.execute("DELETE FROM reviews WHERE ticket_id=?", (ticket_id,))
            self.execute("INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)",
                         (ticket_id, category, priority, int(approved), self.actor, timestamp()))

    def record_response(self, ticket_id, version):
        with self.transaction():
            ticket = self.get(ticket_id)
            if ticket["responded"]:
                raise ValueError("A first response has already been recorded.")
            self._event(ticket_id, version, ticket["status"], "First customer response recorded")
            self.execute("INSERT INTO responses VALUES (?, ?, ?)", (ticket_id, timestamp(), self.actor))

    def save_draft(self, ticket, body, usage):
        with self.transaction():
            self._event(ticket["id"], ticket["version"], ticket["status"],
                        "AI draft saved" if body else "AI draft unavailable")
            self.execute("INSERT INTO drafts VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (ticket["id"], ticket["version"]+1, timestamp(), ticket["category"],
                          ticket["priority"], body, json.dumps(usage)))

    def update(self, ticket_id, version, status, note):
        if status not in STATUSES:
            raise ValueError("Unknown status.")
        if not note.strip():
            raise ValueError("Add a note describing the update.")
        with self.transaction():
            self._event(ticket_id, version, status, note.strip())

    def _event(self, ticket_id, version, status, note):
        changed = self.execute(
            "UPDATE tickets SET status = ?, version = version + 1 WHERE id = ? AND version = ?",
            (status, ticket_id, version),
        )
        if not changed.rowcount:
            raise ValueError("Someone else updated this ticket. Refresh before trying again.")
        self.execute("INSERT INTO activity VALUES (?, ?, ?, ?, ?)",
                     (ticket_id, version + 1, timestamp(), status, f"{self.actor} · {note}"))

    def close(self):
        self.db.close()
