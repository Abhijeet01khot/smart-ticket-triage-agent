"""Private workspace accounts. Provision credentials outside the web app."""
import getpass
import hashlib
import hmac
import json
import re
import secrets
from threading import Lock

from gemini_runtime import RequestLimits


def digest(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt),
                          n=32768, r=8, p=3, maxmem=64 * 1024**2, dklen=32).hex()


def account(role, password):
    if role not in ("admin", "agent") or not 15 <= len(password) <= 256:
        raise ValueError("Choose admin or agent and use a 15–256 character passphrase.")
    salt = secrets.token_hex(16)
    return {"role": role, "salt": salt, "hash": digest(password, salt)}


def accounts(raw):
    users = json.loads(raw or "{}")
    if not isinstance(users, dict):
        raise ValueError("Invalid account configuration.")
    for name, record in users.items():
        if (not re.fullmatch(r"[a-z0-9_.@-]{1,100}", name)
                or not isinstance(record, dict)
                or record.get("role") not in ("admin", "agent")
                or not re.fullmatch(r"[a-f0-9]{32}", str(record.get("salt")))
                or not re.fullmatch(r"[a-f0-9]{64}", str(record.get("hash")))):
            raise ValueError("Invalid account configuration.")
    return users


class LoginGate:
    def __init__(self):
        self.limits = RequestLimits(user_rpm=5, app_rpm=40)
        self.lock = Lock()

    def verify(self, users, name, password):
        if self.limits.reserve(name) or len(password) > 256:
            return False
        user = users.get(name)
        with self.lock:
            candidate = digest(password, user["salt"] if user else "0" * 32)
        return hmac.compare_digest(candidate, user["hash"] if user else "0" * 64) and bool(user)


if __name__ == "__main__":
    # The output contains salted hashes. Keep it in a private environment or Secrets.
    records = {}
    for role in ("admin", "agent"):
        name = input(f"{role.title()} username: ").strip().casefold()
        if name in records:
            raise SystemExit("Choose different usernames.")
        password = getpass.getpass("Passphrase (15–256 characters): ")
        if password != getpass.getpass("Repeat passphrase: "):
            raise SystemExit("Passphrases did not match.")
        records[name] = account(role, password)
    raw = json.dumps(records, separators=(",", ":"))
    accounts(raw)
    print(f"TICKET_USERS='{raw}'")
