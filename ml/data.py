"""Prepare text-only cases. Keep source labels distinct from project labels."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .fetch import RAW, ROOT, fetch

CATEGORIES = ("account", "billing", "delivery", "general", "refund", "technical")
PRIORITIES = ("P0", "P1", "P2")
SPLITS = ("train", "validation", "test")
BANK = {
    "account": "pin_blocked edit_personal_details why_verify_identity unable_to_verify_identity "
               "passcode_forgotten terminate_account change_pin verify_my_identity",
    "billing": "card_payment_wrong_exchange_rate extra_charge_on_statement card_payment_fee_charged "
               "pending_card_payment declined_card_payment transaction_charged_twice transfer_fee_charged "
               "failed_transfer pending_transfer declined_transfer",
    "delivery": "card_arrival card_delivery_estimate",
    "general": "age_limit country_support supported_cards_and_currencies atm_support card_acceptance",
    "refund": "request_refund Refund_not_showing_up",
    "technical": "virtual_card_not_working contactless_not_working card_not_working",
}
BITEXT = {
    "account": "create_account delete_account edit_account recover_password registration_problems switch_account",
    "billing": "check_invoice get_invoice payment_issue",
    "delivery": "delivery_options delivery_period track_order change_shipping_address set_up_shipping_address",
    "general": "contact_customer_service contact_human_agent complaint review newsletter_subscription",
    "refund": "check_refund_policy get_refund track_refund cancel_order",
}
# An external stress test only. These priorities belong to a different support team.
PROXY = {"Blocker": "P0", "Highest": "P1", "High": "P1", "Medium": "P2", "Low": "P2", "Lowest": "P2"}


@dataclass(frozen=True)
class Case:
    text: str
    source: str
    original_label: str
    group: str
    split: str
    category: str = ""
    priority: str = ""


def clean(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\{\{[^}]*\}\}|https?://\S+|\S+@\S+|(?:\+?\d[\d ().-]*){6,}", " ", text)
    return " ".join(re.findall(r"[^\W_]+", text))


def read(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, delimiter=delimiter)


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def public_cases(audit):
    bank = {i: cat for cat, labels in BANK.items() for i in labels.split()}
    for part in ("test", "train"):
        for row in read(RAW / "banking77" / f"{part}.csv"):
            audit["banking77_rows"] += 1
            intent = row["category"]
            if intent not in bank:
                audit["banking77_unmapped"] += 1
                continue
            text = clean(row["text"])
            group = key(text)
            split = part
            if part == "train" and int(group[:8], 16) % 5 == 0:
                split = "validation"
            yield Case(text, "banking77", intent, group, split, bank[intent])

    # Training only. Limit repetitive template families so they don't dominate.
    bitext = {i: cat for cat, labels in BITEXT.items() for i in labels.split()}
    pools = defaultdict(set)
    for row in read(RAW / "bitext.csv"):
        audit["bitext_rows"] += 1
        if row["intent"] in bitext:
            pools[row["intent"]].add(clean(row["instruction"]))
        else:
            audit["bitext_unmapped"] += 1
    for intent, texts in sorted(pools.items()):
        for text in sorted(texts, key=key)[:100]:
            yield Case(text, "bitext", intent, key(text), "train", bitext[intent])


def first_messages(utterances, issues):
    parts = defaultdict(list)
    for row in utterances:
        issue = row["issueid"]
        if issue not in issues:
            continue
        created, priority = issues[issue]
        if (row["comment_seq"] == "0" and row["author_role"] == "reporter"
                and row["is_private"] in {"0", "0.0"} and row["created"] == created
                and priority in PROXY):
            parts[issue].append((int(row["utr_seq"]), row["actionbody"]))
    for issue, fragments in parts.items():
        text = clean(" ".join(fragment for _, fragment in sorted(fragments)))
        if len(text.split()) >= 4:
            priority = issues[issue][1]
            yield Case(text, "helpdesk", priority, "helpdesk-" + issue, "external", priority=PROXY[priority])


def external_cases(audit):
    issues = {row["id"]: (row["issue_created"], row["issue_priority"])
              for row in read(RAW / "helpdesk/issues.csv")}
    audit["helpdesk_issues"] = len(issues)
    utterances = list(read(RAW / "helpdesk/sample_utterances.csv"))
    audit["helpdesk_utterances"] = len(utterances)
    audit["helpdesk_sample_issues"] = len({u["issueid"] for u in utterances})
    yield from first_messages(utterances, issues)


def scenarios():
    for number, row in enumerate(read(Path(__file__).with_name("scenarios.tsv"), "\t"), 1):
        for field in ("message", "paraphrase"):
            yield Case(clean(row[field]), "scenario", "", f"pair-{number}", row["split"],
                       row["category"], row["priority"])


def reviewed(path):
    proposed = {case.text: case for case in scenarios()}
    for line, row in enumerate(read(path), 2):
        if row["reviewed"].strip().lower() != "true":
            continue
        group, text = row["group_id"].strip(), clean(row["text"])
        if (not group or not text or row["category"] not in CATEGORIES
                or row["priority"] not in PRIORITIES or row["split"] not in SPLITS):
            raise ValueError(f"Invalid review on row {line}")
        if text in proposed or group.startswith("pair-"):
            original = proposed.get(text)
            if not original or (group, row["split"]) != (original.group, original.split):
                raise ValueError(f"Keep original scenario text, group and split on row {line}")
            yield Case(text, "scenario_reviewed", original.category + "/" + original.priority,
                       group, original.split, row["category"], row["priority"])
        else:
            yield Case(text, "reviewed", "", "review-" + key(group),
                       row["split"], row["category"], row["priority"])


def prepare(review_path=None):
    fetch()
    audit = Counter()
    cases = list(scenarios()) + list(public_cases(audit)) + list(external_cases(audit))
    if review_path:
        cases.extend(reviewed(review_path))
    # Reserve the app examples for a separate demo. Prefer held-out records to training duplicates.
    reserved = {clean(json.loads(p.read_text(encoding="utf-8"))["input"]["ticket_text"])
                for p in (ROOT / "examples").glob("example_*.json")}
    selected, groups = {}, {}
    rank = {"test": 0, "external": 1, "validation": 2, "train": 3}
    cases.sort(key=lambda r: (rank.get(r.split, 4), not r.source.endswith("reviewed")))
    for row in cases:
        if (row.split not in SPLITS and row.source != "helpdesk"
                or row.category not in CATEGORIES and row.source != "helpdesk"
                or row.priority not in PRIORITIES and row.source in {"reviewed", "scenario", "helpdesk"}):
            raise ValueError(f"Invalid split or label for {row.source} group {row.group}")
        if row.source in {"scenario", "reviewed", "scenario_reviewed"} and groups.setdefault(row.group, row.split) != row.split:
            raise ValueError("A group spans multiple splits")
        if not row.text or row.text in reserved or row.text in selected:
            audit["duplicates_empty_or_reserved"] += 1
            continue
        selected[row.text] = row
    out = ROOT / "data/processed"
    out.mkdir(exist_ok=True, parents=True)
    # Keep helpdesk conversations in memory only during the external check.
    with (out / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for row in selected.values():
            if row.source != "helpdesk":
                handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    return list(selected.values()), dict(audit)
