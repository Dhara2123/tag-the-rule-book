"""Check an agent's output against the rules in the challenge brief.

Usage:  python validate.py [output.jsonl]
Defaults to expected_output.jsonl, so you can confirm the sample data is consistent.
Rules checked: valid JSON, term IDs exist, evidence is copied word for word,
confidence is 0-1, proposals are complete with a real parent and no duplicate label,
abstain has a reason.
"""
import csv, json, sys
from pathlib import Path

here = Path(__file__).parent
out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "expected_output.jsonl"

terms = {r["id"]: r for r in csv.DictReader(open(here / "taxonomy.csv", encoding="utf-8"))}
labels = {r["label"].strip().lower() for r in terms.values()}
provs = {}
for line in open(here / "provisions.jsonl", encoding="utf-8"):
    p = json.loads(line); provs[p["provision_id"]] = p

errors, stats = [], {"tags": 0, "proposals": 0, "abstains": 0, "provisions": 0}

for n, line in enumerate(open(out_path, encoding="utf-8"), 1):
    try:
        o = json.loads(line)
    except json.JSONDecodeError as e:
        errors.append(f"line {n}: not valid JSON ({e})"); continue
    pid = o.get("provision_id")
    if pid not in provs:
        errors.append(f"line {n}: unknown provision_id {pid!r}"); continue
    text = provs[pid]["text"]; stats["provisions"] += 1
    for t in o.get("tags", []):
        stats["tags"] += 1
        if t.get("term_id") not in terms: errors.append(f"{pid}: invented term ID {t.get('term_id')!r}")
        if not isinstance(t.get("confidence"), (int, float)) or not 0 <= t["confidence"] <= 1:
            errors.append(f"{pid}: confidence must be a number from 0 to 1")
        if t.get("evidence", "") not in text or not t.get("evidence"):
            errors.append(f"{pid}: evidence is not copied word for word: {t.get('evidence')!r}")
    for q in o.get("new_term_proposals", []):
        stats["proposals"] += 1
        for k in ("label", "parent_term_id", "rationale", "evidence"):
            if not q.get(k): errors.append(f"{pid}: proposal missing {k}")
        if q.get("parent_term_id") and q["parent_term_id"] not in terms:
            errors.append(f"{pid}: proposal parent {q['parent_term_id']!r} not in taxonomy")
        if q.get("label", "").strip().lower() in labels:
            errors.append(f"{pid}: proposed label {q['label']!r} already exists in the taxonomy")
        if q.get("evidence") and q["evidence"] not in text:
            errors.append(f"{pid}: proposal evidence is not copied word for word")
    a = o.get("abstain")
    if a is not None:
        stats["abstains"] += 1
        if not a.get("reason"): errors.append(f"{pid}: abstain needs a reason")

print(stats)
print("PASS" if not errors else f"{len(errors)} problem(s):")
for e in errors: print(" -", e)
sys.exit(1 if errors else 0)
