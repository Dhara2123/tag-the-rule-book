"""Score an agent's output against expected_output.jsonl.

Usage:  python score.py my_output.jsonl
Reports tag precision/recall/F1 (by term ID), abstain accuracy, new-term detection,
and a breakdown by case type from cases.csv.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

here = Path(__file__).parent
pred_path = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "expected_output.jsonl"

def load(p): return {o["provision_id"]: o for o in map(json.loads, open(p, encoding="utf-8"))}
gold, pred = load(here / "expected_output.jsonl"), load(pred_path)
case = {r["provision_id"]: r["case_type"] for r in csv.DictReader(open(here / "cases.csv"))}

def ids(o): return {t["term_id"] for t in o.get("tags", [])}
tp = fp = fn = 0
by_case = defaultdict(lambda: [0, 0, 0])
abst = {"tp": 0, "fp": 0, "fn": 0}
prop = {"tp": 0, "fp": 0, "fn": 0}
for pid, g in gold.items():
    p = pred.get(pid, {"tags": [], "new_term_proposals": [], "abstain": None})
    G, Pset = ids(g), ids(p)
    a, b, c = len(G & Pset), len(Pset - G), len(G - Pset)
    tp += a; fp += b; fn += c
    for i, v in enumerate((a, b, c)): by_case[case[pid]][i] += v
    ga, pa = g.get("abstain") is not None, p.get("abstain") is not None
    abst["tp"] += ga and pa; abst["fp"] += (not ga) and pa; abst["fn"] += ga and (not pa)
    gp, pp = bool(g.get("new_term_proposals")), bool(p.get("new_term_proposals"))
    prop["tp"] += gp and pp; prop["fp"] += (not gp) and pp; prop["fn"] += gp and (not pp)

def prf(tp, fp, fn):
    pr = tp / (tp + fp) if tp + fp else 1.0
    rc = tp / (tp + fn) if tp + fn else 1.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

print(f"Tags      precision {prf(tp,fp,fn)[0]:.2f}  recall {prf(tp,fp,fn)[1]:.2f}  F1 {prf(tp,fp,fn)[2]:.2f}")
print(f"Abstain   caught {abst['tp']}  missed {abst['fn']}  wrongly abstained {abst['fp']}")
print(f"New terms found {prop['tp']}  missed {prop['fn']}  wrongly proposed {prop['fp']}")
print("By case type (tag recall / precision):")
for k, (a, b, c) in sorted(by_case.items()):
    pr, rc, _ = prf(a, b, c); print(f"  {k:16s} recall {rc:.2f}  precision {pr:.2f}")
