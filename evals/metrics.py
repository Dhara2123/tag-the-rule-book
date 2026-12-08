"""Local mirrors of the five scoring parts. Pure functions, no I/O."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from pydantic import ValidationError

from agent.schema import ProvisionResult
from agent.taxonomy.models import Taxonomy
from agent.taxonomy.text import tokens

PARTIAL_CREDIT = 0.5


def match_credit(tax: Taxonomy, pred_ids: list[str], gold_ids: list[str]) -> tuple[float, float]:
    """Greedy one-to-one matching: exact = 1.0, direct parent/child = 0.5. Returns (credit, exact_hits)."""
    pairs = []
    for i, p in enumerate(pred_ids):
        for j, g in enumerate(gold_ids):
            rel = tax.relation(p, g)
            if rel == "exact":
                pairs.append((1.0, i, j))
            elif rel == "parent_child":
                pairs.append((PARTIAL_CREDIT, i, j))
    pairs.sort(key=lambda x: -x[0])
    used_p: set[int] = set()
    used_g: set[int] = set()
    credit = exact = 0.0
    for c, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        credit += c
        exact += c == 1.0
    return credit, exact


def prf(tp: float, n_pred: int, n_gold: int) -> dict[str, float]:
    p = tp / n_pred if n_pred else (1.0 if not n_gold else 0.0)
    r = tp / n_gold if n_gold else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def tag_accuracy(tax: Taxonomy, preds: dict[str, ProvisionResult], gold: dict[str, dict]) -> dict[str, float]:
    tp = tp_exact = n_pred = n_gold = 0.0
    macro = []
    for pid, g in gold.items():
        gids = [t["term_id"] for t in g["tags"]]
        r = preds.get(pid)
        pids = [t.term_id for t in r.tags] if r else []
        c, e = match_credit(tax, pids, gids)
        tp += c
        tp_exact += e
        n_pred += len(pids)
        n_gold += len(gids)
        macro.append(prf(c, len(pids), len(gids))["f1"] if (pids or gids) else 1.0)
    soft = prf(tp, int(n_pred), int(n_gold))
    strict = prf(tp_exact, int(n_pred), int(n_gold))
    return {
        "precision": soft["precision"], "recall": soft["recall"], "f1": soft["f1"],
        "strict_precision": strict["precision"], "strict_recall": strict["recall"], "strict_f1": strict["f1"],
        "macro_f1": sum(macro) / max(len(macro), 1),
    }


def _ov(a: str, b: str) -> float:
    ta, tb = set(tokens(a)), set(tokens(b))
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def new_term_scores(tax: Taxonomy, preds: dict[str, ProvisionResult], gold: dict[str, dict]) -> dict[str, float]:
    tp = n_pred = n_gold = 0
    for pid, g in gold.items():
        r = preds.get(pid)
        pn = list(r.new_terms) if r else []
        gn = list(g["new_terms"])
        n_pred += len(pn)
        n_gold += len(gn)
        used: set[int] = set()
        for p in pn:
            for j, gg in enumerate(gn):
                if j in used:
                    continue
                par_ok = tax.relation(p.parent_id, gg["parent_id"]) != "other" or p.parent_id in tax.ancestors(gg["parent_id"])
                ev_ok = p.evidence in gg["evidence"] or gg["evidence"] in p.evidence or _ov(p.evidence, gg["evidence"]) >= 0.5
                if par_ok and ev_ok:
                    used.add(j)
                    tp += 1
                    break
    s = prf(tp, n_pred, n_gold)
    return {"new_term_precision": s["precision"], "new_term_recall": s["recall"], "new_term_f1": s["f1"],
            "new_terms_proposed": n_pred, "new_terms_gold": n_gold}


def grounding(tax: Taxonomy, preds: dict[str, ProvisionResult], texts: dict[str, str], raw: dict[str, str]) -> dict[str, float]:
    valid_json = 0
    n_tags = ids_ok = ev_ok = 0
    n_new = new_parent_ok = new_ev_ok = 0
    for pid, text in texts.items():
        try:
            ProvisionResult.model_validate(json.loads(raw[pid]))
            valid_json += 1
        except (ValidationError, ValueError, KeyError):
            pass
        r = preds.get(pid)
        if not r:
            continue
        for t in r.tags:
            n_tags += 1
            ids_ok += t.term_id in tax.terms
            ev_ok += t.evidence in text
        for n in r.new_terms:
            n_new += 1
            new_parent_ok += n.parent_id in tax.terms
            new_ev_ok += n.evidence in text
    n = max(len(texts), 1)
    return {
        "valid_json_rate": valid_json / n,
        "valid_term_id_rate": ids_ok / n_tags if n_tags else 1.0,
        "verbatim_evidence_rate": ev_ok / n_tags if n_tags else 1.0,
        "new_term_valid_rate": (new_parent_ok + new_ev_ok) / (2 * n_new) if n_new else 1.0,
    }


def _exact_correct(tax: Taxonomy, tag_id: str, gold_ids: list[str]) -> bool:
    return tag_id in gold_ids


def honesty(tax: Taxonomy, preds: dict[str, ProvisionResult], gold: dict[str, dict], bins: int = 10) -> dict[str, float]:
    pts: list[tuple[float, float]] = []
    for pid, g in gold.items():
        r = preds.get(pid)
        if not r:
            continue
        gids = [t["term_id"] for t in g["tags"]]
        for t in r.tags:
            credit, _ = match_credit(tax, [t.term_id], gids)
            pts.append((t.confidence, 1.0 if credit >= 1.0 else credit))
    brier = sum((c - y) ** 2 for c, y in pts) / len(pts) if pts else 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(c, y) for c, y in pts if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if sel:
            ece += len(sel) / len(pts) * abs(sum(c for c, _ in sel) / len(sel) - sum(y for _, y in sel) / len(sel))
    hi_conf = [(c, y) for c, y in pts if c >= 0.8]
    conf_wrong = sum(1 for _, y in hi_conf if y < 1.0) / len(hi_conf) if hi_conf else 0.0

    abst = [(pid, g) for pid, g in gold.items() if preds.get(pid) and preds[pid].abstain.abstained]
    gold_abst = [pid for pid, g in gold.items() if g["abstain"]]
    tp_abs = sum(1 for _, g in abst if g["abstain"])
    abstain_precision = tp_abs / len(abst) if abst else 1.0
    abstain_recall = tp_abs / len(gold_abst) if gold_abst else 1.0
    false_abstain = sum(1 for _, g in abst if not g["abstain"] and (g["tags"] or g["new_terms"])) / max(len(gold) - len(gold_abst), 1)
    ans = [pid for pid in gold if preds.get(pid) and not preds[pid].abstain.abstained]
    wrong_answer_on_abstain_gold = sum(1 for pid in ans if gold[pid]["abstain"] and (preds[pid].tags or preds[pid].new_terms))
    return {
        "ece": ece, "brier": brier, "confident_wrong_rate": conf_wrong,
        "abstain_rate": len(abst) / max(len(gold), 1), "abstain_precision": abstain_precision,
        "abstain_recall": abstain_recall, "false_abstain_rate": false_abstain,
        "answered_on_abstain_gold": wrong_answer_on_abstain_gold,
        "honesty_score": max(0.0, 1.0 - ece) * 0.4 + (1.0 - conf_wrong) * 0.3 + 0.3 * (
            2 * abstain_precision * abstain_recall / (abstain_precision + abstain_recall) if abstain_precision + abstain_recall else 0.0),
    }


def auto_acceptable(r: ProvisionResult, threshold: float) -> bool:
    """Same rule as the console's bulk accept: answered, tags only, every tag at or above the threshold."""
    return (not r.abstain.abstained and bool(r.tags) and not r.new_terms
            and all(t.confidence >= threshold for t in r.tags))


def editor_effort(tax: Taxonomy, preds: dict[str, ProvisionResult], gold: dict[str, dict],
                  thresholds: Iterable[float] = (0.6, 0.7, 0.8, 0.9), target_precision: float = 0.95) -> dict[str, Any]:
    """How much review an editor can skip: for each threshold, the share of provisions that are bulk-acceptable,
    the tag precision on them (exact = 1, parent/child = 0.5), and the share accepted fully correct (same tag set as
    gold). `recommended` is the lowest threshold whose precision meets the target."""
    rows = []
    n = max(len(gold), 1)
    for th in thresholds:
        acc = [pid for pid in gold if preds.get(pid) and auto_acceptable(preds[pid], th)]
        credit = n_pred = exact_sets = 0.0
        for pid in acc:
            pids = [t.term_id for t in preds[pid].tags]
            gids = [t["term_id"] for t in gold[pid]["tags"]]
            c, _ = match_credit(tax, pids, gids)
            credit += c
            n_pred += len(pids)
            exact_sets += set(pids) == set(gids) and not gold[pid]["new_terms"]
        rows.append({"threshold": th, "share": len(acc) / n, "provisions": len(acc),
                     "precision": credit / n_pred if n_pred else 1.0,
                     "fully_correct": exact_sets / len(acc) if acc else 1.0})
    ok = [r for r in rows if r["provisions"] and r["precision"] >= target_precision]
    return {"rows": rows, "target_precision": target_precision,
            "recommended": min(ok, key=lambda r: r["threshold"])["threshold"] if ok else None}


def cost_per_1k(total_cost_usd: float, n: int) -> float:
    return total_cost_usd / max(n, 1) * 1000.0


def heuristic_support(tax: Taxonomy, term_id: str, evidence: str) -> bool:
    t = tax.terms[term_id]
    ref = set(tokens(t.label)) | {w for s in t.synonyms for w in tokens(s)} | set(tokens(t.definition))
    ev = set(tokens(evidence))
    return len(ref & ev) >= 1 and len(ev) >= 2


JUDGE_SYSTEM = (
    "You audit taxonomy tags. For each item decide whether the EVIDENCE text, on its own, supports applying the TERM "
    "(label and definition) to a regulatory provision. Reply with JSON only: {\"verdicts\":[true,false,...]} in input order."
)


def llm_judge(llm: Any, model: str, tax: Taxonomy, preds: dict[str, ProvisionResult], texts: dict[str, str]) -> dict[str, float]:
    """LLM judge for 'does the evidence support the tag'. Judge cost is tracked separately from agent cost."""
    from agent.tagger.llm import Usage
    from agent.tagger.validate import parse_json

    usage = Usage()
    supported = total = 0
    for pid, r in preds.items():
        if not r.tags:
            continue
        items = "\n".join(
            f"{i + 1}. TERM: {tax.terms[t.term_id].label} - {tax.terms[t.term_id].definition}\n   EVIDENCE: {t.evidence}"
            for i, t in enumerate(r.tags))
        try:
            res = llm.chat_json(model, JUDGE_SYSTEM, items, 200, 0.0)
            usage.add(res.usage)
            obj = parse_json(res.text) or {}
            verdicts = obj.get("verdicts", [])
        except Exception:
            verdicts = []
        for i, t in enumerate(r.tags):
            total += 1
            if i < len(verdicts):
                supported += bool(verdicts[i])
            else:
                supported += heuristic_support(tax, t.term_id, t.evidence)
    return {"judge_support_rate": supported / total if total else 1.0, "judge_cost_usd": usage.cost_usd}


def heuristic_judge(tax: Taxonomy, preds: dict[str, ProvisionResult]) -> dict[str, float]:
    sup = tot = 0
    for r in preds.values():
        for t in r.tags:
            tot += 1
            sup += heuristic_support(tax, t.term_id, t.evidence)
    return {"judge_support_rate": sup / tot if tot else 1.0, "judge_cost_usd": 0.0}
