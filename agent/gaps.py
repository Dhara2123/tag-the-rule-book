"""Taxonomy gap report: groups new-term proposals across provisions and documents into candidate additions."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .taxonomy.models import Taxonomy
from .taxonomy.text import tokens


def _jacc(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def cluster_gaps(tax: Taxonomy, proposals: list[dict[str, Any]], label_sim: float = 0.5,
                 evidence_sim: float = 0.6) -> list[dict[str, Any]]:
    """proposals: {provision_id, label, parent_id, rationale, evidence, status: proposed|approved|rejected}."""
    clusters: list[dict[str, Any]] = []
    for p in proposals:
        if p.get("parent_id") not in tax.terms:
            continue
        lt, et = set(tokens(p.get("label", ""))), set(tokens(p.get("evidence", "")))
        for c in clusters:
            if c["parent_id"] == p["parent_id"] and (_jacc(lt, c["_lt"]) >= label_sim or _jacc(et, c["_et"]) >= evidence_sim):
                c["_items"].append(p)
                c["_lt"] |= lt
                c["_et"] |= et
                break
        else:
            clusters.append({"parent_id": p["parent_id"], "_lt": set(lt), "_et": set(et), "_items": [p]})

    out = []
    for c in clusters:
        items = c["_items"]
        status = Counter(i.get("status", "proposed") for i in items)
        approved = [i["label"] for i in items if i.get("status") == "approved"]
        labels = Counter(i["label"] for i in items)
        label = approved[-1] if approved else min(labels.most_common(3), key=lambda kv: (-kv[1], len(kv[0])))[0]
        out.append({
            "parent_id": c["parent_id"],
            "parent_path": " > ".join(tax.path_labels(c["parent_id"])),
            "label": label,
            "count": len(items),
            "approved": status.get("approved", 0),
            "rejected": status.get("rejected", 0),
            "labels": [lbl for lbl, _ in labels.most_common(5)],
            "provisions": sorted({i["provision_id"] for i in items}),
            "evidence": list(dict.fromkeys(i["evidence"] for i in items))[:3],
            "rationale": next((i["rationale"] for i in items if i.get("rationale")), ""),
        })
    out.sort(key=lambda g: (-(g["approved"] > 0), -g["count"], g["parent_id"]))
    return out


def proposals_from_results(results: dict[str, Any]) -> list[dict[str, Any]]:
    """results: provision_id -> ProvisionResult (or its dict)."""
    out = []
    for pid, r in results.items():
        d = r if isinstance(r, dict) else r.model_dump()
        for n in d.get("new_terms", []):
            out.append({**n, "provision_id": pid, "status": "proposed"})
    return out


def render_markdown(gaps: list[dict[str, Any]], limit: int = 30) -> list[str]:
    out = ["## Taxonomy gaps (new-term proposals grouped)", ""]
    if not gaps:
        return out + ["No new-term proposals in this run.", ""]
    out += ["| suggested term | under | proposals | approved | example evidence |", "| --- | --- | --- | --- | --- |"]
    for g in gaps[:limit]:
        ev = g["evidence"][0].replace("|", "/") if g["evidence"] else ""
        out.append(f"| {g['label']} | `{g['parent_id']}` {g['parent_path']} | {g['count']} | {g['approved']} | \"{ev}\" |")
    return out + [""]
