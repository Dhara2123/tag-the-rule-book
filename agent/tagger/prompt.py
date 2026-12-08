from __future__ import annotations

from ..schema import ProvisionRequest
from ..taxonomy.index import Candidate
from ..taxonomy.models import Taxonomy

SYSTEM = """You tag regulatory provisions with terms from a controlled taxonomy.

You receive one provision (with its heading path and the previous provision for context only) and a numbered
SHORTLIST of candidate taxonomy terms. Decide which candidates apply to the provision text itself.

Rules:
1. Only use term_id values copied exactly from the shortlist. Never invent or modify an ID.
2. Tag a term only if the provision text itself states a requirement, right, prohibition or rule that the term describes. Heading and previous provision are context for disambiguation, never evidence.
3. Prefer the most specific term that fits. Use a parent term only when no child term fits. Do not tag both a parent and its child for the same words.
4. evidence must be copied word for word from the provision text: the shortest contiguous span that on its own shows why this particular term applies (the words that match the term's definition, not the whole sentence). No paraphrase, no ellipsis.
5. confidence is the probability (0 to 1) that an expert editor would accept the tag. Use 0.85+ only for unmistakable matches. Do not pad: return at most 4 tags, usually 1 or 2.
6. If the provision contains a distinct requirement that no shortlist term describes, propose a new term in new_terms: a short label, parent_id (a shortlist term that is the closest broader term), a one-sentence rationale, and verbatim evidence. Do not propose a new term when an existing candidate fits.
7. If the provision is boilerplate, too vague, or you are not confident any tag is right, set abstain.abstained to true and give a short reason. A confident wrong tag is worse than an honest abstain.
8. EDITOR PRECEDENTS, when present, are decisions human editors made on similar provisions. Follow them where the same kind of wording appears (do not re-propose a term they rejected for that wording), but still tag only what this provision's own text supports.

Reply with one JSON object and nothing else:
{"tags":[{"term_id":"","confidence":0.0,"evidence":""}],"new_terms":[{"label":"","parent_id":"","rationale":"","evidence":""}],"abstain":{"abstained":false,"reason":""}}"""


def render_candidates(tax: Taxonomy, cands: list[Candidate], def_chars: int = 110) -> str:
    lines = []
    for c in cands:
        t = tax.terms[c.term_id]
        path = " > ".join(tax.path_labels(c.term_id)[:-1])
        d = t.definition.strip()
        if len(d) > def_chars:
            d = d[: def_chars - 1].rsplit(" ", 1)[0] + "..."
        parts = [c.term_id, t.label]
        if path:
            parts.append(f"under: {path}")
        if d:
            parts.append(d)
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_user(req: ProvisionRequest, tax: Taxonomy, cands: list[Candidate], prev_chars: int,
               precedents: str = "") -> str:
    prev = req.previous_provision.strip()
    if len(prev) > prev_chars:
        prev = "..." + prev[-prev_chars:]
    prec = f"EDITOR PRECEDENTS (similar provisions already reviewed):\n{precedents}\n\n" if precedents else ""
    return (
        f"HEADING PATH: {' > '.join(req.heading_path) if req.heading_path else '(none)'}\n"
        f"PREVIOUS PROVISION (context only): {prev or '(none)'}\n\n"
        f"{prec}"
        f"PROVISION TEXT:\n{req.text}\n\n"
        f"SHORTLIST (ID | label | parent path | definition):\n{render_candidates(tax, cands)}"
    )
