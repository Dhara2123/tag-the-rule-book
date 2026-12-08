"""Editor-facing review queue: what to accept, what needs a human, which new terms to approve."""
from __future__ import annotations

from agent.gaps import cluster_gaps, proposals_from_results, render_markdown
from agent.schema import ProvisionResult
from agent.tagger.llm import Usage
from agent.taxonomy.models import Taxonomy

from .metrics import auto_acceptable


def usage_section(requests: list[dict], usage: dict[str, Usage]) -> list[str]:
    tot = Usage()
    for u in usage.values():
        tot.add(u)
    n = max(len(usage), 1)
    out = ["## Token usage", "",
           f"- LLM calls: {tot.calls}",
           f"- Input tokens: {tot.prompt_tokens:,}",
           f"- Output tokens: {tot.completion_tokens:,}",
           f"- Total tokens: {tot.total_tokens:,} (about {tot.total_tokens / n:,.0f} per provision)",
           f"- Estimated cost: ${tot.cost_usd:.4f}", "",
           "| provision | calls | input | output | total | cost (USD) |", "| --- | --- | --- | --- | --- | --- |"]
    for r in requests:
        u = usage.get(r["provision_id"])
        if u:
            out.append(f"| {r['provision_id']} | {u.calls} | {u.prompt_tokens:,} | {u.completion_tokens:,} | "
                       f"{u.total_tokens:,} | {u.cost_usd:.5f} |")
    return out + [""]


def effort_section(effort: dict) -> list[str]:
    rec = effort["recommended"]
    out = ["## Editor effort (measured against gold)", "",
           "Share of provisions an editor could bulk-accept at each confidence threshold, and how good those tags are. "
           "Precision gives parent/child matches half credit; fully correct means the same tag set as gold.", "",
           "| threshold | bulk-accept share | provisions | tag precision | fully correct |",
           "| --- | --- | --- | --- | --- |"]
    for r in effort["rows"]:
        out.append(f"| {r['threshold']:.2f} | {r['share']:.0%} | {r['provisions']} | {r['precision']:.3f} | "
                   f"{r['fully_correct']:.0%} |")
    out += ["", f"Lowest threshold meeting {effort['target_precision']:.0%} precision: "
            + (f"**{rec:.2f}** (set `AUTO_ACCEPT_THRESHOLD={rec:.2f}`)" if rec is not None else "none"), ""]
    return out


def build_report(tax: Taxonomy, split: str, requests: list[dict], results: dict[str, ProvisionResult],
                 low_conf: float = 0.6, usage: dict[str, Usage] | None = None, effort: dict | None = None) -> str:
    out = [f"# Editor review queue: {split}", ""]
    abst, low, news, ok = [], [], [], 0
    for r in requests:
        res = results[r["provision_id"]]
        if res.abstain.abstained:
            abst.append((r, res))
            continue
        if res.new_terms:
            news.append((r, res))
        if any(t.confidence < low_conf for t in res.tags):
            low.append((r, res))
        elif auto_acceptable(res, low_conf):
            ok += 1
    n = max(len(requests), 1)
    out += [f"- Bulk-accept candidates (all tags >= {low_conf}, no new terms): {ok} ({ok / n:.0%} of provisions)",
            f"- Needs a decision (low confidence): {len(low)}",
            f"- New term proposals to approve: {len(news)}", f"- Abstained, routed to an editor: {len(abst)}", ""]
    if effort:
        out += effort_section(effort)
    if usage:
        out += usage_section(requests, usage)

    def head(r: dict) -> str:
        return f"**{r['provision_id']}** ({' > '.join(r.get('heading_path', [])[-1:])})"

    out.append("## Abstained")
    for r, res in abst[:40]:
        out += [f"- {head(r)}: {res.abstain.reason}", f"  > {r['text'][:200]}"]
    out += ["", "## New term proposals"]
    for r, res in news[:40]:
        for n in res.new_terms:
            out += [f"- {head(r)}: **{n.label}** under `{n.parent_id}` ({tax.terms[n.parent_id].label})",
                    f"  - rationale: {n.rationale}", f"  - evidence: \"{n.evidence}\""]
    out += ["", "## Low-confidence tags"]
    for r, res in low[:40]:
        for t in res.tags:
            if t.confidence < low_conf:
                out.append(f"- {head(r)}: `{t.term_id}` {tax.terms[t.term_id].label} ({t.confidence}) evidence: \"{t.evidence}\"")
    out += [""] + render_markdown(cluster_gaps(tax, proposals_from_results(results)))
    return "\n".join(out) + "\n"
