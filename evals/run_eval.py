#!/usr/bin/env python3
"""Run the tagger on a split and print the five scoring parts.

  python -m evals.run_eval --split dev --llm offline
  python -m evals.run_eval --split all --llm litellm --judge --baseline
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent.config import Settings
from agent.schema import ProvisionRequest, ProvisionResult
from agent.tagger import calibration
from agent.tagger.baseline import BaselineTagger
from agent.tagger.llm import make_llm
from agent.tagger.offline import HeuristicLLM
from agent.tagger.pipeline import Outcome, Tagger
from agent.taxonomy.loader import load_taxonomy

from . import metrics as M
from .editor_report import build_report

DATA = Path("data/synthetic")


def load_split(data_dir: Path, split: str) -> tuple[list[dict], dict[str, dict], str]:
    man = json.loads((data_dir / "manifest.json").read_text())["splits"][split]
    reqs = [json.loads(l) for l in (data_dir / man["provisions"]).read_text().splitlines() if l.strip()]
    gold = {g["provision_id"]: g for g in map(json.loads, (data_dir / man["gold"]).read_text().splitlines()) if g}
    return reqs, gold, str(data_dir / man["taxonomy"])


def run_split(tagger: Tagger, reqs: list[dict], tax_uri: str, workers: int) -> dict[str, Outcome]:
    by_doc: dict[str, list[dict]] = {}
    for r in reqs:
        by_doc.setdefault(r.get("doc_id") or "doc", []).append(r)

    def run_doc(rows: list[dict]) -> list[tuple[str, Outcome]]:
        return [(r["provision_id"], tagger.tag(ProvisionRequest(**r), taxonomy_uri=tax_uri)) for r in rows]

    out: dict[str, Outcome] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rows in ex.map(run_doc, by_doc.values()):
            out.update(rows)
    return out


def score(tax, reqs, gold, outcomes, judge_fn=None) -> dict[str, float]:
    preds = {pid: o.result for pid, o in outcomes.items()}
    raw = {pid: o.result.model_dump_json() for pid, o in outcomes.items()}
    texts = {r["provision_id"]: r["text"] for r in reqs}
    m: dict[str, float] = {}
    m.update(M.tag_accuracy(tax, preds, gold))
    m.update(M.new_term_scores(tax, preds, gold))
    m.update(M.grounding(tax, preds, texts, raw))
    m.update(judge_fn(preds, texts) if judge_fn else M.heuristic_judge(tax, preds))
    m.update(M.honesty(tax, preds, gold))
    n = max(len(outcomes), 1)
    total = sum(o.usage.cost_usd for o in outcomes.values())
    m["cost_usd_total"] = total
    m["cost_per_1k_usd"] = M.cost_per_1k(total, len(outcomes))
    m["input_tokens_total"] = sum(o.usage.prompt_tokens for o in outcomes.values())
    m["output_tokens_total"] = sum(o.usage.completion_tokens for o in outcomes.values())
    m["tokens_total"] = m["input_tokens_total"] + m["output_tokens_total"]
    m["tokens_per_provision"] = m["tokens_total"] / n
    m["prompt_tokens_per_call"] = m["input_tokens_total"] / max(sum(o.usage.calls for o in outcomes.values()), 1)
    m["llm_calls_per_provision"] = sum(o.usage.calls for o in outcomes.values()) / max(len(outcomes), 1)
    m["escalation_rate"] = sum(1 for o in outcomes.values() if o.meta.get("escalated")) / max(len(outcomes), 1)
    m["errors"] = sum(1 for o in outcomes.values() if "error" in o.meta)
    return m


def shortlist_recall(tagger: Tagger, outcomes, gold) -> float:
    hit = tot = 0
    for pid, g in gold.items():
        sl = set(outcomes[pid].meta.get("shortlist", []))
        for t in g["tags"]:
            tot += 1
            hit += t["term_id"] in sl
    return hit / tot if tot else 1.0


def fmt(name: str, m: dict[str, float], keys: list[str]) -> str:
    return f"{name:>10} | " + " | ".join(f"{k}={m[k]:.3f}" if isinstance(m[k], float) else f"{k}={m[k]}" for k in keys)


KEYS = ["f1", "precision", "recall", "strict_f1", "new_term_f1", "valid_json_rate", "valid_term_id_rate",
        "verbatim_evidence_rate", "judge_support_rate", "ece", "confident_wrong_rate", "abstain_rate",
        "abstain_precision", "abstain_recall", "cost_per_1k_usd", "llm_calls_per_provision", "errors"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", help="a split name from the manifest (dev, heldout, surprise, ...) or all")
    ap.add_argument("--llm", choices=["offline", "litellm"], default="offline")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--judge", action="store_true", help="LLM judge for evidence support (litellm only)")
    ap.add_argument("--judge-model", default="")
    ap.add_argument("--baseline", action="store_true", help="also run the naive full-taxonomy baseline")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--target-precision", type=float, default=0.95,
                    help="tag precision editors need before skipping review (picks the recommended threshold)")
    ap.add_argument("--fit-calibration", default="",
                    help="write a confidence calibration curve fitted on these splits (use dev; then set CALIBRATION_FILE)")
    a = ap.parse_args(argv)

    s = Settings()
    llm = HeuristicLLM() if a.llm == "offline" else make_llm(s)
    if a.llm == "offline":
        s.embed_model = ""
    data = Path(a.data)
    splits = list(json.loads((data / "manifest.json").read_text())["splits"]) if a.split == "all" else [a.split]
    run_dir = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    cal_points: list[tuple[float, float]] = []
    if a.fit_calibration:
        s.calibration_file = ""  # fit on the model's own confidences
    if s.editor_memory:
        print(f"note: EDITOR_MEMORY={s.editor_memory} is on; scores include editor precedents "
              "(never review the provisions you are scoring)", file=sys.stderr)
    (run_dir / "run.json").write_text(json.dumps({
        "data": str(data.resolve()), "splits": splits, "llm": a.llm, "model": s.model if a.llm != "offline" else "offline",
        "limit": a.limit, "editor_memory": s.editor_memory, "calibration_file": s.calibration_file}, indent=2))

    for split in splits:
        reqs, gold, tax_uri = load_split(data, split)
        if a.limit:
            reqs = reqs[: a.limit]
            gold = {r["provision_id"]: gold[r["provision_id"]] for r in reqs}
        tax = load_taxonomy(tax_uri)
        tagger = Tagger(s, llm)
        t0 = time.time()
        outcomes = run_split(tagger, reqs, tax_uri, a.workers)
        judge_fn = None
        if a.judge and a.llm == "litellm":
            jm = a.judge_model or s.model
            judge_fn = lambda preds, texts: M.llm_judge(llm, jm, tax, preds, texts)  # noqa: E731
        m = score(tax, reqs, gold, outcomes, judge_fn)
        m["shortlist_recall"] = shortlist_recall(tagger, outcomes, gold)
        if a.fit_calibration:
            for pid, g in gold.items():
                gids = [t["term_id"] for t in g["tags"]]
                for t in outcomes[pid].result.tags:
                    cal_points.append((t.confidence, M.match_credit(tax, [t.term_id], gids)[0]))
        preds = {pid: o.result for pid, o in outcomes.items()}
        th = s.auto_accept_threshold
        effort = M.editor_effort(tax, preds, gold, sorted({0.6, 0.7, 0.8, 0.9, th}), a.target_precision)
        at = next(r for r in effort["rows"] if r["threshold"] == th)
        m["auto_accept_share"], m["auto_accept_precision"] = at["share"], at["precision"]
        m["auto_accept_fully_correct"] = at["fully_correct"]
        m["editor_effort"] = effort
        m["wall_s"] = round(time.time() - t0, 1)
        summary[split] = m
        print(fmt(split, m, KEYS + ["shortlist_recall"]))
        print(f"{'tokens':>10} | input={m['input_tokens_total']:,} | output={m['output_tokens_total']:,} | "
              f"total={m['tokens_total']:,} | per_provision={m['tokens_per_provision']:,.0f} | "
              f"cost_usd={m['cost_usd_total']:.4f}")
        print(f"{'editor':>10} | " + " | ".join(
            f"≥{r['threshold']:.2f}: bulk-accept {r['share']:.0%} at precision {r['precision']:.3f}"
            for r in effort["rows"]))
        rec = effort["recommended"]
        print(f"{'':>10}   at AUTO_ACCEPT_THRESHOLD={th:.2f}: {at['share']:.0%} of provisions skip review, "
              f"{at['precision']:.1%} of their tags correct, {at['fully_correct']:.0%} fully correct; "
              + (f"lowest threshold meeting {a.target_precision:.0%} precision: {rec:.2f}" if rec is not None
                 else f"no threshold meets {a.target_precision:.0%} precision"))
        if a.baseline:
            bo = run_split(BaselineTagger(s, llm), reqs, tax_uri, a.workers)
            bm = score(tax, reqs, gold, bo)
            summary[f"{split}-baseline"] = bm
            print(fmt("baseline", bm, ["f1", "cost_per_1k_usd", "prompt_tokens_per_call", "confident_wrong_rate"]))
            if bm["cost_per_1k_usd"] > 0:
                print(f"{'':>10}   cost vs baseline: {m['cost_per_1k_usd'] / bm['cost_per_1k_usd']:.2f}x")
        with (run_dir / f"{split}.results.jsonl").open("w") as f:
            for r in reqs:
                f.write(outcomes[r["provision_id"]].result.model_dump_json() + "\n")
        with (run_dir / f"{split}.usage.jsonl").open("w") as f:
            for r in reqs:
                o = outcomes[r["provision_id"]]
                f.write(json.dumps({"provision_id": r["provision_id"], "model": o.meta.get("model", ""),
                                    **o.usage.to_dict(), "latency_s": o.meta.get("latency_s")}) + "\n")
        (run_dir / f"editor_{split}.md").write_text(
            build_report(tax, split, reqs, preds, low_conf=th,
                         usage={pid: o.usage for pid, o in outcomes.items()}, effort=effort))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if a.fit_calibration:
        cal = calibration.fit(cal_points)
        Path(a.fit_calibration).parent.mkdir(parents=True, exist_ok=True)
        Path(a.fit_calibration).write_text(cal.to_json())
        print(f"\ncalibration curve from {len(cal_points)} tags -> {a.fit_calibration}")
        print("  stated -> calibrated: " + ", ".join(f"{c:.2f}->{cal(c):.2f}" for c in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)))
    if "dev" in summary and "surprise" in summary:
        # judges weight the surprise taxonomy as half of tag accuracy
        print(f"\ncombined tag F1 (50% dev / 50% surprise): {(summary['dev']['f1'] + summary['surprise']['f1']) / 2:.3f}")
    print(f"\nresults in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
