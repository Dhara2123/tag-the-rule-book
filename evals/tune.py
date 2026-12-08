#!/usr/bin/env python3
"""Accuracy-at-cost tuning.

1. retrieval sweep (no LLM): shortlist recall vs candidate count for K / sibling settings, per split.
2. policy sweep: with a disk-cached LLM, re-validate the same raw model outputs under different thresholds
   (min_tag_confidence, abstain_below, conf_gamma) at zero extra cost.
3. cascade sweep (needs ESCALATION_MODEL): escalate_below vs F1 and cost.

  python -m evals.tune --stage retrieval
  python -m evals.tune --stage policy --llm litellm --split dev --limit 150
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path

from agent.config import Settings
from agent.schema import ProvisionRequest
from agent.tagger.llm import CachingLLM, make_llm
from agent.tagger.offline import HeuristicLLM
from agent.tagger.pipeline import Tagger
from agent.taxonomy.index import Query
from agent.taxonomy.loader import load_taxonomy

from .run_eval import load_split, run_split, score


def retrieval_sweep(data: Path, splits: list[str], embed: bool, llm) -> None:
    print("split | top_k siblings max_cand | recall | avg_candidates")
    for split in splits:
        reqs, gold, uri = load_split(data, split)
        s = Settings()
        s.embed_model = "embed" if embed else ""
        tg = Tagger(s, llm)
        tax, idx = tg.get_index(uri)
        for k, sib, mc in itertools.product([20, 30, 40], [0, 2], [35, 45, 60]):
            hit = tot = n = 0
            for r in reqs:
                req = ProvisionRequest(**r)
                c = idx.shortlist(Query(req.text, " ".join(req.heading_path), req.previous_provision[-300:],
                                        " ".join(req.heading_path[-1:]) + " " + req.text), k=k, siblings_per_hit=sib, max_candidates=mc)
                ids = {x.term_id for x in c}
                n += len(ids)
                for t in gold[r["provision_id"]]["tags"]:
                    tot += 1
                    hit += t["term_id"] in ids
            print(f"{split:>8} | {k:>3} {sib:>2} {mc:>3} | {hit / max(tot, 1):.3f} | {n / len(reqs):.1f}")


def policy_sweep(data: Path, split: str, limit: int, llm, base: Settings, workers: int) -> None:
    reqs, gold, uri = load_split(data, split)
    if limit:
        reqs = reqs[:limit]
        gold = {r["provision_id"]: gold[r["provision_id"]] for r in reqs}
    tax = load_taxonomy(uri)
    rows = []
    for mtc, ab, gm in itertools.product([0.25, 0.35, 0.5], [0.35, 0.45, 0.6], [1.0, 1.3, 1.6]):
        s = copy.copy(base)
        s.min_tag_confidence, s.abstain_below, s.conf_gamma = mtc, ab, gm
        out = run_split(Tagger(s, llm), reqs, uri, workers)
        m = score(tax, reqs, gold, out)
        util = m["f1"] - 0.5 * m["confident_wrong_rate"] * m["precision"] - 0.25 * m["ece"]
        rows.append((util, mtc, ab, gm, m))
    rows.sort(key=lambda r: -r[0])
    print("utility | min_tag_conf abstain_below gamma | f1 prec rec ece conf_wrong abst_rate cost/1k")
    for u, mtc, ab, gm, m in rows[:10]:
        print(f"{u:.3f} | {mtc} {ab} {gm} | {m['f1']:.3f} {m['precision']:.3f} {m['recall']:.3f} {m['ece']:.3f} "
              f"{m['confident_wrong_rate']:.3f} {m['abstain_rate']:.3f} {m['cost_per_1k_usd']:.3f}")


def cascade_sweep(data: Path, split: str, limit: int, llm, base: Settings, workers: int) -> None:
    if not base.escalation_model:
        print("set ESCALATION_MODEL to sweep the cascade")
        return
    reqs, gold, uri = load_split(data, split)
    if limit:
        reqs = reqs[:limit]
        gold = {r["provision_id"]: gold[r["provision_id"]] for r in reqs}
    tax = load_taxonomy(uri)
    print("escalate_below | f1 | cost/1k | escalation_rate")
    for eb in (0.0, 0.5, 0.6, 0.7, 0.8, 1.01):
        s = copy.copy(base)
        s.escalate_below = eb
        m = score(tax, reqs, gold, run_split(Tagger(s, llm), reqs, uri, workers))
        print(f"{eb:>14} | {m['f1']:.3f} | {m['cost_per_1k_usd']:.3f} | {m['escalation_rate']:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["retrieval", "policy", "cascade"], default="retrieval")
    ap.add_argument("--llm", choices=["offline", "litellm"], default="offline")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    s = Settings()
    inner = HeuristicLLM() if a.llm == "offline" else make_llm(s)
    if a.llm == "offline":
        s.embed_model = ""
    llm = CachingLLM(inner, ".cache/llm_cache_%s.jsonl" % a.llm)
    data = Path(a.data)
    if a.stage == "retrieval":
        retrieval_sweep(data, ["dev", "surprise"], bool(s.embed_model), llm)
    elif a.stage == "policy":
        policy_sweep(data, a.split, a.limit, llm, s, a.workers)
    else:
        cascade_sweep(data, a.split, a.limit, llm, s, a.workers)


if __name__ == "__main__":
    main()
