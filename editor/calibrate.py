#!/usr/bin/env python3
"""Refit the confidence curve from editor decisions (production feedback loop, no gold labels needed).

Each model tag an editor reviewed is one point: stated confidence -> 1.0 if kept, 0.5 if replaced by its direct
parent or child, else 0.0.

  python -m editor.calibrate --decisions reviews/decisions.jsonl --out reviews/calibration.json
  # then: CALIBRATION_FILE=reviews/calibration.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.config import Settings
from agent.tagger import calibration
from agent.taxonomy.loader import load_taxonomy


def points(records: list[dict], tax) -> list[tuple[float, float]]:
    out = []
    for r in records:
        final = [t["term_id"] for t in r.get("final_tags", [])]
        for t in r.get("model_tags", []):
            tid = t["term_id"]
            if tid in final:
                y = 1.0
            elif tid in tax.terms and any(f in tax.terms and tax.relation(tid, f) == "parent_child" for f in final):
                y = 0.5
            else:
                y = 0.0
            out.append((float(t["confidence"]), y))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", default="reviews/decisions.jsonl")
    ap.add_argument("--taxonomy", default="")
    ap.add_argument("--out", default="reviews/calibration.json")
    a = ap.parse_args(argv)
    tax = load_taxonomy(a.taxonomy or Settings().taxonomy_uri)
    latest = {}
    for line in Path(a.decisions).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[(r.get("doc_id"), r.get("provision_id"))] = r
    recs = [r for r in latest.values() if r.get("taxonomy") in ("", None, tax.digest)]
    pts = points(recs, tax)
    cal = calibration.fit(pts)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(cal.to_json())
    print(f"{len(pts)} reviewed model tags from {len(recs)} provisions -> {a.out}")
    print("stated -> calibrated: " + ", ".join(f"{c:.2f}->{cal(c):.2f}" for c in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)))


if __name__ == "__main__":
    main()
