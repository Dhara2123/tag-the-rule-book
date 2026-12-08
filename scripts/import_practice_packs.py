#!/usr/bin/env python3
"""Turn the Animals and FoodCuisine practice packs into an eval dataset, plus harder variants.

  python3 scripts/import_practice_packs.py --src ~/Downloads        # writes data/practice/
  python3 -m evals.run_eval --data data/practice --split all --llm litellm
  python3 scripts/import_practice_packs.py --score runs/<run>        # score with the packs' own validate.py / score.py

Splits
  dev               FoodCuisine as published (55 provisions)
  heldout           Animals as published (16 provisions)
  surprise          FoodCuisine against a re-coded taxonomy (new ID style) with two terms hidden
  surprise_animals  Animals against a re-coded taxonomy with two terms hidden

A hidden term's tags become new-term expectations under the hidden term's parent, so the variant checks that the
agent proposes a term instead of forcing a wrong tag. The packs mark administrative sentences as "nothing to tag"
(empty lists, abstain null); that is kept as abstain = false with no tags.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

PACKS = {
    "FoodCuisine": {"doc_id": "food-service-regulations", "split": "dev", "variant": "surprise",
                    "prefix": "FSR", "hide": ["LBL.LANG", "HYG.PEST"]},
    "Animals": {"doc_id": "animal-care-act", "split": "heldout", "variant": "surprise_animals",
                "prefix": "ACW", "hide": ["REC.REPORT", "WEL.TRANS"]},
}
# Animals has no cases.csv; these case types come from its README.
ANIMAL_CASES = {"P07": "multi", "P08": "multi", "P14": "multi", "P09": "new-term", "P10": "new-term",
                "P11": "context", "P12": "abstain", "P13": "no-tag"}

OUT = Path("data/practice")


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def case_types(src: Path, name: str, expected: list[dict]) -> dict[str, str]:
    f = src / "cases.csv"
    if f.exists():
        return {r["provision_id"]: r["case_type"] for r in csv.DictReader(f.open(encoding="utf-8"))}
    return {e["provision_id"]: ANIMAL_CASES.get(e["provision_id"], "single") for e in expected}


def to_gold(e: dict, case: str, remap: dict[str, str], hidden: dict[str, str]) -> dict:
    tags, news = [], []
    for t in e["tags"]:
        if t["term_id"] in hidden:
            news.append({"parent_id": remap[hidden[t["term_id"]]], "label_hint": t["label_hint"], "evidence": t["evidence"]})
        else:
            tags.append({"term_id": remap[t["term_id"]], "evidence": t["evidence"], "confidence": t.get("confidence")})
    for n in e.get("new_term_proposals", []):
        news.append({"parent_id": remap[n["parent_term_id"]], "label_hint": n["label"], "evidence": n["evidence"]})
    abstain = e.get("abstain") is not None
    kind = "new_hidden" if any(t["term_id"] in hidden for t in e["tags"]) else case
    return {"provision_id": e["provision_id"], "kind": kind, "abstain": abstain, "tags": tags, "new_terms": news}


def recode(terms: list[dict], prefix: str) -> dict[str, str]:
    """Same concepts, different ID style: FSR-01, FSR-01-02, FSR-01-02-03 (by order of appearance)."""
    codes: dict[str, str] = {}
    count: dict[str, int] = {}
    for t in terms:
        p = t["parent_id"] or ""
        count[p] = count.get(p, 0) + 1
        codes[t["id"]] = f"{codes[p] if p else prefix}-{count[p]:02d}"
    return codes


def build(src_root: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"splits": {}}
    for name, cfg in PACKS.items():
        src = src_root / name
        keep = OUT / "source" / name
        keep.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file():
                shutil.copy2(f, keep / f.name)
        terms = list(csv.DictReader((src / "taxonomy.csv").open(encoding="utf-8")))
        by_id = {t["id"]: t for t in terms}
        provs = read_jsonl(src / "provisions.jsonl")
        expected = read_jsonl(src / "expected_output.jsonl")
        cases = case_types(src, name, expected)
        if not (keep / "cases.csv").exists():
            with (keep / "cases.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["provision_id", "case_type"])
                w.writerows((e["provision_id"], cases[e["provision_id"]]) for e in expected)
        if not (keep / "score.py").exists():
            shutil.copy2(src_root / "FoodCuisine" / "score.py", keep / "score.py")

        requests = [{"provision_id": p["provision_id"], "doc_id": cfg["doc_id"], "text": p["text"],
                     "heading_path": p["heading_path"], "previous_provision": p.get("previous_provision", "")} for p in provs]

        # As published.
        split = cfg["split"]
        shutil.copy2(src / "taxonomy.csv", OUT / f"{split}.taxonomy.csv")
        write_jsonl(OUT / f"{split}.provisions.jsonl", requests)
        same = {t["id"]: t["id"] for t in terms}
        write_jsonl(OUT / f"{split}.gold.jsonl", [to_gold(e, cases[e["provision_id"]], same, {}) for e in expected])
        manifest["splits"][split] = {"provisions": f"{split}.provisions.jsonl", "gold": f"{split}.gold.jsonl",
                                     "taxonomy": f"{split}.taxonomy.csv"}

        # Re-coded taxonomy with hidden terms.
        var = cfg["variant"]
        hidden = {h: by_id[h]["parent_id"] for h in cfg["hide"]}
        assert all(not any(t["parent_id"] == h for t in terms) for h in hidden), "only leaf terms can be hidden"
        codes = recode(terms, cfg["prefix"])
        with (OUT / f"{var}.taxonomy.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["code", "name", "description", "parent_code"])
            for t in terms:
                if t["id"] not in hidden:
                    w.writerow([codes[t["id"]], t["label"], t["definition"], codes[t["parent_id"]] if t["parent_id"] else ""])
        exp_hidden = []
        for e in expected:
            e = json.loads(json.dumps(e))
            for t in e["tags"]:
                if t["term_id"] in hidden:
                    t["label_hint"] = by_id[t["term_id"]]["label"]
            exp_hidden.append(e)
        write_jsonl(OUT / f"{var}.provisions.jsonl", requests)
        write_jsonl(OUT / f"{var}.gold.jsonl", [to_gold(e, cases[e["provision_id"]], codes, hidden) for e in exp_hidden])
        manifest["splits"][var] = {"provisions": f"{var}.provisions.jsonl", "gold": f"{var}.gold.jsonl",
                                   "taxonomy": f"{var}.taxonomy.csv"}
        n_hidden = sum(1 for e in expected for t in e["tags"] if t["term_id"] in hidden)
        print(f"{name}: {len(provs)} provisions, {len(terms)} terms -> {split}; "
              f"{var}: re-coded IDs ({cfg['prefix']}-..), hid {', '.join(hidden)} ({n_hidden} tag(s) become new terms)")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {OUT}")


def to_pack_format(r: dict) -> dict:
    ab = r["abstain"]
    return {"provision_id": r["provision_id"],
            "tags": [{"term_id": t["term_id"], "confidence": t["confidence"], "evidence": t["evidence"]} for t in r["tags"]],
            "new_term_proposals": [{"label": n["label"], "parent_term_id": n["parent_id"], "rationale": n["rationale"],
                                    "evidence": n["evidence"]} for n in r["new_terms"]],
            "abstain": {"reason": ab["reason"]} if ab["abstained"] else None}


def score(run: Path) -> None:
    for name, cfg in PACKS.items():
        res = run / f"{cfg['split']}.results.jsonl"
        if not res.exists():
            continue
        out = run / f"{cfg['split']}.pack_format.jsonl"
        write_jsonl(out, [to_pack_format(r) for r in read_jsonl(res)])
        keep = (OUT / "source" / name).resolve()
        print(f"\n=== {name} ({cfg['split']}), scored by the pack's own scripts ===", flush=True)
        for script in ("validate.py", "score.py"):
            subprocess.run([sys.executable, str(keep / script), str(out.resolve())], cwd=keep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path.home() / "Downloads"), help="folder containing Animals/ and FoodCuisine/")
    ap.add_argument("--score", default="", help="eval run folder to score with the packs' validate.py and score.py")
    a = ap.parse_args()
    if a.score:
        score(Path(a.score))
    else:
        build(Path(a.src).expanduser())


if __name__ == "__main__":
    main()
