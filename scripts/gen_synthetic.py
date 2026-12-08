#!/usr/bin/env python3
"""Generate synthetic taxonomies, provisions and gold labels (fully offline, deterministic).

Outputs (default data/synthetic/):
  taxonomy_a.json        dev/heldout taxonomy, dotted IDs (OBL.DISC.TIMING.BDAY), JSON
  taxonomy_b.csv         "surprise" stand-in, different domain and ID scheme (PRV-04-044), CSV
  {split}.provisions.jsonl   model inputs only
  {split}.gold.jsonl         labels, never loaded by the agent
  manifest.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import synth_specs as S  # noqa: E402

ORD = ["second", "third", "fourth", "fifth", "seventh", "tenth"]
NUMS = [3, 5, 7, 10, 14, 15, 30, 45, 60, 90]
HOURS = [24, 48, 72]
YEARS = [2, 3, 5, 7]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


@dataclass
class Area:
    l1_code: str
    l1_label: str
    code: str
    label: str
    actor: str
    verbs: list[str]
    objects: list[str]
    term_id: str
    has_children: bool = False


@dataclass
class Spec:
    name: str
    scheme: str
    areas_src: list
    facets: list
    novel: list
    events: list
    items: list
    events2: list
    amts: list
    removed_facet: str
    removed_count: int
    children_l1_count: int
    areas: list[Area] = field(default_factory=list)
    terms: list[dict] = field(default_factory=list)
    facet_id: dict = field(default_factory=dict)
    child_id: dict = field(default_factory=dict)
    removed: set = field(default_factory=set)


def build(spec: Spec, rng: random.Random) -> None:
    terms: list[dict] = []

    def add(tid, label, definition, syn, parent):
        terms.append({"id": tid, "label": label, "definition": definition, "synonyms": syn, "parent_id": parent})

    n_area_total = 0
    for gi, (l1c, l1l, rows) in enumerate(spec.areas_src):
        add(l1c, l1l, f"Provisions concerning {l1l.lower()}.", [], None)
        for ai, row in enumerate(rows):
            parts = row.split("|")
            if spec.scheme == "dotted":
                code, label, actor, verbs, objs = parts
                area_id = f"{l1c}.{code}"
            else:
                label, actor, verbs, objs = parts
                code = f"{ai + 1:02d}"
                area_id = f"{l1c}-{n_area_total % 90 + 10:02d}"
            n_area_total += 1
            area = Area(l1c, l1l, code, label, actor, verbs.split(";"), objs.split(";"), area_id)
            area.has_children = gi < spec.children_l1_count
            spec.areas.append(area)
            add(area_id, label, f"Requirements, rights and rules concerning {label.lower()}.", [], l1c)
            for fi, (fc, flabel, fdef, fsyn, _phr, subs) in enumerate(spec.facets):
                fid = f"{area_id}.{fc}" if spec.scheme == "dotted" else f"{area_id}-{(fi + 1) * 11:03d}"
                spec.facet_id[(area_id, fc)] = fid
                add(fid, f"{label} {flabel}", f"{fdef} (in the context of {label.lower()})", list(fsyn), area_id)
                if subs and area.has_children:
                    for si, (sc, (slabel, sdef, ssyn, _sp)) in enumerate(subs.items()):
                        cid = f"{fid}.{sc}" if spec.scheme == "dotted" else f"{fid}-{chr(65 + si)}"
                        spec.child_id[(area_id, fc, sc)] = cid
                        add(cid, f"{label} {slabel.lower()}", f"{sdef} (in the context of {label.lower()})", list(ssyn), fid)

    candidates = [a for a in spec.areas]
    rng.shuffle(candidates)
    for a in candidates[: spec.removed_count]:
        spec.removed.add((a.term_id, spec.removed_facet))
    removed_ids = {spec.facet_id[k] for k in spec.removed}
    spec.terms = [t for t in terms if t["id"] not in removed_ids]


def fill(rng: random.Random, spec: Spec, template: str) -> str:
    items = rng.sample(spec.items, 3)
    n = rng.choice(NUMS)
    if "hours" in template:
        n = rng.choice(HOURS)
    if "years" in template:
        n = rng.choice(YEARS)
    return template.format(
        ord=rng.choice(ORD), n=n, event=rng.choice(spec.events), event2=rng.choice(spec.events2),
        item=items[0], item2=items[1], item3=items[2], amt=rng.choice(spec.amts),
    )


def pick_phrase(rng, spec: Spec, area: Area, facet) -> tuple[str, str]:
    """Return (gold term id, phrase) for a facet in an area."""
    fc, _fl, _fd, _fs, phrases, subs = facet
    fid = spec.facet_id[(area.term_id, fc)]
    if subs and area.has_children:
        opts = [(fid, p) for p in phrases] + [
            (spec.child_id[(area.term_id, fc, sc)], p) for sc, (_l, _d, _s, ps) in subs.items() for p in ps for _ in range(2)
        ]
        tid, p = rng.choice(opts)
        return tid, fill(rng, spec, p)
    pool = list(phrases)
    for _sc, (_l, _d, _s, ps) in subs.items():
        pool += ps
    return fid, fill(rng, spec, rng.choice(pool))


def frame(rng, area: Area) -> str:
    return f"{area.actor} {rng.choice(area.verbs)} {rng.choice(area.objects)}"


def join_phrases(p1: str, p2: str) -> str:
    return f"{p1}, {p2}" if p2.startswith("and ") else f"{p1}, and {p2}"


def para_label(rng) -> str:
    return rng.choice(["", "", "(a) ", "(b) ", "(c)(1) ", "(2) ", "(d) "])


def heading(rng, spec: Spec, area: Area, doc_no: int, sec_no: int) -> list[str]:
    easy = rng.random() < 0.7
    if spec.scheme == "dotted":
        sub = f"Subpart {chr(65 + (sec_no % 6))} - {area.l1_label}"
        sec = f"Section 1026.{sec_no} {area.label}" if easy else f"Section 1026.{sec_no} General requirements"
        return ["12 CFR Part 1026 - Consumer Credit", sub, sec]
    chap = f"Chapter {ROMAN[sec_no % 8]} - {area.l1_label}"
    art = f"Article {sec_no} - {area.label}" if easy else f"Article {sec_no} - Specific requirements"
    return [f"Regulation {2027 + doc_no % 3}/{100 + doc_no} on digital finance", chap, art]


def make_provision(rng, spec: Spec, kind: str):
    """Returns (text, gold_tags, gold_new_terms, abstain, area)"""
    area = rng.choice(spec.areas)
    facets = [f for f in spec.facets if (area.term_id, f[0]) not in spec.removed]
    sfx = rng.choice(["", "", "", f" See paragraph ({rng.choice('bcde')}) of this section."])
    pl = para_label(rng)

    if kind == "single":
        facet = rng.choice(facets)
        tid, ph = pick_phrase(rng, spec, area, facet)
        return f"{pl}{frame(rng, area)} {ph}.{sfx}", [(tid, ph)], [], False, area
    if kind == "multi_same":
        f1, f2 = rng.sample(facets, 2)
        t1, p1 = pick_phrase(rng, spec, area, f1)
        t2, p2 = pick_phrase(rng, spec, area, f2)
        if p1.startswith("and "):
            p1, t1, p2, t2 = p2, t2, p1, t1
            if p1.startswith("and "):
                p1 = p1[4:]
        return f"{pl}{frame(rng, area)} {join_phrases(p1, p2)}.{sfx}", [(t1, p1), (t2, p2)], [], False, area
    if kind == "multi_cross":
        other = rng.choice([a for a in spec.areas if a.term_id != area.term_id])
        of = [f for f in spec.facets if (other.term_id, f[0]) not in spec.removed]
        t1, p1 = pick_phrase(rng, spec, area, rng.choice(facets))
        t2, p2 = pick_phrase(rng, spec, other, rng.choice(of))
        if p1.startswith("and "):
            p1 = p1[4:]
        if p2.startswith("and "):
            p2 = p2[4:]
        text = f"{pl}{frame(rng, area)} {p1}. {frame(rng, other)} {p2}."
        return text, [(t1, p1), (t2, p2)], [], False, area
    if kind == "new_removed":
        ra = rng.choice([a for a in spec.areas if (a.term_id, spec.removed_facet) in spec.removed])
        facet = next(f for f in spec.facets if f[0] == spec.removed_facet)
        _t, ph = pick_phrase(rng, spec, ra, facet)
        label = f"{ra.label} {facet[1]}"
        text = f"{pl}{frame(rng, ra)} {ph}.{sfx}"
        return text, [], [(ra.term_id, label, ph)], False, ra
    if kind == "new_novel":
        nc, nl, nph = rng.choice(spec.novel)
        text = f"{pl}{frame(rng, area)} {nph}.{sfx}"
        return text, [], [(area.term_id, f"{area.label} {nl}", nph)], False, area
    if kind == "new_plus_tag":
        nc, nl, nph = rng.choice(spec.novel)
        facet = rng.choice(facets)
        tid, ph = pick_phrase(rng, spec, area, facet)
        if ph.startswith("and "):
            ph = ph[4:]
        text = f"{pl}{frame(rng, area)} {ph}, and {nph}.{sfx}"
        return text, [(tid, ph)], [(area.term_id, f"{area.label} {nl}", nph)], False, area
    # abstain
    if rng.random() < 0.5:
        return rng.choice(S.BOILERPLATE), [], [], True, area
    low = area.label.lower()
    return f"{area.actor} shall comply with the applicable requirements concerning {low} as provided elsewhere.", [], [], True, area


KIND_WEIGHTS = [
    ("single", 0.46), ("multi_same", 0.14), ("multi_cross", 0.12),
    ("new_removed", 0.06), ("new_novel", 0.05), ("new_plus_tag", 0.04), ("abstain", 0.13),
]


def gen_split(spec: Spec, split: str, n: int, seed: int, outdir: Path) -> dict:
    rng = random.Random(seed)
    kinds = [k for k, _ in KIND_WEIGHTS]
    weights = [w for _, w in KIND_WEIGHTS]
    prov_rows, gold_rows = [], []
    doc_no, in_doc, doc_len, prev, prev_area = 0, 0, rng.randint(8, 12), "", None
    sec_no = rng.randint(1, 20)
    for i in range(n):
        if in_doc >= doc_len:
            doc_no += 1
            in_doc, doc_len, prev = 0, rng.randint(8, 12), ""
            sec_no = rng.randint(1, 20)
        kind = rng.choices(kinds, weights)[0]
        text, tags, news, abstain, area = make_provision(rng, spec, kind)
        pid = f"{split}-{spec.name}-{i:04d}"
        did = f"{split}-doc-{doc_no:03d}"
        prov_rows.append({
            "provision_id": pid, "doc_id": did, "text": text,
            "heading_path": heading(rng, spec, area, doc_no, sec_no), "previous_provision": prev,
        })
        gold_rows.append({
            "provision_id": pid, "kind": kind, "abstain": abstain,
            "tags": [{"term_id": t, "evidence": e} for t, e in tags],
            "new_terms": [{"parent_id": p, "label_hint": l, "evidence": e} for p, l, e in news],
        })
        prev = text
        in_doc += 1
        sec_no += 1
    for suffix, rows in (("provisions", prov_rows), ("gold", gold_rows)):
        with (outdir / f"{split}.{suffix}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return {"provisions": f"{split}.provisions.jsonl", "gold": f"{split}.gold.jsonl"}


def write_taxonomy_a(spec: Spec, path: Path) -> None:
    path.write_text(json.dumps({"name": "consumer-credit-demo", "terms": spec.terms}, indent=1))


def write_taxonomy_b(spec: Spec, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["term_id", "preferred_label", "description", "alt_labels", "broader_id"])
        for t in spec.terms:
            w.writerow([t["id"], t["label"], t["definition"], "|".join(t["synonyms"]), t["parent_id"] or ""])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    spec_a = Spec("a", "dotted", S.AREAS_A, S.FACETS_A, S.NOVEL_A, S.EVENTS_A, S.ITEMS_A, S.EVENTS2_A, S.AMTS_A,
                  removed_facet="FEES", removed_count=5, children_l1_count=2)
    spec_b = Spec("b", "numeric", S.AREAS_B, S.FACETS_B, S.NOVEL_B, S.EVENTS_B, S.ITEMS_B, S.EVENTS_B, S.AMTS_B,
                  removed_facet="DOCUM", removed_count=5, children_l1_count=4)
    build(spec_a, random.Random(a.seed))
    build(spec_b, random.Random(a.seed + 1))
    write_taxonomy_a(spec_a, out / "taxonomy_a.json")
    write_taxonomy_b(spec_b, out / "taxonomy_b.csv")

    novel_a = [(c, l, p) for c, l, p in S.NOVEL_A]
    spec_a.novel, spec_b.novel = novel_a, [(c, l, p) for c, l, p in S.NOVEL_B]

    manifest = {"splits": {}}
    for split, spec, tfile, seed in (
        ("dev", spec_a, "taxonomy_a.json", a.seed + 10),
        ("heldout", spec_a, "taxonomy_a.json", a.seed + 20),
        ("surprise", spec_b, "taxonomy_b.csv", a.seed + 30),
    ):
        info = gen_split(spec, split, a.n, seed, out)
        info["taxonomy"] = tfile
        manifest["splits"][split] = info
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"taxonomy A: {len(spec_a.terms)} terms | taxonomy B: {len(spec_b.terms)} terms | wrote {out}")


if __name__ == "__main__":
    main()
