#!/usr/bin/env python3
"""Check a taxonomy pack before using it: what was loaded, how columns were mapped, and what looks wrong.

  python -m agent.taxonomy.check                                   # TAXONOMY_URI (default: taxonomy A)
  python -m agent.taxonomy.check s3://bucket/pack/ --text "The creditor shall ..."

Exit code 1 when the pack is unusable for tagging (no labels, or IDs only), 0 otherwise.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

from .index import Query, TaxonomyIndex
from .loader import load_taxonomy
from .models import Taxonomy


def report(tax: Taxonomy) -> tuple[list[str], list[str], bool]:
    """(report lines, warnings, usable)."""
    m = tax.meta
    n = len(tax)
    depths = Counter(tax.depth(t) for t in tax.terms)
    leaves = sum(1 for t in tax.terms if tax.is_leaf(t))
    no_def = sum(1 for t in tax.terms.values() if not t.definition)
    no_syn = sum(1 for t in tax.terms.values() if not t.synonyms)
    label_is_id = sum(1 for t in tax.terms.values() if t.label == t.id)
    mapping = m.get("mapping", {})
    examples = list(tax.terms)[:: max(n // 4, 1)][:4]

    lines = [
        f"source     : {m.get('uri', '?')}  ({m.get('source', '?')}, {m.get('format', '?')})",
        f"name       : {tax.name}   digest {tax.digest}",
        f"terms      : {n}   roots {len(tax.roots)}   leaves {leaves}   levels {max(depths)}",
        "per level  : " + ", ".join(f"L{d}={c}" for d, c in sorted(depths.items())),
        f"hierarchy  : {m.get('hierarchy', '?')}"
        + (f" ({m['inferred_parents']} parents inferred)" if m.get("inferred_parents") else ""),
        "columns    : " + ", ".join(f"{f} <- {mapping[f]}" if f in mapping else f"{f} <- (none)"
                                    for f in ("id", "label", "definition", "synonyms", "parent")),
        f"unmapped   : {', '.join(m.get('unmapped_columns', [])) or '(none)'}",
        f"ID examples: {', '.join(examples)}",
        f"coverage   : definitions {n - no_def}/{n}, synonyms {n - no_syn}/{n}",
    ]
    warns: list[str] = []
    usable = True
    if "label" not in mapping or label_is_id == n:
        warns.append("no label column recognised; terms have only IDs. Add the column name to LABEL_KEYS in "
                     "agent/taxonomy/loader.py")
        usable = False
    if "id" not in mapping:
        warns.append("no ID column recognised; labels are used as IDs, so replies will contain labels, not the "
                     "pack's term IDs. Add the column name to ID_KEYS in agent/taxonomy/loader.py")
    if m.get("hierarchy") == "none (flat list)" and n > 30:
        warns.append("no hierarchy found (no parent column, nested children, or structured IDs); shortlist "
                     "expansion and parent/child handling are off. Add the parent column name to PARENT_KEYS")
    if m.get("duplicate_ids"):
        d = m["duplicate_ids"]
        warns.append(f"{len(d)} duplicate IDs (last row wins): {', '.join(d[:5])}")
    if m.get("dangling_parents"):
        d = m["dangling_parents"]
        warns.append(f"{len(d)} parent references match no term ID or label (treated as roots): "
                     + ", ".join(f"{c}->{p}" for c, p in d[:5]))
    if m.get("skipped_rows"):
        warns.append(f"{m['skipped_rows']} rows had neither an ID nor a label and were skipped")
    if no_def > 0.8 * n:
        warns.append("most terms have no definition; matching relies on labels and synonyms only. "
                     "Check whether the definition column has a name missing from DEF_KEYS")
    if m.get("unmapped_columns"):
        warns.append("some columns were not used; check none of them holds labels, definitions, synonyms or parents")
    return lines, warns, usable


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("uri", nargs="?", default=os.environ.get("TAXONOMY_URI", "data/synthetic/taxonomy_a.json"))
    ap.add_argument("--text", default="", help="also show the shortlist for this provision text")
    ap.add_argument("--heading", default="", help="heading path for --text")
    a = ap.parse_args(argv)
    try:
        tax = load_taxonomy(a.uri, use_cache=False)
    except Exception as e:
        print(f"FAILED to load {a.uri}: {type(e).__name__}: {e}")
        return 1
    lines, warns, usable = report(tax)
    print("\n".join(lines))
    print("\nwarnings:" if warns else "\nwarnings: none")
    for w in warns:
        print(f"  - {w}")
    if a.text:
        cands = TaxonomyIndex(tax).shortlist(Query(text=a.text, heading=a.heading.replace(" > ", " ")))
        print(f"\nshortlist for --text ({len(cands)} candidates, top 10):")
        for c in cands[:10]:
            how = c.found_by if c.source == "hit" else f"{c.source} of {c.via}"
            print(f"  {c.term_id:<24} {tax.terms[c.term_id].label}  [{how}]")
        print("  (open the editor console for the full list and the words that matched each term)")
    print("\nOK: usable for tagging" if usable else "\nNOT USABLE as loaded; fix the warnings above")
    return 0 if usable else 1


if __name__ == "__main__":
    sys.exit(main())
