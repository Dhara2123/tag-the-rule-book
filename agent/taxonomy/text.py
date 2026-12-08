from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[a-z0-9]+")

STOP = frozenset(
    """a an the of to in on or and for by with as at from that this these those is are be been was were it its
    any each such shall may must not no than then which who whom whose where when into upon under over per
    other all if so but their his her they them he she we you our your has have had do does done can will would
    should could also only more most less least both either neither one two three section paragraph part""".split()
)

_SUFFIXES = ("ations", "ation", "ments", "ment", "ities", "ity", "ings", "ing", "ness", "ions", "ion", "ies", "ied",
             "ers", "er", "ed", "es", "ly", "s")


def stem(w: str) -> str:
    if len(w) <= 3:
        return w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[: -len(suf)]
            if suf in ("ies", "ied"):
                return base + "y"
            return base
    return w


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def surface_map(s: str) -> dict[str, str]:
    """Stemmed token -> the first original word it came from, for showing matches in readable form."""
    out: dict[str, str] = {}
    for w in _WORD.findall(unicodedata.normalize("NFKC", s).lower().replace("'", "")):
        if w not in STOP:
            out.setdefault(stem(w), w)
    return out


def tokens(s: str, keep_stop: bool = False) -> list[str]:
    s = unicodedata.normalize("NFKC", s).lower().replace("'", "")
    out = []
    for w in _WORD.findall(s):
        if not keep_stop and w in STOP:
            continue
        out.append(stem(w))
    return out
