"""Load a taxonomy pack from a bundled path or S3, in JSON / JSONL / CSV / TSV, with tolerant column names."""
from __future__ import annotations

import csv
import io
import json
import os
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .models import Taxonomy, Term

ID_KEYS = ("id", "term_id", "termid", "code", "identifier", "uri", "notation", "concept_id", "key", "term_code",
           "concept_code", "node_id", "taxonomy_id", "tag_id", "category_id", "category_code", "term_key")
LABEL_KEYS = ("label", "preferred_label", "preflabel", "prefLabel", "name", "title", "term", "pref_label", "term_name",
              "term_label", "concept_name", "display_name", "category_name", "tag_name")
DEF_KEYS = ("definition", "description", "scope_note", "scopenote", "desc", "notes", "comment", "definition_text",
            "term_definition", "long_description", "explanation", "guidance")
SYN_KEYS = ("synonyms", "alt_labels", "altlabels", "altLabel", "aliases", "alternative_labels", "keywords", "synonym",
            "alternate_labels", "alias", "also_known_as", "related_terms")
PARENT_KEYS = ("parent_id", "parent", "broader_id", "broader", "parentid", "parent_term_id", "parent_code",
               "broader_code", "broader_term", "parent_term", "parent_key", "parent_concept_id", "parent_node_id",
               "parent_category_id")
CHILD_KEYS = ("children", "narrower", "subterms")

_lock = threading.Lock()
_memo: dict[str, Taxonomy] = {}


FIELDS = {"id": ID_KEYS, "label": LABEL_KEYS, "definition": DEF_KEYS, "synonyms": SYN_KEYS, "parent": PARENT_KEYS}
ID_SEPARATORS = ".-_/:"


def _match(row: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    """(original column name, value) of the first alias with a non-empty value."""
    lower = {str(k).lower().replace(" ", "_"): (k, v) for k, v in row.items()}
    for k in keys:
        hit = lower.get(k.lower())
        if hit is not None and hit[1] not in (None, ""):
            return str(hit[0]), hit[1]
    return None, None


def _get(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    return _match(row, keys)[1]


def _id_parent(tid: str, ids: set[str]) -> str | None:
    """Longest proper prefix of a structured ID that is itself a term: OBL.DISC.TIMING -> OBL.DISC, PRV-10-011 -> PRV-10."""
    for i in range(len(tid) - 1, 0, -1):
        if tid[i] in ID_SEPARATORS and tid[:i] in ids:
            return tid[:i]
    return None


def _syns(v: Any) -> tuple[str, ...]:
    if v is None:
        return ()
    if isinstance(v, (list, tuple)):
        return tuple(str(x).strip() for x in v if str(x).strip())
    s = str(v)
    for sep in ("|", ";"):
        if sep in s:
            return tuple(p.strip() for p in s.split(sep) if p.strip())
    return tuple(p.strip() for p in s.split(",") if p.strip())


def _flatten(items: list[dict], parent: str | None = None) -> list[dict]:
    rows: list[dict] = []
    for it in items:
        it = dict(it)
        kids = None
        for ck in CHILD_KEYS:
            if ck in it and isinstance(it[ck], list):
                kids = it.pop(ck)
        if parent is not None and _get(it, PARENT_KEYS) is None:
            it["parent_id"] = parent
            it["_nested"] = True
        rows.append(it)
        if kids and all(isinstance(k, dict) for k in kids):
            rows.extend(_flatten(kids, str(_get(it, ID_KEYS))))
    return rows


def _rows_from_json(obj: Any) -> tuple[list[dict], str]:
    name = "taxonomy"
    if isinstance(obj, dict):
        name = str(obj.get("name") or obj.get("title") or name)
        for k in ("terms", "concepts", "nodes", "items", "taxonomy", "data"):
            if k in obj and isinstance(obj[k], list):
                obj = obj[k]
                break
        else:
            if all(isinstance(v, dict) for v in obj.values()):
                obj = [{"id": k, **v} for k, v in obj.items()]
            else:
                raise ValueError("unrecognised taxonomy JSON layout")
    if not isinstance(obj, list):
        raise ValueError("unrecognised taxonomy JSON layout")
    return _flatten(obj), name


def parse_taxonomy(raw: bytes, filename: str, name: str | None = None) -> Taxonomy:
    ext = Path(filename).suffix.lower()
    text = raw.decode("utf-8-sig")
    tname = name or Path(filename).stem
    if ext == ".jsonl":
        rows = _flatten([json.loads(l) for l in text.splitlines() if l.strip()])
    elif ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        rows = list(csv.DictReader(io.StringIO(text), delimiter=delim))
    else:
        rows, jname = _rows_from_json(json.loads(text))
        tname = name or jname
    tax = build_taxonomy(rows, tname)
    tax.meta.update(source=filename, format=ext.lstrip(".") or "json")
    return tax


def build_taxonomy(rows: list[dict], name: str = "taxonomy") -> Taxonomy:
    raw_terms: list[tuple[str, str, str, tuple[str, ...], str | None]] = []
    columns: dict[str, None] = {}
    used: dict[str, dict[str, int]] = {f: {} for f in FIELDS}
    nested = False
    skipped = 0
    for r in rows:
        for k in r:
            if not str(k).startswith("_"):
                columns.setdefault(str(k))
        nested |= bool(r.get("_nested"))
        found = {}
        for f, keys in FIELDS.items():
            col, val = _match(r, keys)
            found[f] = val
            if col is not None and not (f == "parent" and r.get("_nested")):
                used[f][col] = used[f].get(col, 0) + 1
        tid, label, par = found["id"], found["label"], found["parent"]
        if tid is None and label is None:
            skipped += 1
            continue
        if tid is None:
            tid = label
        if label is None:
            label = tid
        raw_terms.append((str(tid).strip(), str(label).strip(), str(found["definition"] or "").strip(),
                          _syns(found["synonyms"]), str(par).strip() if par is not None else None))

    counts: dict[str, int] = {}
    for t in raw_terms:
        counts[t[0]] = counts.get(t[0], 0) + 1
    ids = set(counts)
    by_label = {t[1].lower(): t[0] for t in raw_terms}
    has_parents = any(t[4] is not None for t in raw_terms)
    terms: dict[str, Term] = {}
    dangling: list[tuple[str, str]] = []
    inferred = 0
    for tid, label, d, syn, par in raw_terms:
        if par is not None and par not in ids:
            resolved = by_label.get(par.lower())
            if resolved is None:
                dangling.append((tid, par))
            par = resolved
        if par is None and not has_parents:
            par = _id_parent(tid, ids)
            inferred += par is not None
        if par == tid:
            par = None
        terms[tid] = Term(id=tid, label=label, definition=d, synonyms=syn, parent_id=par)
    if not terms:
        raise ValueError("taxonomy is empty")
    if nested:
        hierarchy = "nested children"
    elif has_parents:
        hierarchy = "parent column"
    elif inferred:
        hierarchy = "inferred from ID structure"
    else:
        hierarchy = "none (flat list)"
    meta = {
        "columns": list(columns),
        "mapping": {f: max(c, key=c.get) for f, c in used.items() if c},
        "unmapped_columns": [c for c in columns if not any(c in u for u in used.values())
                             and str(c).lower() not in CHILD_KEYS],
        "hierarchy": hierarchy, "inferred_parents": inferred,
        "duplicate_ids": sorted(t for t, n in counts.items() if n > 1),
        "dangling_parents": dangling, "skipped_rows": skipped,
    }
    return Taxonomy(terms=terms, name=name, meta=meta)


def _read_s3(uri: str) -> tuple[bytes, str]:
    import boto3

    u = urlparse(uri)
    s3 = boto3.client("s3")
    key = u.path.lstrip("/")
    if key == "" or key.endswith("/"):
        resp = s3.list_objects_v2(Bucket=u.netloc, Prefix=key)
        cands = [o["Key"] for o in resp.get("Contents", []) if o["Key"].lower().endswith((".json", ".jsonl", ".csv", ".tsv"))]
        if not cands:
            raise FileNotFoundError(f"no taxonomy file under {uri}")
        cands.sort(key=lambda k: ("taxonom" not in k.lower(), k))
        key = cands[0]
    body = s3.get_object(Bucket=u.netloc, Key=key)["Body"].read()
    return body, key


def _read_local(path: str) -> tuple[bytes, str]:
    p = Path(path)
    if p.is_dir():
        cands = sorted(c for c in p.iterdir() if c.suffix.lower() in (".json", ".jsonl", ".csv", ".tsv"))
        cands.sort(key=lambda c: "taxonom" not in c.name.lower())
        if not cands:
            raise FileNotFoundError(f"no taxonomy file under {path}")
        p = cands[0]
    return p.read_bytes(), p.name


def load_taxonomy(uri: str, use_cache: bool = True) -> Taxonomy:
    uri = os.path.expanduser(uri)
    with _lock:
        if use_cache and uri in _memo:
            return _memo[uri]
    raw, fname = _read_s3(uri) if uri.startswith("s3://") else _read_local(uri)
    tax = parse_taxonomy(raw, fname)
    tax.meta["uri"] = uri
    with _lock:
        _memo[uri] = tax
    return tax


def clear_cache() -> None:
    with _lock:
        _memo.clear()
