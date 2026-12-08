import json

import pytest

from agent.taxonomy.index import Query, TaxonomyIndex
from agent.taxonomy.loader import load_taxonomy, parse_taxonomy
from agent.taxonomy.text import tokens


def test_json_and_csv_packs_load(data_dir):
    a = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    b = load_taxonomy(str(data_dir / "taxonomy_b.csv"))
    assert len(a) > 250 and len(b) > 450
    assert "OBL.DISC.TIMING" in a
    assert any(t.startswith("AML-") for t in b.terms)
    t = a.terms["OBL.DISC.TIMING"]
    assert t.parent_id == "OBL.DISC" and t.synonyms


def test_nested_children_and_label_parents():
    raw = json.dumps({"concepts": [{"code": "X", "name": "Root", "children": [{"code": "X1", "name": "Kid", "altLabel": "a|b"}]}]})
    tax = parse_taxonomy(raw.encode(), "t.json")
    assert tax.parent("X1") == "X" and tax.terms["X1"].synonyms == ("a", "b")
    csv = "id,label,parent\nA,Alpha,\nB,Beta,Alpha\n"
    tax = parse_taxonomy(csv.encode(), "t.csv")
    assert tax.parent("B") == "A"


def test_jsonl_and_missing_ids():
    tax = parse_taxonomy(b'{"label":"One"}\n{"label":"Two","broader":"One"}\n', "t.jsonl")
    assert tax.parent("Two") == "One"


def test_parents_inferred_from_structured_ids_when_no_parent_column():
    csv = "code,name\nOBL,Obligations\nOBL.DISC,Disclosure\nOBL.DISC.TIMING,Timing\nPRV-10,Collection\nPRV-10-011,Threshold\nZZZ.X,Orphan\n"
    tax = parse_taxonomy(csv.encode(), "t.csv")
    assert tax.parent("OBL.DISC.TIMING") == "OBL.DISC" and tax.parent("OBL.DISC") == "OBL"
    assert tax.parent("PRV-10-011") == "PRV-10" and tax.parent("ZZZ.X") is None
    assert tax.meta["hierarchy"] == "inferred from ID structure" and tax.meta["inferred_parents"] == 3


def test_explicit_parent_column_is_never_overridden():
    csv = "id,label,parent_id\nA,Alpha,\nA.B,Beta,\nC,Gamma,A\n"
    tax = parse_taxonomy(csv.encode(), "t.csv")
    assert tax.parent("A.B") is None and tax.parent("C") == "A"
    assert tax.meta["hierarchy"] == "parent column"


def test_loader_meta_reports_mapping_and_problems():
    csv = "Term Code,Preferred Label,Scope Note,Broader,Owner\nA,Alpha,d,,x\nB,Beta,,NOPE,x\nB,Beta again,,A,x\n,,,,x\n"
    tax = parse_taxonomy(csv.encode(), "pack.csv")
    m = tax.meta
    assert m["mapping"]["label"] == "Preferred Label" and m["mapping"]["definition"] == "Scope Note"
    assert m["mapping"]["parent"] == "Broader" and "Owner" in m["unmapped_columns"]
    assert m["duplicate_ids"] == ["B"] and m["dangling_parents"] == [("B", "NOPE")] and m["skipped_rows"] == 1
    assert m["format"] == "csv" and m["source"] == "pack.csv"


def test_check_command(data_dir, tmp_path, capsys):
    from agent.taxonomy.check import main, report

    assert main([str(data_dir / "taxonomy_b.csv"), "--text", "The controller shall delete the data once no longer necessary."]) == 0
    out = capsys.readouterr().out
    assert "hierarchy  : parent column" in out and "label <- preferred_label" in out and "shortlist for --text" in out
    ids_only = tmp_path / "ids.csv"
    ids_only.write_text("id\n" + "\n".join(f"T{i}" for i in range(40)) + "\n")
    assert main([str(ids_only)]) == 1
    flat = parse_taxonomy(("id,label\n" + "".join(f"T{i},Term {i}\n" for i in range(40))).encode(), "flat.csv")
    _, warns, usable = report(flat)
    assert usable and any("no hierarchy found" in w for w in warns)


def test_s3_uri_uses_boto(monkeypatch, data_dir):
    import io
    import sys
    import types

    body = (data_dir / "taxonomy_a.json").read_bytes()

    class FakeS3:
        def list_objects_v2(self, **kw):
            return {"Contents": [{"Key": "pack/taxonomy.json"}, {"Key": "pack/readme.txt"}]}

        def get_object(self, Bucket, Key):
            assert Bucket == "b" and Key == "pack/taxonomy.json"
            return {"Body": io.BytesIO(body)}

    fake = types.SimpleNamespace(client=lambda *_a, **_k: FakeS3())
    monkeypatch.setitem(sys.modules, "boto3", fake)
    from agent.taxonomy.loader import clear_cache

    clear_cache()
    assert len(load_taxonomy("s3://b/pack/")) > 250


def test_shortlist_recall_and_parents(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    idx = TaxonomyIndex(tax)
    reqs = [json.loads(l) for l in (data_dir / "dev.provisions.jsonl").read_text().splitlines()]
    gold = [json.loads(l) for l in (data_dir / "dev.gold.jsonl").read_text().splitlines()]
    hit = tot = 0
    for r, g in zip(reqs, gold):
        c = idx.shortlist(Query(r["text"], " ".join(r["heading_path"]), r["previous_provision"]))
        assert len(c) <= 45
        ids = {x.term_id for x in c}
        for t in g["tags"]:
            tot += 1
            hit += t["term_id"] in ids
    assert hit / tot > 0.8


def test_shortlist_explains_every_candidate(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    idx = TaxonomyIndex(tax)
    q = Query("The creditor shall deliver the loan estimate not later than the third business day after the application.",
              "Regulation Z Disclosures")
    cands = idx.shortlist(q)
    by = {c.term_id: c for c in cands}
    for c in cands:
        if c.source == "hit":
            assert c.found_by in ("keywords", "feedback")
        else:
            assert c.via in by and by[c.via].source == "hit"
            rel = {"parent": tax.parent(c.via) == c.term_id, "child": tax.parent(c.term_id) == c.via,
                   "sibling": tax.parent(c.term_id) == tax.parent(c.via)}
            assert rel[c.source]
    top = cands[0]
    ex = idx.explain(q, top.term_id)
    assert ex["word_score"] > 0 and set(tokens("business day")) <= {w["word"] for w in ex["words"]}
    assert all(w["fields"] and w["from"] == ["provision"] for w in ex["words"] if w["word"] in tokens("business day"))
    assert ex["word_score"] + ex["parent_bonus"] == pytest.approx(float(idx._bm25(idx._qweights(q))[idx.pos[top.term_id]]), rel=1e-3)


def test_dense_fusion_uses_embedder(data_dir, tmp_path):
    import numpy as np

    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    calls = []

    def emb(texts):
        calls.append(len(texts))
        rng = np.random.default_rng(0)
        return rng.normal(size=(len(texts), 8))

    idx = TaxonomyIndex(tax, embedder=emb, embed_key="m", cache_dir=str(tmp_path))
    idx.shortlist(Query("The creditor shall provide the loan estimate"))
    TaxonomyIndex(tax, embedder=emb, embed_key="m", cache_dir=str(tmp_path))  # term vectors come from disk cache
    assert calls.count(len(tax)) == 1
