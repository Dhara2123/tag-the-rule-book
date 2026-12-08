# Animal Care and Wildlife Act: practice dataset

A small, invented dataset for practising the "Tag the Rulebook" agent. The Act, its sections and all numbers are fictional. The field names in the JSON files are my own guess at a sensible format, so rename them to match the official spec once it is published.

## Files

| File | What it is |
|---|---|
| `taxonomy.csv` | 33 terms in 8 groups. Columns: `id`, `label`, `definition`, `parent_id`. Top-level terms have an empty parent. |
| `provisions.jsonl` | 16 provisions, one JSON object per line: `provision_id`, `heading_path`, `previous_provision`, `text`. |
| `expected_output.jsonl` | The answer an ideal agent would give for each provision (the answer key). |
| `validate.py` | Checks any output file against the brief's rules. Run `python validate.py my_output.jsonl`. |

## What the provisions are designed to test

| Provision | Tests |
|---|---|
| P01, P02, P03, P04, P05, P06, P15, P16 | Plain single tags with clear evidence |
| P07, P08, P14 | Several tags in one provision, including a weaker, lower-confidence one |
| P09 (microchipping), P10 (emergency evacuation) | New term proposals: clear meaning, no fitting term in the taxonomy |
| P11 | Needs the previous provision: "The same limit applies to cats" only makes sense with the breeding-limit text before it |
| P12 | Abstain: "Such animals shall be dealt with as the council directs" is ambiguous even with context |
| P13 | Nothing to tag: an administrative sentence returns empty lists, not an abstain |

## Checks the validator runs

1. Every line is valid JSON.
2. Every `term_id` exists in the taxonomy (an invented ID is an error).
3. Every `evidence` string appears word for word in the provision text.
4. Confidence is a number from 0 to 1.
5. New term proposals have a label, a real parent term, a rationale and evidence, and the label is not already in the taxonomy.
6. An abstain has a reason.

## Ideas for extending it

- Add 20 or more provisions, including tricky ones: two near-duplicate terms, definitions, exceptions and cross-references.
- Hide a few terms from the taxonomy to see whether your agent proposes them as new terms.
- Make a second taxonomy for a different domain (for example food safety) and run the same agent with no code changes.
- Score your agent: precision and recall of tags against `expected_output.jsonl`, how often it abstains, and tokens used per provision.
