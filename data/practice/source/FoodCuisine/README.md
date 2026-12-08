# Food Service and Cuisine Standards Regulations: practice dataset

An invented dataset for practising the "Tag the Rulebook" agent. The Regulations, the "Valdoro" cheese name, section numbers and all figures are fictional. The JSON field names are my guess at a sensible format, so rename them to match the official spec once it is published.

## Files

| File | What it is |
|---|---|
| `taxonomy.csv` | 57 terms in 3 levels (11 groups, some with sub-groups). Columns: `id`, `label`, `definition`, `parent_id`. |
| `provisions.jsonl` | 55 provisions: `provision_id`, `heading_path`, `previous_provision`, `text`. |
| `expected_output.jsonl` | The answer key: tags, new term proposals and abstains per provision. |
| `cases.csv` | The kind of challenge each provision poses (kept separate so your agent never sees it). |
| `validate.py` | Checks an output file against the brief's rules. |
| `score.py` | Scores an output file against the answer key, overall and by case type. |

## Run it

```
python validate.py expected_output.jsonl   # sanity check on the key itself
python validate.py my_output.jsonl         # does your agent follow the rules?
python score.py my_output.jsonl            # how close is it to the key?
```

## What makes this harder than a basic set

| Case type | Count | What it tests |
|---|---|---|
| single | 37 | A clear tag with a short, exact quote |
| near-duplicate | 5 | Terms that sit close together: Temperature log keeping vs the temperature limits, allergen controls vs general cross-contamination, "traditional" and "organic" claims vs descriptive claims, supervisor vs certification |
| multi | 3 | Several tags in one provision |
| context | 1 | "The same applies to food displayed at a buffet" only makes sense with the previous provision |
| exception | 1 | A carve-out (sushi rice) that should be tagged as an exemption, not as a temperature rule |
| new-term | 3 | Clear meaning, no taxonomy term: a raw-food menu warning, surplus food donation, delivery packaging |
| new-term-repeat | 1 | The same gap appears twice (donation). A good agent proposes one term and groups the evidence |
| abstain | 2 | A vague sentence ("kept in good condition") and one that points at a subsection that is not shown |
| no-tag | 2 | Citation and commencement clauses: empty lists, not abstains |

The definitions in the taxonomy include short scope notes (for example "not the temperature limits themselves") so a careful agent can separate near-duplicates.

## Judgement calls in the answer key

- A few second tags carry low confidence (0.5 to 0.6), for example "Descriptive claims" on the "traditional" provision. They exist to see whether an agent flags weak matches for review instead of treating them as certain. If you would rather score only the strong tags, filter the key to confidence of 0.7 or more.
- Only one tag is expected per term per provision, with one quote.
- `score.py` matches new-term proposals only at the provision level (was one made or not), because a proposed label is hard to compare automatically. Read the proposals by hand.

## Ideas for going further

- Write a second taxonomy for the same Regulations with different ID style and depth, and check your agent works with no code changes.
- Remove a few terms (for example `LBL.LANG`) from the taxonomy and see whether the agent proposes them as new terms instead of forcing a wrong tag.
- Add provisions that cross-reference other sections, or that have two competing readings.
