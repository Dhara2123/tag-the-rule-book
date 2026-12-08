# Tag the Rulebook

Taxonomy-agnostic tagger for regulatory provisions. One provision in, one strict JSON reply out: tags grounded in
verbatim evidence, new-term proposals when nothing fits, or an honest abstain that routes the provision to an editor.
Runs on AgentCore Runtime. `LLM_PROVIDER` picks the model client: `openai` (default) for any OpenAI-compatible
endpoint in `LITELLM_BASE_URL`, or the OpenAI API directly when that is empty; `bedrock` for Amazon Bedrock
(`us.anthropic.claude-sonnet-4-6`) with a TR AI Platform key locally and the runtime's IAM role when deployed.

**Track: editor experience, with a closed loop.** Editors review the first pass in the editor console. Every decision
they save becomes a precedent the tagger uses on similar provisions, a label for recalibrating confidence, and input
to a taxonomy-gap report. The more editors review, the more consistent and better calibrated the agent gets.

## Challenge coverage

| Challenge line | Where it is handled |
| --- | --- |
| One provision in (text, heading path, previous provision); taxonomy loaded by the agent, bundled or S3 | `agent/schema.py` `ProvisionRequest`; `agent/taxonomy/loader.py` (`TAXONOMY_URI`: file, folder or `s3://`; JSON, JSONL, CSV, TSV; column aliases) |
| Works with different documents and taxonomies, no fixed list | No term IDs in code or prompt; the surprise stand-in (`taxonomy_b.csv`, different domain, ID style, format) is scored separately; `python -m agent.taxonomy.check` validates a new pack; parents inferred from structured IDs when there is no parent column |
| Shortlist from a taxonomy too big for a prompt | `agent/taxonomy/index.py`: BM25 + optional embeddings, fused, expanded with parents, siblings, children (about 45 of 300 to 520 terms) |
| Decide and ground each tag | One model call (`agent/tagger/prompt.py`), then `agent/tagger/validate.py` snaps evidence to an exact substring or drops the tag |
| Strict JSON, nothing else | `ProvisionResult` with `extra="forbid"`; any failure becomes a valid abstain |
| Term IDs must exist; invented ID is an error | Validator drops IDs that are not in the taxonomy or were not offered |
| New term proposals (label, parent, rationale, evidence) | Prompt rule 6; validator checks the parent, the verbatim evidence and near-duplicate labels; labels kept consistent per document and across documents once approved |
| Abstain with a reason | Model abstain, low confidence, or nothing valid; the reason names the closest candidates so the editor starts from a shortlist |
| Editor accepts, rejects, fixes tags, approves new terms | Editor console (`editor/`): accept, reject, replace, add from a text selection, approve or edit new terms, bulk-accept high confidence, export |
| Tag accuracy (40%, half on the surprise taxonomy) | Hierarchy-aware shortlist, specific-over-parent rule, parent removal; `evals/run_eval.py` prints dev and surprise and the 50/50 combined F1 |
| Grounding and validity (15%) | Verbatim evidence by construction; `--judge` runs an LLM judge locally |
| Cost efficiency (15%) | About 45 candidates instead of the whole taxonomy, one call per provision, optional cascade; `--baseline` shows the ratio (offline: about 0.17x the naive baseline's cost) |
| Honesty (5%) | Calibration curve fitted on dev (`--fit-calibration`) or on editor decisions; abstain thresholds; rejected-by-editor cap |
| Demo and editor judging (25%) | Editor console, gap report, per-run editor queue (`editor_<split>.md`), token and cost per provision |
| AgentCore tie-breakers (Faithfulness, InstructionFollowing, ToolSelectionAccuracy, ToolParameterAccuracy) | Each step is a GenAI tool span (`load_taxonomy`, `search_taxonomy`, `lookup_editor_precedents`, `validate_tags`) with arguments and results; the model call is a `chat` span with prompt, completion and token usage |
| One provision = one call = one trace; one document = one session | `agent/app.py`; `runtimeSessionId` is the document, the service keeps the previous provision and new-term labels per session |
| Every model call through the LiteLLM proxy | `LLM_PROVIDER=openai` with `LITELLM_BASE_URL` + `LITELLM_API_KEY` (hackathon-day setting) |
| No dev gold in prompts, no hand-labelled test data | Gold is read only by `evals/`; editor memory is off by default and `run_eval` warns when it is on |

## What sets this apart

1. **The agent learns from editors without retraining.** Saved reviews are precedents: accepted terms join the
   shortlist, the prompt shows how editors handled similar wording, and a term an editor rejected on near-identical
   wording is capped at 0.4 confidence. Approved new-term labels are reused across documents.
2. **Confidence means something.** A monotone calibration curve (isotonic regression) maps the model's stated
   confidence to the observed acceptance rate. It is fitted on dev gold for the hackathon and on editor accept or reject
   decisions in production (`python -m editor.calibrate`). Keep and abstain thresholds stay on the model's own scale,
   so calibration improves honesty without costing recall. Offline example on held-out: same F1, expected calibration
   error 0.69 to 0.04, confident-wrong rate 0.94 to 0.
3. **Abstains are useful.** The reason lists the closest candidates, and the console shows taxonomy terms for the
   provision without a model call, so the editor picks instead of searching.
4. **Taxonomy gaps, not just one-off proposals.** New-term proposals are grouped by parent and label or evidence
   similarity across provisions and documents, with counts and examples, in the console and in each run's report.
5. **Editor effort is measured, not claimed.** Every eval run reports, per confidence threshold, the share of
   provisions an editor could bulk-accept, how many of those tags are right, and how many provisions are fully
   correct, then names the lowest threshold that meets a target precision (`--target-precision`, default 95%). Set
   that value as `AUTO_ACCEPT_THRESHOLD` and the console's "Accept all" button and queue use it. The console also
   shows average seconds per manual review and the minutes the bulk-acceptable provisions save.
6. **Trace-native.** Pipeline steps appear as tool calls in AgentCore Observability, so the built-in evaluators can
   score tool selection and parameters and check faithfulness against the actual prompt.

## How it works

```
request -> load taxonomy (bundled / S3, cached) -> hybrid shortlist (BM25 + optional embeddings + hierarchy)
        -> editor precedents (optional) -> ONE LLM call over ~45 candidates -> deterministic validator
        -> calibrated confidence -> strict JSON
                                            ^
editor console: accept / reject / replace / approve -> reviews/decisions.jsonl (EDITOR_MEMORY)
```

- The model never sees the full taxonomy and cannot invent IDs: code shortlists, the model chooses from the shortlist,
  code enforces validity.
- Validator (`agent/tagger/validate.py`): drops unknown / un-offered IDs, snaps evidence to an exact substring of the
  provision (or drops the tag), removes a parent when its child shares the evidence, checks new-term parents and
  near-duplicate labels, caps confidence when retrieval support is weak, and converts "nothing valid left" or low
  confidence into an abstain with a reason.
- Any exception or unparseable model output yields a valid abstain reply, so the contract is never broken.
- Cost levers: a compact shortlist (about 40 terms instead of the whole taxonomy), one call per provision, a cached term
  index, and an optional cascade (`ESCALATION_MODEL`) used only when the first pass abstains or is low-confidence.
- Sessions: `runtimeSessionId` is the document. The service remembers the previous provision (if the request omits it)
  and keeps new-term proposals consistent across a document (near-duplicate labels collapse to the first label).

## Reply format

```json
{"provision_id": "p1",
 "tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.86, "evidence": "not later than the third business day after ..."}],
 "new_terms": [{"label": "...", "parent_id": "OBL.DISC", "rationale": "...", "evidence": "..."}],
 "abstain": {"abstained": false, "reason": ""}}
```

Request: `provision_id`, `text`, `heading_path` (list or "A > B > C"), `previous_provision`, optional `doc_id`.
The taxonomy is not sent; it comes from `TAXONOMY_URI` (file, directory, or `s3://bucket/prefix/`; JSON, JSONL, CSV or
TSV; column names such as `id/term_id/code`, `label/preferred_label/name`, `definition/description`,
`synonyms/alt_labels`, `parent_id/broader_id`, or nested `children`).

## Quick start (macOS, zsh)

This machine has `python3` and `pip3` but no `python` or `pip` commands, so every command below uses `python3`.
Tested with Python 3.12.9 (the project needs 3.11+).

Run everything from the project root:

```bash
cd ~/Desktop/tag-the-rulebook
```

### 1. Install dependencies

```bash
python3 -m pip install -r requirements.txt pytest
```

Optional, isolated environment (recommended). After activating, `python` and `pip` work normally:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
```

Run `deactivate` to leave the venv. Use `source .venv/bin/activate` again in each new terminal.

### 2. Run the tests (no network or API key needed)

```bash
python3 -m pytest -q          # expect: 47 passed
```

### 3. Offline evaluation (no API key needed)

```bash
python3 -m evals.run_eval --split all --llm offline   # heuristic stand-in model, checks the plumbing only
python3 -m evals.tune --stage retrieval                # shortlist recall vs size
```

Each eval run writes to `runs/<timestamp>/` (gitignored).

### 4. Synthetic data (optional)

`data/synthetic/` is already committed. Regenerate it only if you need to, since it overwrites the files:

```bash
python3 scripts/gen_synthetic.py                       # writes to data/synthetic/ (deterministic)
```

### 5. Configure the model API key (needed for real runs)

```bash
cp .env.example .env
```

**Amazon Bedrock through the TR AI Platform (works for this app).** Set these in `.env`:

```bash
LLM_PROVIDER=bedrock
ESSO_TOKEN=your-esso-token
```

The other Bedrock settings are pre-filled: `BEDROCK_MODEL=us.anthropic.claude-sonnet-4-6`,
`AIP_TOKEN_ENDPOINT=https://aiplatform.gcs.int.thomsonreuters.com/v1/bedrock/token`, `AIP_WORKSPACE_ID` and
`AIP_ACCOUNT` (the same workspace as the UltraTax `remote_diagnostics_dynamodb_poc` branch). The tagger sends your
eSSO token to the AI Platform, gets a short-term Bedrock key (reused for about an hour), and calls Bedrock with it.
If you already have a Bedrock key, add `AWS_BEARER_TOKEN_BEDROCK=...` instead; it skips minting. You need to be on
the TR network or VPN to mint. The eSSO token expires; when minting fails with 401, refresh it in `.env`.

**TR AI gateway (`LLM_PROVIDER=openai`).** `LITELLM_BASE_URL=https://tr-developer-ai-gateway.int.thomsonreuters.com`
with `LITELLM_API_KEY=dt-{employeeid}-{accesstoken}` and `MODEL_NAME=gpt-5.5`. The gateway only accepts approved
developer tools (Claude Code, Codex, ...), so this app gets `403 Only approved developer tools are permitted`.

**OpenAI directly (`LLM_PROVIDER=openai`).** Leave both `LITELLM_*` settings empty and set `OPENAI_API_KEY=sk-...`.

Set `PRICE_IN_PER_1M` / `PRICE_OUT_PER_1M` to your model's prices, otherwise cost numbers use the old
gpt-4o-mini defaults.

Values must not contain `<...>` brackets or unquoted spaces (`<` is a redirect in zsh). Then load the file
into your current shell:

```bash
set -a; source .env; set +a
```

Repeat the `source` line in every new terminal. `.env` is local only; never commit it.

### 6. Real evaluation with the model (needs step 5)

`--llm litellm` means "the real model client", whichever `LLM_PROVIDER` selects.
Try a small sample first to check the key and model before a full run:

```bash
python3 -m evals.run_eval --split dev --llm litellm --limit 5
python3 -m evals.run_eval --split all --llm litellm --baseline --judge
python3 -m evals.tune --stage policy --llm litellm --split dev   # thresholds, re-using cached model replies
```

### 7. Run the tagger from the command line

```bash
python3 -m agent.cli --offline --text "The creditor shall provide the consumer with the loan estimate not later than the third business day after the creditor receives the consumer's written application." --heading "Part 1026 > Disclosure"
```

Drop `--offline` to use the real model (needs step 5). `--file requests.jsonl` processes a JSONL file instead.

### 8. Run the local AgentCore server

```bash
python3 -m agent.app          # serves POST /invocations on http://localhost:8080
```

In a second terminal:

```bash
curl -s localhost:8080/invocations -H 'content-type: application/json' \
  -d '{"provision_id":"p1","text":"The creditor shall provide the consumer with the loan estimate not later than the third business day after the creditor receives the consumer'"'"'s written application.","heading_path":"Part 1026 > Disclosure"}'
```

Stop the server with `Ctrl+C` in its terminal. If it is still running in another terminal, find and stop it:

```bash
lsof -nP -iTCP:8080 -sTCP:LISTEN     # note the PID column
kill <PID>
```

### 9. Editor console (review the first pass)

Review an eval run (any `runs/<timestamp>` folder from step 3 or 6):

```bash
python3 -m editor.server --run runs/<timestamp> --split dev
# open http://127.0.0.1:8090
```

Review your own document: a JSONL of requests (`provision_id`, `text`, `heading_path`, `previous_provision`,
`doc_id`). It is tagged on start; `--llm litellm` uses the real model, the default `offline` uses the stand-in:

```bash
python3 -m editor.server --provisions my_doc.jsonl --llm litellm
```

In the console:

- **Review queue**, ordered abstains first, then new terms, low confidence, high confidence. Evidence is highlighted
  in the provision text, one colour per tag.
- Per tag: **Accept**, **Reject**, **Replace** (search the taxonomy by words or ID). Select words in the provision and
  press **Add tag from selection** to add a missed tag with that evidence.
- New term proposals: edit the label or rationale, **Approve** or **Reject**.
- Abstains show the agent's reason and the closest taxonomy terms (computed without a model call).
- **Accept all high-confidence** reviews every untouched provision whose tags are all 0.6 or above in one click.
- **Taxonomy gaps** tab groups new-term proposals across provisions. **Try a provision** tags a pasted provision live.
- **How the shortlist was built** (under each provision) lists every candidate term the AI was offered and why: the
  words searched, each term's matching words and where they appear (name, other words, description, parent path), whether
  it came from the word search, the second search, as a parent, sibling or child of a hit, or from an editor precedent,
  and which ones the AI chose and the editor kept. Terms the editor added that were not on the list are flagged as
  search misses. Click a row to highlight its matching words. No model call; `GET /api/shortlist?key=...`.
- **Export reviewed tags** downloads the reviewed result as JSONL.
- Keys: `j`/`k` move, `a` accept all and next, `Enter` save and next, `1`-`9` toggle a tag.

Saves go to `reviews/decisions.jsonl` (change with `--decisions`). The console's own live tagging uses them right
away. To let the CLI, local server or deployed agent use them too, set `EDITOR_MEMORY=reviews/decisions.jsonl`.
Keep `EDITOR_MEMORY` empty for scored eval runs, and never review the provisions you are scoring.

### 10. Calibrate confidence

Fit the curve on dev, then check it on the held-out split:

```bash
python3 -m evals.run_eval --split dev --llm litellm --fit-calibration agent/calibration.json
python3 -m evals.run_eval --split heldout --llm litellm      # compare ece and confident_wrong_rate
```

`agent/calibration.json` is picked up automatically, locally and in the deployed image. Delete it (or set
`CALIBRATION_FILE=` empty) to turn calibration off. In production, refit from editor decisions instead of gold:

```bash
python3 -m editor.calibrate --decisions reviews/decisions.jsonl --out agent/calibration.json
```

### Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `zsh: command not found: python` or `pip` | Use `python3` and `python3 -m pip`, or activate the venv (step 1). |
| `zsh: command not found: timeout` | macOS has no `timeout` command. Run the command without it. |
| `zsh: parse error` or `no such file or directory` when loading `.env` | A placeholder still has `<...>` brackets or unquoted spaces. Fix the value (step 5). |
| Server or CLI returns `"Internal error while tagging"` with `abstained: true` | The API key is not set in the shell that started it. Load `.env` first (step 5). The real error is printed in that terminal's log. |
| `Address already in use` on port 8080 | Another server is running. Stop it (see step 8). |
| `openai.AuthenticationError` (401) "Token format is invalid" | `LITELLM_API_KEY` is empty or not in the `dt-{employeeid}-{accesstoken}` format. |
| `openai.AuthenticationError` (401) "Token is invalid or expired" | The gateway token is wrong or expired. Get a new one, update `.env`, and run the `source` line again. |
| `openai.APIConnectionError` or timeout with the TR gateway | You are not on the TR network or VPN. |
| `openai.PermissionDeniedError` (403) "Only approved developer tools are permitted" | The TR gateway blocks apps. Use `LLM_PROVIDER=bedrock` (step 5). |
| `AIP_TOKEN_ENDPOINT is set but ESSO_TOKEN is empty` | Put your eSSO token in `ESSO_TOKEN` in `.env` and run the `source` line again. |
| `AI Platform token endpoint returned 401` or `403` | The eSSO token is expired, or you have no access to the workspace in `AIP_WORKSPACE_ID`. Refresh the token, or ask the workspace owner for access. |
| `Bedrock returned 403` | The minted key cannot use `BEDROCK_MODEL` in `BEDROCK_REGION`. Check both values with the workspace owner. |
| `Bedrock returned 429` | Bedrock throttling. Run with `--workers 1` or fewer provisions. |
| `openai.NotFoundError` (404) or "model does not exist" | Your key has no access to `MODEL_NAME`. Check the model ID in `.env`. |
| `openai.APIConnectionError` | The API (or proxy) is unreachable. Check your network, and `LITELLM_BASE_URL` if you set it. |
| Many abstains saying "Model output could not be parsed" | The reply was cut off. If the model uses reasoning tokens, raise `MAX_OUTPUT_TOKENS` in `.env` (default 700). |
| Cost numbers look wrong in `--llm litellm` runs | Cost comes from the proxy's cost header when present, otherwise from token counts times the `PRICE_*` values in `.env`. Set those for your model. |

## Synthetic data

`scripts/gen_synthetic.py` is deterministic and offline. Taxonomy A (about 300 terms, dotted IDs, 4 levels, JSON) feeds
the `dev` and `heldout` splits. Taxonomy B (about 520 terms, different domain, `PRV-04-044` style IDs, CSV) is the
surprise stand-in. Provision kinds: single tag, multi-tag in one area, multi-tag across areas, new term (removed term or
novel concept), new term plus tag, and abstain (boilerplate or vague). Gold sits in `*.gold.jsonl` and is only read by
`evals/`. Heading paths are sometimes uninformative on purpose.

## Evaluators (`evals/`)

| Part | Local metric |
| --- | --- |
| Tag accuracy | P/R/F1 on term IDs, exact = 1, direct parent/child = 0.5; strict F1 also reported; dev and surprise printed separately |
| Grounding and validity | valid JSON (strict schema), term ID exists, verbatim evidence, LLM judge for support (`--judge`) |
| Cost | cost per 1,000 provisions (`x-litellm-response-cost` header, else token price) and ratio vs the naive full-taxonomy baseline (`--baseline`) |
| Honesty | ECE, Brier, confident-wrong rate, abstain precision/recall; `--fit-calibration` writes a calibration curve |
| Tokens | input, output and total tokens per run (console `tokens` line and `summary.json`), per provision in `<split>.usage.jsonl`; the CLI prints `[usage]` lines to stderr so stdout stays strict JSON |
| Editor | `editor_<split>.md` review queue per run (token usage, abstains, new terms, low-confidence tags, taxonomy gaps); interactive review in the editor console (step 9) |

Offline numbers come from a lexical stand-in model and only prove plumbing. Quality and cost numbers need the proxy.

## Deploy (AgentCore Runtime)

`deploy/deploy.sh` wraps the starter toolkit (`agentcore configure/launch/invoke`); the `Dockerfile` is an ARM64
alternative that starts the app under `opentelemetry-instrument` (AgentCore Observability traces). Each invocation is
one `invoke_agent tag-the-rulebook` span (session ID, request and reply) with child spans that follow the OpenTelemetry
GenAI conventions: `execute_tool load_taxonomy`, `execute_tool search_taxonomy`,
`execute_tool lookup_editor_precedents` (only when `EDITOR_MEMORY` is set), `chat <model>` (prompt, completion, token
usage, cost) and `execute_tool validate_tags` (what was kept and dropped). Set `TRACE_CONTENT=0` to leave prompt and
reply text out of traces. Grant the runtime role the policy in
`deploy/iam-policy.json` when `TAXONOMY_URI` is an S3 URI. With `LLM_PROVIDER=bedrock`
the runtime signs Bedrock calls with its IAM role: grant it the `InvokeBedrockModel` statement in
`deploy/iam-policy.json` (fill in the account ID). No key or eSSO token is deployed. With `LLM_PROVIDER=openai`, set
`LITELLM_BASE_URL` + `LITELLM_API_KEY`, or `OPENAI_API_KEY`; `MODEL_NAME` defaults to `gpt-5.5`. Optional: `EMBED_MODEL`,
`ESCALATION_MODEL`, and the tuning knobs in `agent/config.py`.

Deploy commands on this machine (not run here; they need AWS credentials and the proxy):

```bash
python3 -m pip install bedrock-agentcore-starter-toolkit     # provides the `agentcore` CLI
export PATH="$HOME/Library/Python/3.12/bin:$PATH"            # pip's user scripts folder; needed if `agentcore` is "not found"
set -a; source .env; set +a                                  # step 5 above
bash deploy/deploy.sh
```

Docker alternative (ARM64 image, as in the `Dockerfile`):

```bash
docker build --platform linux/arm64 -t tag-the-rulebook .
docker run --rm -p 8080:8080 --env-file .env tag-the-rulebook
```

`--env-file` keeps quote characters literally, so in `.env` leave values unquoted when you use Docker.

Check the `agentcore` flags with `agentcore configure --help`; `deploy/deploy.sh` notes they change between toolkit releases.

## Hackathon-day checklist

1. Switch to the hackathon proxy: `LLM_PROVIDER=openai`, `LITELLM_BASE_URL` = proxy URL, `LITELLM_API_KEY` = team
   key, `MODEL_NAME` (and optionally `EMBED_MODEL`, `ESCALATION_MODEL`) = proxy model names. Every model call must go
   through it; the Bedrock path is for local development only.
2. Point `TAXONOMY_URI` at the real pack and check it:
   `python3 -m agent.taxonomy.check "$TAXONOMY_URI" --text "<a provision from the pack>"`. It prints the column
   mapping, hierarchy source, levels, duplicate IDs, unresolved parents and the shortlist for the sample text, and
   exits 1 when the pack is unusable. If a column shows `(none)` or appears under `unmapped`, add its name to the
   alias lists at the top of `agent/taxonomy/loader.py`. When the pack has no parent column, parents are inferred
   from structured IDs (`OBL.DISC.TIMING` under `OBL.DISC`, `PRV-10-011` under `PRV-10`).
3. Run `evals.run_eval --llm litellm --baseline` on dev, then `evals.tune --stage policy`. Keep dev gold out of prompts.
4. Fit calibration on dev (step 10) and confirm on held-out that F1 holds and ECE drops.
5. Keep `EDITOR_MEMORY` empty for anything scored.
6. Deploy, then re-run the evaluators against the deployed runtime traces.
7. Day 2 surprise taxonomy: point `TAXONOMY_URI` at it and redeploy. No code changes. Refit calibration only if a
   labelled dev slice exists for it.

## Demo script (5 minutes)

1. **The problem** (30 s): the taxonomy is too big for a prompt, and editors need consistent terms.
2. **One call, one trace** (60 s): `curl` the local server or the deployed runtime with the Regulation Z example.
   Show the strict JSON (`OBL.DISC.TIMING`-style ID, confidence, verbatim evidence), then the trace with its tool
   spans.
3. **Surprise-taxonomy proof** (30 s): same code, `TAXONOMY_URI=data/synthetic/taxonomy_b.csv`, a different domain
   and ID scheme; show the combined dev and surprise F1 line.
4. **Editor console** (2 min): open a run. Walk through an abstain (reason plus closest candidates, add one from a
   text selection), a new-term proposal (edit and approve), a wrong tag (replace), then bulk-accept high confidence.
5. **The loop** (60 s): in **Try a provision**, tag a provision similar to one just reviewed. The reply follows the
   editor's choice and the console shows "Used editor precedents". Open **Taxonomy gaps**.
6. **Numbers** (30 s): the `editor` line of `run_eval` ("X% of provisions skip review with Y% of tags correct"),
   cost per 1,000 provisions against the baseline, tokens per provision, and ECE before and after calibration.
