#!/usr/bin/env bash
# Deploy to AgentCore Runtime with the starter toolkit CLI (pip install bedrock-agentcore-starter-toolkit).
# Verify flags with `agentcore configure --help`; they have changed between toolkit releases.
set -euo pipefail
LLM_PROVIDER="${LLM_PROVIDER:-openai}"
LITELLM_BASE_URL="${LITELLM_BASE_URL:-}"   # empty = call the OpenAI API directly
LITELLM_API_KEY="${LITELLM_API_KEY:-}"
if [ "$LLM_PROVIDER" = "bedrock" ]; then
  # The runtime signs Bedrock calls with its IAM role (grant deploy/iam-policy.json); no key or eSSO token is shipped.
  :
elif [ -n "$LITELLM_BASE_URL" ]; then
  : "${LITELLM_API_KEY:?set LITELLM_API_KEY for $LITELLM_BASE_URL}"
else
  LITELLM_API_KEY="${LITELLM_API_KEY:-${OPENAI_API_KEY:?set OPENAI_API_KEY (direct OpenAI) or LITELLM_BASE_URL + LITELLM_API_KEY}}"
fi
TAXONOMY_URI="${TAXONOMY_URI:-/app/taxonomy/taxonomy.json}"   # bundled default, or s3://bucket/prefix/

agentcore configure --entrypoint agent/app.py --name tag_the_rulebook \
  --requirements-file requirements.txt --protocol HTTP --non-interactive
agentcore launch \
  --env LLM_PROVIDER="$LLM_PROVIDER" \
  --env BEDROCK_MODEL="${BEDROCK_MODEL:-us.anthropic.claude-sonnet-4-6}" \
  --env BEDROCK_REGION="${BEDROCK_REGION:-us-east-1}" \
  --env LITELLM_BASE_URL="$LITELLM_BASE_URL" \
  --env LITELLM_API_KEY="$LITELLM_API_KEY" \
  --env MODEL_NAME="${MODEL_NAME:-gpt-5.5}" \
  --env EMBED_MODEL="${EMBED_MODEL:-}" \
  --env TAXONOMY_URI="$TAXONOMY_URI"

# One provision = one invoke = one trace; one document = one session id (>= 33 chars).
agentcore invoke --session-id "doc-demo-0000000000000000000000000000001" \
  '{"provision_id":"demo-1","text":"The creditor shall provide the loan estimate not later than the third business day after the creditor receives the consumer'"'"'s written application.","heading_path":["Part 1026","Disclosure"]}'
