#!/bin/bash
# damida - 2026-11-24 - new: run a tool that uses the Anthropic SDK against Claude on OpenRouter (Anthropic-compatible endpoint), e.g. when the
# Anthropic API usage limit is reached. The Anthropic key of .env is replaced by the OpenRouter key, so it is never sent to OpenRouter;
# only OPENROUTER_API_KEY is used. Pass OpenRouter model ids (anthropic/claude-sonnet-5.5, anthropic/claude-haiku-5.5).
#   bash tools/via_openrouter_claude.sh ../.venv_lex/bin/python tools/judge_blind.py --model anthropic/claude-sonnet-5.5 ...
cd "$(dirname "$0")/.."
OR_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | head -1 | cut -d= -f2- | tr -d '"'"'")
[ -n "$OR_KEY" ] || { echo "OPENROUTER_API_KEY missing in .env"; exit 1; }
# x-api-key carries the OpenRouter key too: with a dummy x-api-key OpenRouter sometimes passed the header on to Anthropic (401 on ~4% of
# v5 judge calls, 2026-11-24); the Anthropic key of .env is still never sent.
export ANTHROPIC_API_KEY="$OR_KEY"
export ANTHROPIC_AUTH_TOKEN="$OR_KEY"
export ANTHROPIC_BASE_URL=https://openrouter.ai/api
export LANGUAGE_JUDGE_MODEL=anthropic/claude-sonnet-5.5
export JUDGE_WORKERS=${JUDGE_WORKERS:-6}   # tools/judge_blind.py --sync: 6 parallel calls through OpenRouter
exec "$@"
