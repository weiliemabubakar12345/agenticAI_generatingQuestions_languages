#!/bin/bash
# damida - 2026-11-27 - steps 3 of tools/run_v6.sh for Granite only (repairs already done; reviewer failed when GENQ_MAX_TOKENS leaked in)
cd "$(dirname "$0")/.."
unset GENQ_MAX_TOKENS
SLUG=granite4.2_8b; RUN=exp/fmt/${SLUG}_schema_v6; LOG=exp/logs/round5/run_v6_${SLUG}.log; PYGEN=../.venv_genq/bin/python
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
OR_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'")
log "=== 3 reviewer gemma-3-12b item2 + blind level (DeepInfra), rerun without GENQ_MAX_TOKENS"
OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=DeepInfra $PYGEN -W ignore -B tools/validate_existing.py \
    --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --reviewer-prompt item2 \
    --out exp/validate/reviewer_gemma3_12b_item2_v6_${SLUG} $RUN >> $LOG 2>&1 || { log "reviewer FAILED"; exit 1; }
OPENROUTER_API_KEY="$OR_KEY" ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=DeepInfra $PYGEN -W ignore -B tools/level_blind_existing.py \
    --reviewer-model google/gemma-3-12b-it --provider openrouter --temperature 0.7 --levels 34 \
    --out exp/validate/level_blind_gemma3_12b_v6_${SLUG} $RUN >> $LOG 2>&1 || { log "blind level FAILED"; exit 1; }
touch $RUN/.gen_review_done
log "=== V6 $SLUG generation + reviewer DONE"
