#!/bin/bash
# damida - 2026-11-30 - new: start the replication run v6r2 (paper_r5/PLAN_round5.md addendum 2026-11-30) for all six generators at once.
# Five generators through tools/run_v6r2.sh; Granite 4.2 8B (slow provider in run 1) in five parallel workers, one per language, with
# GENQ_MAX_TOKENS=16000 from the start, then tools/run_v6r2.sh (every template skipped) for repairs + reviewer. Same settings as run 1.
#   caffeinate -i bash tools/run_v6r2_all.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p exp/logs/round5r2
bash tools/run_v6r2.sh qwen/qwen3.8-27b qwen3.8_27b ModelRun 0 > /dev/null 2>&1 &
bash tools/run_v6r2.sh google/gemma-4-31b-it gemma4_31b Crusoe 0 > /dev/null 2>&1 &
bash tools/run_v6r2.sh meta/muse-glimmer-30b muse_glimmer_30b DeepInfra low > /dev/null 2>&1 &
bash tools/run_v6r2.sh deepseek/deepseek-v4.1-flash-1017 deepseek_v4.1_flash DeepInfra 0 > /dev/null 2>&1 &
bash tools/run_v6r2.sh motif-technologies/motif-3 motif3 KT 0 > /dev/null 2>&1 &
(
  RUN=exp/fmt/granite4.2_8b_schema_v6r2; LOG=exp/logs/round5r2/run_v6r2_granite4.2_8b.log
  export OPENROUTER_API_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'") ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=CoreWeave \
    OPENROUTER_REASONING=0 PROVIDER=openrouter PYTHON=../.venv_genq/bin/python GENQ_PROMPTS_OVERRIDE=loc/prompts_v5 GENQ_MAX_TOKENS=16000
  unset GENQ_VOCAB_HINT
  echo "$(date '+%m-%d %H:%M:%S') === granite workers start" >> $LOG
  pids=""
  for l in en ja ko zhs zht; do
    T=""; for v in 1 2 3 4; do for s in listening reading; do T="$T ${l}_l${v}_${s}"; done; done
    bash tools/run_format_subset.sh ibm-granite/granite-4.2-8b schema 20 $RUN $T >> $LOG.$l 2>&1 & pids="$pids $!"
  done
  ok=1; for p in $pids; do wait $p || ok=0; done
  echo "$(date '+%m-%d %H:%M:%S') === granite workers done (ok=$ok)" >> $LOG
  unset OPENROUTER_API_KEY   # GENQ_MAX_TOKENS stays for any unfinished Granite template; run_v6r2.sh unsets it before the reviewer
  bash tools/run_v6r2.sh ibm-granite/granite-4.2-8b granite4.2_8b CoreWeave 0
) > /dev/null 2>&1 &
wait
echo "$(date '+%m-%d %H:%M:%S') === ALL V6R2 GENERATION + REVIEWER DONE" >> exp/logs/round5r2/all.log
