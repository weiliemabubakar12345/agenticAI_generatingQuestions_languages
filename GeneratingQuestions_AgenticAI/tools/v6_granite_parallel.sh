#!/bin/bash
# damida - 2026-11-27 - new: finish Granite 4.2 8B generation of run v6 with parallel workers (provider slow); same settings as tools/run_v6.sh.
# damida - 2026-11-27 - edit: three workers; the zht ones start at once (the single worker is still on zhs_l3_listening and never reaches zht before it is stopped)
# Two workers start at once on zht templates; when the single worker finishes zhs_l3_listening it is stopped between templates and a third worker takes the rest of zhs,
# then reruns tools/run_v6.sh (every template skipped) for repairs + reviewer. Templates are independent requests: output unchanged.
set -u
cd "$(dirname "$0")/.."
RUN=exp/fmt/granite4.2_8b_schema_v6; LOG=exp/logs/round5/run_v6_granite4.2_8b.log
log() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a $LOG; }
export OPENROUTER_API_KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'") ANTHROPIC_API_KEY=dummy OPENROUTER_PROVIDER=CoreWeave \
  OPENROUTER_REASONING=0 PROVIDER=openrouter PYTHON=../.venv_genq/bin/python GENQ_PROMPTS_OVERRIDE=loc/prompts_v5 GENQ_MAX_TOKENS=16000
unset GENQ_VOCAB_HINT
M=ibm-granite/granite-4.2-8b
bash tools/run_format_subset.sh $M schema 20 $RUN zht_l1_listening zht_l1_reading zht_l2_listening zht_l2_reading >> $LOG.w2 2>&1 & B=$!
bash tools/run_format_subset.sh $M schema 20 $RUN zht_l3_listening zht_l3_reading zht_l4_listening zht_l4_reading >> $LOG.w3 2>&1 & C=$!
log "workers 2-3 started on zht"
while [ ! -f $RUN/zhs_l3_listening/.done ]; do sleep 10; done
SW=$(pgrep -f "run_format_subset.sh .* en_l1_listening")   # the single worker (all 40 templates), not workers 1-3
kids=$(pgrep -P $SW); pkill -f "run_v6.sh ibm-granite/granite-4.2-8b"; kill $SW $kids 2>/dev/null
for p in $SW; do pkill -P $p; done; pkill -f "run_v6.sh ibm-granite/granite-4.2-8b"; kill $SW 2>/dev/null; for p in $SW; do pkill -P $p; done
sleep 3
for t in zhs_l3_reading; do [ -d $RUN/$t ] && [ ! -f $RUN/$t/.done ] && mv $RUN/$t $RUN/$t.log exp/fmt/_quarantine_v6_runaway/ 2>/dev/null; done
log "single worker stopped after zhs_l3_listening; worker 1 on the rest of zhs"
bash tools/run_format_subset.sh $M schema 20 $RUN zhs_l3_reading zhs_l4_listening zhs_l4_reading >> $LOG.w1 2>&1 & A=$!
wait $A; a=$?; wait $B; b=$?; wait $C; c=$?
log "workers exit $a $b $c"
[ $a = 0 ] && [ $b = 0 ] && [ $c = 0 ] || { log "generation stopped"; exit 1; }
unset OPENROUTER_API_KEY
bash tools/run_v6.sh $M granite4.2_8b CoreWeave 0
