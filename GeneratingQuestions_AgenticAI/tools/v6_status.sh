#!/bin/bash
# damida - 2026-11-27 - new: progress of run v6 (paper Round 5): generation, judge, solver per model, spend, last log lines
cd "$(dirname "$0")/.."
date
printf "%-22s %10s %12s %12s\n" model templates judged solver
for s in gemma4_31b muse_glimmer_30b granite4.2_8b deepseek_v4.1_flash motif3; do
  R=exp/fmt/${s}_schema_v6
  t=$(ls -d $R/*/ 2>/dev/null | wc -l | tr -d ' ')
  k=exp/judge/keys_v6_${s}.jsonl; n=$([ -f $k ] && wc -l < $k | tr -d ' ' || echo "?")
  j=exp/judge/judge_sonnet55_blind_v6_${s}/results.jsonl; jd=$([ -f $j ] && wc -l < $j | tr -d ' ' || echo 0)
  v=exp/check/solver_haiku_v6_${s}/results.jsonl; vd=$([ -f $v ] && wc -l < $v | tr -d ' ' || echo 0)
  printf "%-22s %10s %12s %12s\n" $s "$t/40" "$jd/$n" "$vd/$n"
done
KEY=$(grep -E '^OPENROUTER_API_KEY=' .env | cut -d= -f2- | tr -d '"'"'")
curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY" | python3 -c "import json,sys; d=json.load(sys.stdin)['data']; print(f\"OpenRouter used US\$ {d['usage']:.2f}, remaining US\$ {d['limit_remaining']:.2f}\")"
echo "--- exp/logs/round5/run_v6_claude.log"; tail -6 exp/logs/round5/run_v6_claude.log
