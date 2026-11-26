#!/usr/bin/env bash
# damida - 2026-11-05 - new: run every template (5 langs x 4 levels x 2 sections) for one model and score format adherence
# Usage (from the project folder):
#   OLLAMA_BASE_URL=http://localhost:11435/v1 bash tools/run_format_matrix.sh <model> <schema|prompt|legacy> <count> <out_root> [--retry-feedback]
# Example:
#   bash tools/run_format_matrix.sh qwen2.5:7b schema 10 exp/fmt/qwen2.5_7b_schema
# PYTHON=/path/to/python overrides the interpreter. One output dir per template under <out_root>;
# a template whose dir already has a finished marker is skipped, so an interrupted run resumes.
# damida - 2026-11-06 - edit: a template whose log has request errors (e.g. Ollama quit) is NOT marked done and the run stops.
# damida - 2026-11-06 - edit: a non-zero exit (e.g. Ctrl-C) also stops the run instead of moving on.
# damida - 2026-11-09 - edit: CONTINUE_ON_TIMEOUT=1 -> a template whose only errors are client timeouts is marked done (timeouts = failed attempts, never rerun)
set -u
MODEL="${1:?model}"; MODE="${2:-schema}"; COUNT="${3:-10}"; ROOT="${4:?out_root}"
PY="${PYTHON:-python3}"; EXTRA="${5:-}"
mkdir -p "$ROOT"
for lang in en ja ko zhs zht; do
  for lv in 1 2 3 4; do
    for sec in listening reading; do
      d="$ROOT/${lang}_l${lv}_${sec}"
      [ -f "$d/.done" ] && { echo "skip $d"; continue; }
      echo "=== $lang L$lv $sec ($MODEL, $MODE, count $COUNT)"
      "$PY" main.py --provider ollama --model "$MODEL" --temperature 0.7 --format-mode "$MODE" \
        $EXTRA --lang "$lang" --level "$lv" --section "$sec" --count "$COUNT" --no-audio \
        --output-dir "$d" > "$d.log" 2>&1
      code=$?
      mkdir -p "$d"
      # with CONTINUE_ON_TIMEOUT=1, client timeouts only (the model never finished a reply) count as failed attempts
      only_timeouts=$(python3 -c "import json,sys; e=[json.loads(l).get('error') for l in open(sys.argv[1]) if l.strip()]; e=[x for x in e if x]; print(1 if e and all('timed out' in x.lower() or 'timeout' in x.lower() for x in e) else 0)" "$d/format_log.jsonl" 2>/dev/null)
      if [ "${CONTINUE_ON_TIMEOUT:-0}" = "1" ] && [ "$only_timeouts" = "1" ] && [ "$code" -eq 0 ]; then
        echo "exit 0 (client timeouts counted as failed attempts)" | tee "$d/.done"; continue
      fi
      if grep -q '"error"' "$d/format_log.jsonl" 2>/dev/null || [ ! -s "$d/format_log.jsonl" ]; then
        echo "!! $d: request errors or no log (LLM server unreachable?). Not marked done; stopping. Fix the server, move $d aside and rerun."
        exit 1
      fi
      if [ "$code" -ne 0 ]; then
        echo "!! $d: exit code $code (interrupted?). Not marked done; stopping. Move $d aside and rerun to resume."
        exit 1
      fi
      echo "exit $code" | tee "$d/.done"
    done
  done
done
"$PY" tools/score_format.py "$ROOT"/*/ --csv "$ROOT/scores.csv"
