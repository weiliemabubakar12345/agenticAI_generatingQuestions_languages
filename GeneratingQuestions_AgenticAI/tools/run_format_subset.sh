#!/usr/bin/env bash
# damida - 2026-11-06 - new: run SELECTED templates for one model (same settings and safeguards as run_format_matrix.sh)
# damida - 2026-11-23 - edit: PROVIDER env (default ollama), e.g. PROVIDER=openrouter for qwen/qwen3.8-27b
# Usage (from the project folder):
#   bash tools/run_format_subset.sh <model> <schema|prompt|legacy> <count> <out_root> <template> [<template> ...]
# A template is written lang_lN_section, e.g. zhs_l3_listening. Used to calibrate one model across two machines.
# Finished templates are skipped; a request error or non-zero exit stops the run without marking the template done.
set -u
MODEL="${1:?model}"; MODE="${2:-schema}"; COUNT="${3:-10}"; ROOT="${4:?out_root}"; shift 4
PY="${PYTHON:-python3}"
mkdir -p "$ROOT"
for t in "$@"; do
  lang="${t%%_*}"; rest="${t#*_}"; lv="${rest%%_*}"; sec="${rest#*_}"; lv="${lv#l}"
  d="$ROOT/$t"
  [ -f "$d/.done" ] && { echo "skip $d"; continue; }
  echo "=== $lang L$lv $sec ($MODEL, $MODE, count $COUNT)"
  "$PY" main.py --provider "${PROVIDER:-ollama}" --model "$MODEL" --temperature 0.7 --format-mode "$MODE" \
    --lang "$lang" --level "$lv" --section "$sec" --count "$COUNT" --no-audio --output-dir "$d" > "$d.log" 2>&1
  code=$?
  mkdir -p "$d"
  if grep -q '"error"' "$d/format_log.jsonl" 2>/dev/null || [ ! -s "$d/format_log.jsonl" ]; then
    echo "!! $d: request errors or no log (LLM server unreachable?). Not marked done; stopping."; exit 1
  fi
  if [ "$code" -ne 0 ]; then echo "!! $d: exit code $code. Not marked done; stopping."; exit 1; fi
  echo "exit $code" | tee "$d/.done"
done
