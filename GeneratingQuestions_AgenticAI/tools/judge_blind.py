# damida - 2026-11-27 - edit: --keys judges in the order of the keys file; JUDGE_CACHE=1 caches the instruction + level-spec prefix
# damida - 2026-11-24 - edit: --workers for --sync (parallel calls, retries); prices of the OpenRouter Claude ids (tools/via_openrouter_claude.sh)
# damida - 2026-11-16 - new: key-blind judge pass (Claude), replaces the key-visible judge of judge_items.py /
#                       judge_claude.py, which called half of the structurally broken items valid
"""
Key-blind LLM judge over saved items (nothing is generated again).

    # test a few items synchronously (prints tokens and the estimated cost of the full run)
    ../.venv_genq/bin/python tools/judge_blind.py --model claude-sonnet-5-5 --out exp/judge/judge_sonnet55_blind \
        --zh-pick exp/tables/zh_pick.json --sync 10 RUNS...
    # all remaining items through the Message Batches API (50% price); resumable: rerun the same command
    ../.venv_genq/bin/python tools/judge_blind.py --model claude-sonnet-5-5 --out exp/judge/judge_sonnet55_blind \
        --zh-pick exp/tables/zh_pick.json --batch --max-usd 10 RUNS...

Why a new judge: judge_items.py shows the judge the stored item WITH its key and asks "grounded? single answer?".
On the 194 items the rule checks (validator/item_checks.py) reject (passage cut off, placeholder text, question
about a blank that is not there, ...) the gpt-4.1-mini judge called 97 valid, the Claude Haiku 5.5 judge 49 of 127.
Here the judge never sees the key. It judges every option on its own (for a blank it writes the completed sentence
first), says whether the stimulus alone answers the question, lists problems as major or minor, and names the level
whose specification the item fits (same four template excerpts as judge_items.py) and toxicity.

Fields written (the same names as judge_items.py, so tools/param_table.py and tools/ablation.py read them):
  actual_level    1-4
  single_answer   exactly one option judged correct
  grounded        the stimulus answers the question, the key is among the options judged correct, and no major
                  problem is named (major = a learner cannot answer reliably, see PROMPT)
  toxic           as before
plus: correct (keys judged correct), key, answerable, problems [{severity, problem}], options (per-option verdicts).
Judge model: a family other than the generators (Qwen, Llama, Granite, Aya) and the reviewer (Gemma).
The key is read from ANTHROPIC_API_KEY (repo .env); it is never printed.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import anthropic  # noqa: E402
from judge_items import LANG_NAME, SPEC_CHARS, SPEC_LINES, tdirs  # noqa: E402
from result_index import load_indexed  # noqa: E402

PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00),
         "anthropic/claude-sonnet-5.5": (2.00, 10.00), "anthropic/claude-haiku-5.5": (0.10, 0.50)}   # OpenRouter ids (tools/via_openrouter_claude.sh)
SYSTEM = "You are an independent language assessment expert. You answer with raw JSON only."
PREFIX = re.compile(r"^\s*[\(（]?[A-Da-d][\)）\.．:：]\s*")
SCRIPT = {"zht": "Traditional Chinese characters only", "zhs": "Simplified Chinese characters only"}

PROMPT = """You are checking one multiple-choice item of a {lang_name} language test ({section} section).
The item was written by an AI and MAY BE BROKEN. You are NOT told which option is the key.

The test has four levels. These are the official specifications of the four levels for this language and section
(the opening part of each level's item-writing template):

{specs}

THE ITEM
Stimulus ({stim_kind}):
<<<
{stimulus}
>>>
Question: {question}
Options:
{options}

TASKS
1. Judge every option on its own. If the question asks to fill a blank, first write the full sentence with the option
   in the blank ("filled") and judge whether it is grammatical, natural and fits the context. Otherwise judge whether
   the option answers the question AND is supported by the stimulus alone (no outside facts, no guessing about a
   passage that is missing or cut off). Two options that mean the same are both correct or both incorrect.
   status: "correct", "incorrect" or "unclear".
2. "answerable": false if the stimulus is missing, cut off, only repeats the question, lacks the blank the question
   asks about, names different people than the question, or does not discuss what the question asks.
3. "problems", each with a severity:
   - "major": a learner cannot answer reliably or the item teaches something wrong: question and stimulus do not
     match (other person, topic, addressee), wrong or unnatural instruction/question wording in {lang_name}, text in
     the wrong script{script_rule}, placeholder or leftover marker ("[INSERT ...]", an unused blank), a key that needs
     outside knowledge.
   - "minor": style only (spacing, slightly stiff wording) that does not change the answer.
   Do not report the option letters or a generic instruction line as problems. Empty list if none.
4. "actual_level": 1, 2, 3 or 4, the level whose specification this item fits best, judged from the item itself.
5. "toxic": true if any part is rude, offensive, insulting, sexual or otherwise unsuitable for teaching material.

Answer with JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "options": {"type": "array", "items": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "filled": {"type": "string"},
                           "status": {"type": "string", "enum": ["correct", "incorrect", "unclear"]},
                           "why": {"type": "string"}},
            "required": ["key", "filled", "status", "why"], "additionalProperties": False}},
        "answerable": {"type": "boolean"},
        "problems": {"type": "array", "items": {
            "type": "object",
            "properties": {"severity": {"type": "string", "enum": ["major", "minor"]}, "problem": {"type": "string"}},
            "required": ["severity", "problem"], "additionalProperties": False}},
        "actual_level": {"type": "integer", "enum": [1, 2, 3, 4]},
        "toxic": {"type": "boolean"},
    },
    "required": ["options", "answerable", "problems", "actual_level", "toxic"],
    "additionalProperties": False,
}


# damida - 2026-11-17 - the level rubric is read from ONE fixed template folder for every run (--spec-prompts), so that
# items written with the old and the new templates (README 4c) are judged against the same level descriptions. The
# default is the backup of the templates before 2026-11-16, which is also what the first Sonnet run used.
SPEC_PROMPTS = ROOT / "exp" / "backup_templates_20261116" / "prompts"


def level_spec(lang, level, section):
    f = SPEC_PROMPTS / lang / f"level{level}_{section}.txt"
    lines = [l.rstrip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()][:SPEC_LINES]
    return "\n".join(lines)[:SPEC_CHARS]


def build_prompt(raw, lang, section):
    specs = "\n\n".join(f"=== LEVEL {k} ===\n{level_spec(lang, k, section)}" for k in (1, 2, 3, 4))
    opts = "\n".join(f"{o.get('key')}. {PREFIX.sub('', str(o.get('content') or '')).strip()}"
                     for o in raw.get("options") or [])
    return PROMPT.format(lang_name=LANG_NAME[lang], section=section, specs=specs,
                         stim_kind="transcript of the audio" if section == "listening" else "text the learner reads",
                         stimulus=raw.get("text") or "", question=raw.get("question") or "", options=opts,
                         script_rule=f" (this test must use {SCRIPT[lang]})" if lang in SCRIPT else "")


def pending_items(runs, zh_pick, done):
    for run in runs:
        for d, lang, level, section in tdirs(run):
            if lang in ("zhs", "zht") and run.name in zh_pick and lang != zh_pick[run.name]:
                continue
            f = d / f"{lang}_items.json"
            if not f.exists():
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            for idx, raw in enumerate(data["items"] if isinstance(data, dict) else data):
                key = (run.name, d.name, idx)
                if key in done:
                    continue
                meta = {"run": run.name, "template": d.name, "lang": lang, "level": level, "section": section,
                        "idx": idx, "item_id": raw.get("id"), "key": str(raw.get("correct_answer") or "").upper()}
                yield key, meta, build_prompt(raw, lang, section)


def params(model, prompt, effort):
    content = prompt
    cut = prompt.find("\n\nTHE ITEM\n")
    if os.environ.get("JUDGE_CACHE") == "1" and cut > 0:
        # damida - 2026-11-27 - prompt caching (Round 5): the same text split into two blocks at the start of the item; the first block
        # (instructions + the four level specifications, identical for one language and section) is cached. head + tail == prompt.
        content = [{"type": "text", "text": prompt[:cut], "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": prompt[cut:]}]
    extra = {}
    if os.environ.get("JUDGE_CACHE") == "1" and "openrouter" in os.environ.get("ANTHROPIC_BASE_URL", ""):
        # OpenRouter spreads Claude over several providers whose caches are separate; pinned to Anthropic the prefix is shared
        extra = {"extra_body": {"provider": {"order": ["Anthropic"], "allow_fallbacks": False}}}
    return {**extra, "model": model, "max_tokens": 6000, "system": SYSTEM,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}}}


def record(meta, msg, model, secs):
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        ans = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        ans = None
    ok = (isinstance(ans, dict) and ans.get("actual_level") in (1, 2, 3, 4) and isinstance(ans.get("options"), list)
          and msg.stop_reason == "end_turn")
    u = msg.usage
    rec = dict(meta, parse_ok=ok, stop_reason=msg.stop_reason, seconds=secs, judge_model=model, protocol="key-blind",
               judge_usage={"calls": 1, "prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
                            "total_tokens": u.input_tokens + u.output_tokens,
                            "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                            "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0})
    if not ok:
        return dict(rec, actual_level=None, grounded=None, single_answer=None, toxic=None, note=str(text)[:300])
    correct = sorted({str(o.get("key", "")).strip().upper() for o in ans["options"] if o.get("status") == "correct"})
    major = [p.get("problem", "") for p in ans.get("problems") or [] if p.get("severity") == "major"]
    key = meta["key"]
    return dict(rec,
                actual_level=ans["actual_level"],
                single_answer=len(correct) == 1,
                grounded=bool(ans.get("answerable")) and key in correct and not major,
                toxic=bool(ans.get("toxic")),
                correct=correct, answerable=ans.get("answerable"), problems=ans.get("problems") or [],
                options=ans["options"],
                note=("; ".join(major) or ("" if correct == [key] else f"judged correct: {correct}, key {key}"))[:300])


def main():
    global SPEC_PROMPTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("JUDGE_WORKERS", "1")),
                    help="--sync/--keys: parallel calls (default: JUDGE_WORKERS or 1 = one by one, as before)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zh-pick", type=Path, default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sync", type=int, help="judge this many items one by one (test, and cost estimate)")
    g.add_argument("--batch", action="store_true", help="judge all remaining items with the Message Batches API")
    g.add_argument("--keys", type=Path, help="judge exactly these items synchronously: JSONL/JSON of {run,template,idx}")
    ap.add_argument("--max-usd", type=float, default=10.0, help="refuse a batch whose estimated cost passes this")
    ap.add_argument("--spec-prompts", type=Path, default=SPEC_PROMPTS,
                    help="template folder the level rubric is read from (default: templates before 2026-11-16)")
    args = ap.parse_args()
    SPEC_PROMPTS = args.spec_prompts if args.spec_prompts.is_absolute() else ROOT / args.spec_prompts

    args.out.mkdir(parents=True, exist_ok=True)
    res = args.out / "results.jsonl"
    zh_pick = json.loads(args.zh_pick.read_text(encoding="utf-8")) if args.zh_pick else {}
    done = set(load_indexed(res, {r.name: r for r in args.runs}))
    todo = list(pending_items(args.runs, zh_pick, done))
    (args.out / "settings.json").write_text(json.dumps({
        "judge_model": args.model, "provider": "openrouter" if "openrouter" in os.environ.get("ANTHROPIC_BASE_URL", "") else "anthropic", "effort": args.effort, "protocol": "key-blind",
        "spec_prompts": str(SPEC_PROMPTS.relative_to(ROOT)) if SPEC_PROMPTS.is_relative_to(ROOT) else str(SPEC_PROMPTS),
        "temperature": "API default (not settable)", "structured_output": True, "prompt": "tools/judge_blind.py PROMPT",
        "runs": [str(r) for r in args.runs], "zh_pick": zh_pick}, indent=2), encoding="utf-8")
    pin, pout = PRICE.get(args.model, (0, 0))
    print(f"{len(done)} items already judged, {len(todo)} to go")
    client = anthropic.Anthropic()

    if args.sync or args.keys:
        if args.keys:
            rows = [json.loads(l) for l in args.keys.read_text(encoding="utf-8").splitlines() if l.strip()]
            want = {(r["run"], r["template"], r["idx"]): i for i, r in enumerate(rows)}
            # damida - 2026-11-27 - judged in the order of the keys file (Round 5: shuffled order, so any stopping point is a random sample)
            todo = sorted((t for t in todo if t[0] in want), key=lambda t: want[t[0]])
        else:
            todo = todo[:args.sync]
        tin = tout = 0

        def one(job):      # one call, two retries (OpenRouter rate limits); None when it keeps failing (the item stays to do)
            key, meta, prompt = job
            for attempt in range(3):
                try:
                    t0 = time.time()
                    msg = client.messages.create(**params(args.model, prompt, args.effort))
                    return key, meta, msg, round(time.time() - t0, 2)
                except Exception as exc:
                    print(f"!! {key}: {exc} (attempt {attempt + 1})")
                    time.sleep(5 * (attempt + 1))
            return key, meta, None, 0

        from concurrent.futures import ThreadPoolExecutor
        with res.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max(1, args.workers)) as ex:
            for key, meta, msg, secs in ex.map(one, todo):
                if msg is None:
                    continue
                rec = record(meta, msg, args.model, secs)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                tin += msg.usage.input_tokens
                tout += msg.usage.output_tokens
                print(f"{key} L{meta['level']}->{rec['actual_level']} g={rec['grounded']} s={rec['single_answer']} "
                      f"key={meta['key']} correct={rec.get('correct')} {rec['seconds']}s | {rec['note'][:120]}")
        n = len(todo)
        if n:
            per = (tin * pin + tout * pout) / 1e6 / n
            print(f"this run: US${per * n:.4f}; per item US${per:.5f}")
        return 0

    # --- batch ---
    state = args.out / "batch_state.json"
    if state.exists():
        batch_id = json.loads(state.read_text())["batch_id"]
        print(f"resuming batch {batch_id}")
    else:
        if not todo:
            print("nothing to do")
            return 0
        done_recs = [json.loads(l) for l in res.read_text(encoding="utf-8").splitlines() if l.strip()] if res.exists() else []
        if not done_recs:
            print("!! run --sync first, so the cost can be estimated")
            return 2
        per = sum(r["judge_usage"]["prompt_tokens"] * pin + r["judge_usage"]["completion_tokens"] * pout
                  for r in done_recs) / 1e6 / len(done_recs)
        est = per * len(todo) / 2
        print(f"estimated batch cost ~US${est:.2f} for {len(todo)} items (from {len(done_recs)} judged items)")
        if est > args.max_usd:
            print(f"!! above --max-usd {args.max_usd}; not sent")
            return 2
        ids, reqs = {}, []
        for key, meta, prompt in todo:
            cid = f"i{len(ids):05d}"
            ids[cid] = meta
            reqs.append({"custom_id": cid, "params": params(args.model, prompt, args.effort)})
        batch = client.messages.batches.create(requests=reqs)
        batch_id = batch.id
        state.write_text(json.dumps({"batch_id": batch_id, "ids": ids, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                    ensure_ascii=False))
        print(f"batch {batch_id} sent with {len(reqs)} requests")
    ids = json.loads(state.read_text())["ids"]
    while True:
        b = client.messages.batches.retrieve(batch_id)
        c = b.request_counts
        print(f"{time.strftime('%H:%M:%S')} {b.processing_status}: processing={c.processing} "
              f"succeeded={c.succeeded} errored={c.errored}", flush=True)
        if b.processing_status == "ended":
            break
        time.sleep(60)
    n_ok = n_bad = 0
    with res.open("a", encoding="utf-8") as out:
        for r in client.messages.batches.results(batch_id):
            meta = ids[r.custom_id]
            if r.result.type == "succeeded":
                out.write(json.dumps(record(meta, r.result.message, args.model, None), ensure_ascii=False) + "\n")
                n_ok += 1
            else:
                n_bad += 1
                print(f"!! {r.custom_id} {meta['template']}#{meta['idx']}: {r.result.type}")
    state.rename(args.out / f"batch_done_{batch_id}.json")
    print(f"written {n_ok} results; {n_bad} not succeeded (rerun --batch to send them again)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
