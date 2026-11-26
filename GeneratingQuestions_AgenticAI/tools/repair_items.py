# damida - 2026-11-18 - new: repair loop. Items the validator did not bank are rewritten by the generator model, with the reasons of the
#                        checks as feedback, and validated again by the unchanged validator (tools/validate_existing.py, tools/check_bank.py).
"""
Repair the items that a run's validator did not bank (analysis outside the pipeline; nothing in main.py changes).

    python tools/repair_items.py --model qwen2.5:7b --arm fb --round 1 \
        --base-run exp/fmt/qwen2.5_7b_schema_v3 \
        --base-reviewer exp/validate/reviewer_gemma3_12b_item_v3/results.jsonl \
        --base-checks exp/check/solver_haiku_v3/results.jsonl \
        --zh-pick exp/tables/zh_pick.json --out exp/repair/qwen2.5_7b_schema_v3_fb_r1

Arms:  fb    the generator gets the rejected item, the reasons of the checks and the level description of the template;
       fbex  as fb, plus one item of the same template that passed every check (form and level reference, not to be copied).
Round 2 (--round 2 --prev-run <round-1 folder> --prev-reviewer ... --prev-checks ...): an item whose round-1 rewrite still fails the rule
checks or the reviewer is rewritten once more (from the round-1 rewrite, with the new reasons); an item whose round-1 call failed is
retried from the original. The blind solver is not available on the server, so only rules and reviewer select the round-2 items.

Output: <out>/<template>/<lang>_items.json (bank items, same fields as the original; text, question, options and key are the
rewrite, phonetic/translation/explanation are cleared, the IRT fields are kept), <out>/repair_map.jsonl (one line per source
item: status ok / failed / unchanged / copied_exemplar, source position, attempts, seconds, tokens). Resumable.
The generator is called at the generation temperature (0.7), schema-constrained, at most 3 attempts per item.
Exit code 3 = the LLM server did not answer three items in a row (the run script restarts it).
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from agents.validated_agent import ITEM_LEVEL_LABELS  # noqa: E402
from core.llm_client import JSON_ONLY_SUFFIX, LLMClient  # noqa: E402
from result_index import items_of  # noqa: E402
from schemas.items_schemas import AssessmentItem  # noqa: E402
from validator import vocab  # noqa: E402
from validator.evaluator import LANGUAGE, SCRIPT_NOTE, level_spec  # noqa: E402

SYSTEM = "You are a senior item writer for a language test. You answer with raw JSON only."
SCHEMA = {"type": "object", "properties": {
    "text": {"type": "string"}, "question": {"type": "string"},
    "options": {"type": "array", "items": {"type": "string"}, "minItems": 4, "maxItems": 4},
    "correct_answer": {"type": "string", "enum": ["A", "B", "C", "D"]}},
    "required": ["text", "question", "options", "correct_answer"], "additionalProperties": False}
MARKER = re.compile(r"^\s*<<<\s*|\s*>>>\s*$")      # the prompt delimiters, if the model copies them into its reply
PREFIX = re.compile(r"^\s*[\(（]?[A-Da-d][\)）\.．:：]\s*")
MAX_ATTEMPTS = 3

PROMPT = """Below is a multiple-choice item of a {language} language test ({section} section, target level: {level_label}).
A quality check REJECTED it. Rewrite the item so that it passes the checks. Keep the same level, the same section and the same
kind of task; change what is needed. If the item cannot be saved, write a new item of the same kind of task.

WHAT THIS LEVEL AND SECTION SHOULD LOOK LIKE (from the item-writing template)
{spec}

THE REJECTED ITEM
Section: {section} ({stim_kind})
Stimulus:
<<<
{stimulus}
>>>
Question: {question}
Options:
{options}
Key the writer intended: {key}

WHY IT WAS REJECTED (results of the automatic checks)
{reasons}
{exemplar}
REQUIREMENTS FOR THE NEW ITEM
1. The stimulus is complete: a real, finished passage, sentence or word, not cut off, no placeholder or leftover marker, and not
   merely the question itself.
2. Everything the question refers to (person, topic, time, blank) is in the stimulus, and the stimulus alone answers the question.
3. Exactly one option is correct; the other three are clearly wrong for someone who understood the stimulus but plausible for a
   learner who did not. No two options mean the same.
4. Correct, natural {language}, written in the expected script ({script_note}).
5. The vocabulary and the task fit {level_label}.
6. New content: do not copy the example texts of the item-writing template.
7. Write the stimulus, the question and the options as plain text: the markers <<< and >>> above only delimit the text and are
   not part of it.

OUTPUT
A raw JSON object with exactly these keys: "text" (the new stimulus), "question", "options" (four strings, without letters),
"correct_answer" ("A", "B", "C" or "D": the letter of the correct option)."""

EXEMPLAR = """
A GOOD ITEM OF THE SAME TEMPLATE (it passed every check; use it only as a reference for the form and the level, and do not copy it)
Stimulus:
<<<
{stimulus}
>>>
Question: {question}
Options: {options}
Key: {key}
"""


def keyof(run, tpl, idx):
    return (run, tpl, idx)


def bad_chars(s):
    """a lone surrogate or the replacement character: the model emitted broken text (seen once with Llama-3.1-8B in Korean)"""
    return any("\ud800" <= c <= "\udfff" or c == "\ufffd" for c in str(s))


def write_atomic(path, text):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")        # raises before the old file is touched
    tmp.replace(path)


def load_jsonl(path):
    out = []
    p = Path(path)
    if p.exists():
        out = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out


def index(path):
    return {(r["run"], r["template"], r["idx"]): r for r in load_jsonl(path)}


def short(s, n=420):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + " ..."


def passes(chk, rev):
    """True when the item would be banked by the checks that exist for it (rules, reviewer, and the solver when it ran)."""
    if chk is None or rev is None:
        return None
    return chk.get("final") == "ok" and rev.get("verdict") == "accept" and not rev.get("needs_review")


def reasons_of(chk, rev, raw, lang, level):
    lines = []
    for i in (chk or {}).get("rule_issues", []):
        lines.append(f"- automatic rule \"{i['code']}\": {short(i['detail'])}")
    if rev and rev.get("verdict") == "reject":
        lines.append(f"- reviewer: {short(rev.get('reason', ''))}" + (f" Suggested change: {short(rev['feedback'])}" if rev.get("feedback") else ""))
    if rev and rev.get("vocab_flag") in ("above_level", "below_level"):
        facts = vocab.item_facts(AssessmentItem(**raw), lang, level)
        lines.append(f"- word list check: the item contains words {rev['vocab_flag'].replace('_', ' ')}; " + short(vocab.render_for_prompt(facts), 500))
    if chk and chk.get("solver_verdict") == "hold":
        probs = [p.get("problem", "") for p in chk.get("solver_problems", []) if p.get("severity") == "major"][:2]
        lines.append(f"- independent solver: {short(chk.get('solver_reason', ''))}" + (" " + " ".join(short(p, 300) for p in probs) if probs else ""))
    return "\n".join(lines) if lines else "- the item did not pass the combined checks (no further detail)"


def build_prompt(raw, lang, level, chk, rev, exemplar):
    opts = "\n".join(f"{o['key']}. {PREFIX.sub('', str(o['content'])).strip()}" for o in raw["options"])
    vlang = lang
    label = ITEM_LEVEL_LABELS.get(vlang[:2], {}).get(level, f"Level {level}")
    ex = ""
    if exemplar is not None:
        ex = EXEMPLAR.format(stimulus=exemplar["text"], question=exemplar["question"], key=exemplar["correct_answer"],
                             options=" | ".join(f"{o['key']}. {PREFIX.sub('', str(o['content'])).strip()}" for o in exemplar["options"]))
    return PROMPT.format(language=LANGUAGE.get(lang, lang), section=raw["section"], level_label=label,
                         spec=level_spec(lang, level, raw["section"]),
                         stim_kind="transcript of the audio" if raw["section"] == "listening" else "text the learner reads",
                         stimulus=raw["text"], question=raw["question"], options=opts, key=raw["correct_answer"],
                         reasons=reasons_of(chk, rev, raw, lang, level), exemplar=ex,
                         script_note=SCRIPT_NOTE.get(lang, "the standard script"))


def norm(s):
    return re.sub(r"\W+", "", str(s)).lower()


def sig(it):
    return (norm(it["text"]), norm(it["question"]), tuple(norm(PREFIX.sub("", o["content"] if isinstance(o, dict) else o)) for o in it["options"]),
            str(it["correct_answer"]).strip().upper())


def pick_exemplar(pool, item_id):
    """deterministic choice among the passing items of the template (hash of the source item id)"""
    if not pool:
        return None
    return sorted(pool, key=lambda r: hashlib.md5((str(item_id) + str(r.get("id"))).encode()).hexdigest())[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Ollama tag of the generator, e.g. qwen2.5:7b")
    ap.add_argument("--arm", choices=["fb", "fbex"], required=True)
    ap.add_argument("--round", type=int, choices=[1, 2], required=True)
    ap.add_argument("--base-run", type=Path, required=True)
    ap.add_argument("--base-reviewer", type=Path, required=True)
    ap.add_argument("--base-checks", type=Path, required=True)
    ap.add_argument("--prev-run", type=Path, help="round 2: the round-1 output folder")
    ap.add_argument("--prev-reviewer", type=Path)
    ap.add_argument("--prev-checks", type=Path)
    ap.add_argument("--zh-pick", type=Path, help="json {run folder name: zhs|zht}: the other Chinese script is left out")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many items (test runs)")
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    base = args.base_run
    brev, bchk = index(args.base_reviewer), index(args.base_checks)
    pick = json.loads(args.zh_pick.read_text()) if args.zh_pick else {}
    skip_lang = {"zhs": "zht", "zht": "zhs"}.get(pick.get(base.name))
    prev_map = {}
    if args.round == 2:
        prev_map = {(m["src_template"], m["src_idx"]): m for m in load_jsonl(args.prev_run / "repair_map.jsonl")}
        prev_rev, prev_chk = index(args.prev_reviewer), index(args.prev_checks)

    # ---- all items of the base run, their status, and the pool of passing items per template (exemplars)
    tpls = [d.name for d in sorted(base.iterdir()) if d.is_dir() and re.fullmatch(r"[a-z]+_l\d_(reading|listening)", d.name)]
    jobs, pool = [], {}
    for t in tpls:
        lang, lv, sec = t.split("_")
        if lang == skip_lang:
            continue
        for i, raw in enumerate(items_of(base, t, lang)):
            ok = passes(bchk.get((base.name, t, i)), brev.get((base.name, t, i)))
            if ok is None:
                raise SystemExit(f"missing check/reviewer result for {(base.name, t, i)}")
            if ok:
                pool.setdefault(t, []).append(raw)
                continue
            src_raw, src_chk, src_rev, src_round = raw, bchk[(base.name, t, i)], brev[(base.name, t, i)], 0
            if args.round == 2:
                pm = prev_map.get((t, i))
                if pm is None:
                    continue                      # round 1 did not reach this item
                if pm["status"] == "ok":
                    key1 = (args.prev_run.name, t, pm["new_idx"])
                    if passes(prev_chk.get(key1), prev_rev.get(key1)) is not False:
                        continue                  # the round-1 rewrite passes (or has no result yet: not selected)
                    src_raw = items_of(args.prev_run, t, lang)[pm["new_idx"]]
                    src_chk, src_rev, src_round = prev_chk[key1], prev_rev[key1], 1
            jobs.append((t, lang, int(lv[1:]), sec, i, src_raw, src_chk, src_rev, src_round))
    print(f"{len(jobs)} items to repair (round {args.round}, arm {args.arm}, base {base.name})", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    map_file = args.out / "repair_map.jsonl"
    # self-heal: an items file that cannot be read, or is shorter than the map says, is set aside and its source items are rewritten again
    recs = load_jsonl(map_file)
    broken = set()
    for t in {r["src_template"] for r in recs}:
        need = max([r["new_idx"] + 1 for r in recs if r["src_template"] == t and r["status"] == "ok"] or [0])
        try:
            have = len(items_of(args.out, t, t.split("_")[0]))
        except Exception:
            have = -1
        if have < need:
            broken.add(t)
            f = args.out / t / f"{t.split('_')[0]}_items.json"
            if f.exists():
                f.rename(f.with_suffix(".json.corrupt"))
            print(f"!! {t}: items file unreadable or incomplete ({have} of {need}); its source items are rewritten again", flush=True)
    if broken:
        write_atomic(map_file, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs if r["src_template"] not in broken))
    done = {(m["src_template"], m["src_idx"]) for m in load_jsonl(map_file)}
    llm = LLMClient(provider="ollama", model=args.model, temperature=args.temperature)
    new_count, fails_in_row = 0, 0
    out_items = {}
    for t in {j[0] for j in jobs}:
        out_items[t] = items_of(args.out, t, t.split("_")[0])

    with map_file.open("a", encoding="utf-8") as mf:
        for (t, lang, level, sec, i, raw, chk, rev, src_round) in jobs:
            if (t, i) in done:
                continue
            if args.limit and new_count >= args.limit:
                break
            exemplar = pick_exemplar(pool.get(t, []), raw.get("id")) if args.arm == "fbex" else None
            prompt = build_prompt(raw, lang, level, chk, rev, exemplar)
            rec = {"src_template": t, "src_idx": i, "src_round": src_round, "src_id": raw.get("id"), "arm": args.arm, "round": args.round,
                   "exemplar_id": exemplar.get("id") if exemplar else None, "model": args.model, "attempts": 0, "tokens": 0}
            t0 = time.time()
            new = None
            request_failures = 0
            for attempt in range(1, MAX_ATTEMPTS + 1):
                rec["attempts"] = attempt
                try:
                    resp = llm.send_request(prompt=f"{prompt}\n\n{JSON_ONLY_SUFFIX}", system_prompt=SYSTEM,
                                            response_format={"type": "json_schema", "json_schema": {"name": "repair", "strict": True, "schema": SCHEMA}})
                    usage = resp.get("usage") or {}
                    rec["tokens"] += usage.get("total_tokens", 0)
                    data = json.loads(resp["choices"][0]["message"]["content"] or "")
                except json.JSONDecodeError:    # unparsable reply: an attempt
                    rec["error"] = "reply is not JSON"
                    continue
                except Exception as exc:        # request error (server unreachable, timeout): an attempt
                    rec["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    request_failures += 1
                    continue
                for k in ("text", "question"):
                    if isinstance(data.get(k), str):
                        data[k] = MARKER.sub("", data[k]).strip()
                data["options"] = [MARKER.sub("", str(o)).strip() for o in data.get("options", [])]
                opts = [PREFIX.sub("", str(o)).strip() for o in data["options"]]
                ans = str(data.get("correct_answer", "")).strip().upper()
                if bad_chars(data.get("text", "") + data.get("question", "") + "".join(opts)):
                    rec["error"] = "reply contains invalid characters"
                    continue
                if "<<<" in data.get("text", "") + data.get("question", "") + "".join(opts) or ">>>" in data.get("text", "") + data.get("question", "") + "".join(opts):
                    rec["error"] = "reply contains the prompt markers"
                    continue
                if (isinstance(data.get("text"), str) and data["text"].strip() and isinstance(data.get("question"), str) and data["question"].strip()
                        and len(opts) == 4 and all(opts) and len({norm(o) for o in opts}) == 4 and ans in "ABCD" and len(ans) == 1):
                    new = {"text": data["text"].strip(), "question": data["question"].strip(), "opts": opts, "ans": ans}
                    rec.pop("error", None)
                    break
                rec["error"] = "reply does not follow the item schema"
            rec["seconds"] = round(time.time() - t0, 1)
            if new is None:
                rec["status"] = "failed"
                fails_in_row = fails_in_row + 1 if request_failures == MAX_ATTEMPTS else 0
            else:
                fails_in_row = 0
                item = json.loads(json.dumps(raw))
                item.update({"id": f"{raw.get('id')}_r{args.round}", "text": new["text"], "question": new["question"], "correct_answer": new["ans"],
                             "phonetic": None, "translation": None, "explanation": None, "audioUrl": None})
                item["options"] = [{"key": k, "content": c, "phonetic": None, "explanation": None} for k, c in zip("ABCD", new["opts"])]
                if sig(item) == sig(raw):
                    rec["status"] = "unchanged"
                elif exemplar is not None and norm(item["text"]) == norm(exemplar["text"]):
                    rec["status"] = "copied_exemplar"
                else:
                    AssessmentItem(**item)       # raises if the bank schema is broken
                    rec["status"] = "ok"
                    lst = out_items.setdefault(t, [])
                    rec["new_idx"] = len(lst)
                    lst.append(item)
                    d = args.out / t
                    d.mkdir(parents=True, exist_ok=True)
                    write_atomic(d / f"{lang}_items.json", json.dumps(lst, ensure_ascii=False, indent=2))
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
            new_count += 1
            print(f"{t} #{i} -> {rec['status']} ({rec['seconds']}s, {rec['tokens']} tok)", flush=True)
            if fails_in_row >= 3:
                print("!! the LLM server did not answer three items in a row; stopping (exit 3)", flush=True)
                return 3
    print(f"done: {new_count} items repaired in this run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
