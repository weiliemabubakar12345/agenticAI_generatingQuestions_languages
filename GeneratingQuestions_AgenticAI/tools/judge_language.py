# damida - 2026-11-23 - edit: --protocol key-aware (the judge sees the key; intended wrong forms in distractors of a form/spelling item are not faults;
#                       option labels written into the option text are stripped first, as in the pipeline with --language-rules)
# damida - 2026-11-21 - new: language-quality judge (Claude), a second judge question that the key-blind judge does not answer
"""
Language-quality judge over saved items: is the text clean, in the right language, without typos?

The key-blind judge (tools/judge_blind.py) scores answerability and level. It does not score the language itself, so an item with a Vietnamese word
inside Korean text, a typo (台湿, 부증, もん) or a cut-off sentence can still be "valid". Human raters found such items in the bank on 2026-11-21.
This judge sees only the text, the question and the four options (no key, no claimed level, no validator verdict) and answers one thing:

    language_ok  true when the text has no major language fault:
                 (a) a word or character of another language, (b) a misspelling or non-word, (c) garbled or cut-off text or an unmatched bracket,
                 (d) the wrong Chinese script (Simplified in a Traditional item or the reverse), (e) a wrong particle/grammar that changes the sense.
    minor        style problems (stiff, translated-sounding wording) are listed but do not make language_ok false.

    ../.venv_genq/bin/python tools/judge_language.py --out exp/judge/language_sonnet55_v4 --bank-key v1 --sync 5      # test, prints tokens
    ../.venv_genq/bin/python tools/judge_language.py --out exp/judge/language_sonnet55_v4 --bank-key v1 --max-usd 4   # all (resumable)

--bank-key X = the items of bank variant X of run v4 (exp/check/bank_v4_variants.json). v2 is not a subset of v1: run v1, v2 and v2+blind (reruns skip done items).
The key is read from ANTHROPIC_API_KEY (repo .env); it is never printed.
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
import anthropic  # noqa: E402
from result_index import items_of  # noqa: E402
from validator.item_checks import strip_option_labels  # noqa: E402

from validator.language_judge import KEY_NOTE, LANG, PRICE, PROMPT, SYSTEM, build_prompt, parse  # noqa: E402


def pending(bank_key, done, strip=False):
    bank = json.loads((ROOT / "exp/check/bank_v4_variants.json").read_text())[bank_key]
    out = []
    for run, template, idx in sorted(map(tuple, bank)):
        if (run, template, idx) in done:
            continue
        lang = template.split("_")[0]
        item = items_of(ROOT / "exp/fmt" / run, template, lang)[idx]
        if strip:
            item = json.loads(json.dumps(item))
            strip_option_labels(item)      # as the pipeline with --language-rules and the survey sheet show the item
        out.append((run, template, idx, lang, item))
    return out


def ask(client, model, rec, protocol="language-only"):
    run, template, idx, lang, it = rec
    t0 = time.time()
    msg = client.messages.create(model=model, max_tokens=900, system=SYSTEM, messages=[{"role": "user", "content": build_prompt(it, lang, protocol)}])
    j = parse("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
    r = {"run": run, "template": template, "idx": idx, "lang": lang, "judge_model": model, "protocol": protocol,
         "parse_ok": j["parse_ok"], "seconds": round(time.time() - t0, 2),
         "usage": {"in": msg.usage.input_tokens, "out": msg.usage.output_tokens}}
    r.update({k: v for k, v in j.items() if k != "parse_ok"})
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--bank-key", default="v1")
    ap.add_argument("--sync", type=int, default=0, help="only this many items (test)")
    ap.add_argument("--max-usd", type=float, default=4.0)
    ap.add_argument("--protocol", choices=("language-only", "key-aware"), default="language-only",
                    help="key-aware: the judge sees the key and is told that wrong forms in distractors of a form/spelling item are intended")
    ap.add_argument("--strip-labels", action="store_true",
                    help="remove option labels written into the option text first (validator/item_checks.strip_option_labels), as the pipeline does "
                         "with --language-rules; always on with --protocol key-aware")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / "results.jsonl"
    done = set()
    if f.exists():
        for x in f.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                if r.get("parse_ok"):
                    done.add((r["run"], r["template"], r["idx"]))
    todo = pending(a.bank_key, done, strip=a.strip_labels or a.protocol == "key-aware")
    if a.sync:
        todo = todo[: a.sync]
    pin, pout = PRICE[a.model]
    print(f"{len(todo)} items to judge, {len(done)} done", flush=True)
    client = anthropic.Anthropic()
    spent = 0.0
    with ThreadPoolExecutor(a.threads) as ex, open(f, "a", encoding="utf-8") as out:
        for k, r in enumerate(ex.map(lambda rec: ask(client, a.model, rec, a.protocol), todo), 1):
            spent += (r["usage"]["in"] * pin + r["usage"]["out"] * pout) / 1e6
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  ~${spent:.2f}", flush=True)
            if spent > a.max_usd:
                print("budget reached; rerun to continue", flush=True)
                break
    print(f"done. ~${spent:.2f} spent", flush=True)


if __name__ == "__main__":
    main()
