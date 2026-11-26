# damida - 2026-11-21 - new: proofreading prompt for the open reviewer model (gemma3:12b, Ollama), compared with the Sonnet language judge
"""
Would the open reviewer model find the language faults that the Claude language judge (tools/judge_language.py) finds?

Same items, same question as judge_language.py (text, question and options only; no key, no level), asked of gemma3:12b through Ollama's
/api/chat with temperature 0 and JSON output. Resumable. Evaluation: tools/proofread_eval.py.

    ../.venv_genq/bin/python tools/proofread_gemma.py --out exp/validate/proofread_gemma3_12b_v4 --bank-key v1 [--limit 20]
    (then --bank-key v2 and --bank-key v2+blind; items already done are skipped)

OLLAMA_URL (default http://localhost:11434) = the Mac's own Ollama; the server tunnel (localhost:11435) works the same way.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from result_index import items_of  # noqa: E402

LANG = {"en": "English", "ja": "Japanese", "ko": "Korean", "zhs": "Simplified Chinese", "zht": "Traditional Chinese"}
PROMPT = """You proofread one multiple-choice item of a {lang} language test. The item was written by an AI and may contain language faults.
Do not solve the item. Only check the language.

TEXT:
{text}

QUESTION:
{question}

OPTIONS:
{options}

Report a fault ONLY if you are sure. Faults:
 a) a word or character of another language inside the text (for example English or Vietnamese words inside Korean)
 b) a misspelled word or a word that does not exist in {lang}
 c) garbled or cut-off text, a bracket that is not closed
 d) wrong Chinese script (the item must be {script}) - Chinese only
 e) a grammar error that makes a sentence ungrammatical
Do NOT report: stiff wording, style, or options that are wrong on purpose.

Answer with JSON only: {{"language_ok": true/false, "faults": [{{"type": "a|b|c|d|e", "quote": "<exact words>"}}]}}"""


def ask(url, model, rec):
    run, template, idx, lang, it = rec
    opts = "\n".join(f"{o['key']}. {o.get('content') if isinstance(o, dict) else o}" for o in it.get("options") or [])
    script = {"zhs": "Simplified Chinese characters only", "zht": "Traditional Chinese characters only"}.get(lang, "n/a")
    prompt = PROMPT.format(lang=LANG.get(lang, lang), text=it.get("text") or "", question=it.get("question") or "", options=opts, script=script)
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "format": "json",
                       "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 300}}).encode()
    t0 = time.time()
    req = urllib.request.Request(url + "/api/chat", body, {"Content-Type": "application/json"})
    raw = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
    try:
        j = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        j = json.loads(m.group(0)) if m else None
    r = {"run": run, "template": template, "idx": idx, "lang": lang, "model": model, "protocol": "proofread", "seconds": round(time.time() - t0, 1),
         "parse_ok": bool(isinstance(j, dict) and isinstance(j.get("language_ok"), bool))}
    if r["parse_ok"]:
        r.update(language_ok=j["language_ok"], faults=j.get("faults") or [])
    else:
        r["raw"] = raw[:400]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gemma3:12b")
    ap.add_argument("--bank-key", default="v1")
    ap.add_argument("--limit", type=int, default=0)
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
    bank = json.loads((ROOT / "exp/check/bank_v4_variants.json").read_text())[a.bank_key]
    todo = []
    for run, template, idx in sorted(map(tuple, bank)):
        if (run, template, idx) not in done:
            lang = template.split("_")[0]
            todo.append((run, template, idx, lang, items_of(ROOT / "exp/fmt" / run, template, lang)[idx]))
    if a.limit:
        todo = todo[: a.limit]
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    print(f"{len(todo)} to do, {len(done)} done", flush=True)
    with open(f, "a", encoding="utf-8") as out:
        for k, rec in enumerate(todo, 1):
            r = ask(url, a.model, rec)
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            if k % 20 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  last {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
