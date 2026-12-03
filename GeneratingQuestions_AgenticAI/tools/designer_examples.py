# damida - 2026-11-30 - new: the worked example items of the templates as a run folder, for judging (paper_r5/PLAN_round5.md addendum
# 2026-11-30, point 4). Templates as used in Rounds 4-5 (loc/prompts_v5 override + loc/prompts). Only en, ja and ko templates contain
# a complete JSON example (after [CRITICAL TEMPLATE CONTRACT]); the zh templates give only fragments and are skipped. Every sub-question
# of an example becomes one item (shape-only placeholder examples, all four options identical, are skipped), with the same conversion as the generator agent (audio script as stimulus for listening).
"""    GENQ_PROMPTS_OVERRIDE=loc/prompts_v5 ../.venv_lex/bin/python -B tools/designer_examples.py  -> exp/fmt/designer_examples/"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GENQ_PROMPTS_OVERRIDE", "loc/prompts_v5")
from loc.prompt_loader import resolve_prompt_path  # noqa: E402
from agents.level_generators.tts_marker import strip_tts_marker, listening_question  # noqa: E402

OUT = ROOT / "exp/fmt/designer_examples"
n_all = 0
for lang in ("en", "ja", "ko"):
    for L in (1, 2, 3, 4):
        for sec in ("listening", "reading"):
            p = resolve_prompt_path(lang, f"level{L}_{sec}.txt")
            text = p.read_text(encoding="utf-8")
            start = text.find("[CRITICAL TEMPLATE CONTRACT]")
            block = text[text.find("\n[", start):].strip()
            try:
                ex = json.loads(block)
            except json.JSONDecodeError:
                ex = json.loads(block.replace("“", '"').replace("”", '"'))
            items = []
            placeholder = 0
            for it in ex:
                for j, qd in enumerate(it.get("questionDetails") or []):
                    audio = it.get("audioUrl") or qd.get("audioUrl") or ""
                    listening = sec == "listening"
                    stim = strip_tts_marker(audio) if (listening and audio) else (it.get("description") or "")
                    q = listening_question(qd, it) if listening else (qd.get("description") or it.get("description") or "")
                    if len({str(c.get('description')) for c in qd.get('choices') or []}) <= 1:
                        placeholder += 1   # shape-only example (en L1: 'TargetEnglishText', four times 'Choice text'): not an item
                        continue
                    opts = [{"key": chr(65 + i), "content": c.get("description")} for i, c in enumerate(qd.get("choices") or [])]
                    key = next((chr(65 + i) for i, c in enumerate(qd.get("choices") or []) if int(c.get("isAnswer", 0)) == 1), None)
                    items.append({"id": f"{lang}_l{L}_{sec}_ex{j + 1}", "section": sec, "text": stim, "question": q,
                                  "options": opts, "correct_answer": key, "source": str(p.relative_to(ROOT))})
            d = OUT / f"{lang}_l{L}_{sec}"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{lang}_items.json").write_text(json.dumps({"lang": lang, "level": L, "section": sec, "items": items},
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
            n_all += len(items)
            print(f"{d.name}: {len(items)} items ({placeholder} placeholder skipped), keys {[i['correct_answer'] for i in items]} <- {p.relative_to(ROOT)}")
print("total", n_all)
