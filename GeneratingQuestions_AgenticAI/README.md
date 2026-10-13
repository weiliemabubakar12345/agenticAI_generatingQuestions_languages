# Adaptive Test Item Generator Agent

An agentic item-generation pipeline for a multi-language assessment platform (Japanese, Korean, English, Chinese). A level generator asks an LLM for test items from language-specific prompt templates, a **validator** checks that each item really matches its target level, items the validator is unsure about are held for a human, and listening items are turned into audio with Edge-TTS.

---

## Pipeline

![Overall pipeline: generator, validator, review gate, audio, output](docs/pipeline_flow.jpg)

*Solid = built. Dashed = planned. Blue = validator. Orange = human review.*

What is built and what is not:

| Step | Status |
| --- | --- |
| Input, prompts, `GeneratorAgent` and level generators (L1-L4), schema check, Edge-TTS audio, JSON output | Built (`python main.py ...`) |
| Validator (word-list code gate + LLM reviewer) and review gate with `review_queue.json` | Built (`python main.py --validate ...`) |
| Word-list grounding of the generator (seeds drawn from the list, distractors kept inside the band) | Planned |
| Operator review screen (approve / edit / reject items in `review_queue.json`) | Planned |
| Separate duplicate-checker agent | Planned. Today duplicates are skipped by an exact fingerprint check inside `GeneratorAgent` |

---

## How the validator works

The validator answers one question for every generated item: **does this item fit the level it claims?** It never writes items, and it never reports a confidence number made up by the model. Instead it combines two independent opinions and treats disagreement as the signal for a human to look.

### 1. Code gate (`validator/vocab.py`)

For single words and short phrases the code looks the word up in a word list and compares its level with the band of the requested project level (`LEVEL_BANDS`):

| Project level | en (CEFR) | ja (JLPT) | ko (TOPIK) | zh (HSK) |
| --- | --- | --- | --- | --- |
| L1 | A1 | N5 | TOPIK 1 | HSK 2.0 levels 1-2 |
| L2 | A2 | N4 | TOPIK 2 | HSK 2.0 levels 3-4 |
| L3 | B1-B2 | N3-N2 | TOPIK 3-4 | HSK 2.0 levels 5-6 |
| L4 | C1-C2 | N1 | TOPIK 5-6 | HSK 3.0 levels 7-9 |

The result is one flag:

| Flag | Meaning |
| --- | --- |
| `ok` | The word's level lies inside the band |
| `above_level` | The word is harder than the band (too hard for this level) |
| `below_level` | The word is easier than the band (too easy) |
| `unknown` | The word is not in the list. The lists are incomplete, so this is "no opinion", not "wrong" |
| `unavailable` | No word list is installed for this language (see *Word lists* below) |

The bands are a proposal derived from the level names in `loc/prompts`. They are not confirmed by a teacher. Corrections for individual words go in `data/vocab/overrides.csv`.

### 2. LLM reviewer (`validator/evaluator.py`)

A second LLM call reads the item **together with the code gate's facts** and returns `accept` or `reject` plus a reason and feedback. The reviewer judges what code cannot: is the stimulus natural, are the distractors plausible, is exactly one option defensible. Where the code flag says the word is above or below level, the reviewer is told to respect it.

- Prompts live in `validator/prompts/<lang>/level1_evaluate.txt` (en, ja, ko) and `validator/prompts/evaluate_generic.txt` (Chinese).
- Only a level-1 prompt exists. For levels 2-4 the same prompt is reused and the level is named in it (`LEVEL_LABELS` in `agents/validated_agent.py`).
- By default the reviewer is **the same model that generated the item**, which causes self-assessment bias. Use `--evaluator-model` to review with a different model.

### 3. Review gate

An item is held for the operator, instead of being banked or silently dropped, when any of these is true:

| Reason | Trigger |
| --- | --- |
| `reviewer_error` | The reviewer call failed or returned something unusable |
| `reviewer_ignored_code_fact` | The reviewer accepted an item the code flagged `above_level` or `below_level` |
| `audio_failed` | A listening item passed validation but its audio could not be generated |

The reason `word_not_in_list` is recorded in the log but does not hold the item, because that would queue most phrases and sentences. A second word list (`sources_disagree`) exists in the code but is **switched off**: `SECONDARY` in `validator/vocab.py` is empty, because two lists define levels differently and that made results hard to read.

### 4. What happens to one item (`agents/validated_agent.py`)

```
generate one item
  -> validate (code gate + reviewer)
  -> reviewer rejected?     discard, and count the rejection
  -> needs review?          append to review_queue.json, do not bank
  -> duplicate?             skip (fingerprint check against the bank)
  -> listening item?        generate audio (only now, so held items cost no synthesis)
  -> audio failed?          hold with reason audio_failed
  -> bank                   write to {lang}_items.json
```

Details worth knowing:

- One item is generated per round. Rejections use up rounds, so the cap is `max(10, count x 4)` rounds.
- Everything is written to disk after every round, so an interrupted run loses nothing.
- The run stops after 3 consecutive generator failures, so a dead LLM endpoint does not spin until the round cap.
- `ValidatedGeneratorAgent` is a subclass of `GeneratorAgent`. The original generator is not modified, and `main.py` without `--validate` behaves as before.

### 5. Outputs (in `--output-dir`)

| File | Content |
| --- | --- |
| `{lang}_items.json` | The bank: items that passed |
| `review_queue.json` | Held items with their reasons, for the operator |
| `validation_log.json` | Every verdict, the vocabulary flag, and the run statistics |

### 6. Run it

```bash
# real run
python main.py --validate --lang en --level 1 --count 10 --topic daily_life --output-dir ./output

# test the validator without audio
python main.py --validate --lang en --level 1 --count 3 --section listening --no-audio --output-dir ./exp/validate_test

# test the whole flow with stubs: no LLM, no TTS
python main.py --validate --dry-run --lang en --level 1 --count 4 --output-dir ./exp/validate_dry
```

Use a fresh `--output-dir` for each test: an existing bank makes new items count as duplicates.

| Flag | Effect |
| --- | --- |
| `--validate` | Turn the validator and review gate on |
| `--no-vocab` | Skip the word-list code gate (the reviewer gets no vocabulary facts) |
| `--no-review-gate` | Bank unsure items instead of holding them |
| `--evaluator-model NAME` | Use a different model for the reviewer |
| `--dry-run` | Stub generator and reviewer (flow test only) |

### 7. Word lists

One list per language. The lists are **not in the repository**, because the licences of their sources have not been verified (see the warning in `tools/fetch_vocab.py`). Build them once:

```bash
pip install -r requirements.txt
python tools/fetch_vocab.py      # en, ko, zh (Re-RIGHT), ja (elzup JLPT) -> data/vocab/
python tools/build_zh_list.py    # zh_project.csv, the HSK list matching the project levels
```

| Language | Source |
| --- | --- |
| en | Re-RIGHT list (derived from the English Vocabulary Profile), CEFR A1-C2 |
| ja | `elzup/jlpt-word-list`, JLPT N5-N1, with readings |
| ko | Re-RIGHT list (NIKL), TOPIK 1-6 |
| zh | HSK 2.0 and 3.0 from `drkameleon/complete-hsk-vocabulary` (MIT), mapped to the project levels |

`data/vocab/overrides.csv` is the one file that **is** in the repository: hand-made corrections (for example こんにちは is N3 in the list but is taught on day one). Its seed rows are proposals and need a teacher's confirmation.

Without the lists the validator still runs, but only as the LLM reviewer, and it prints a warning at the start.

### 8. What has been measured, and what has not

Experiments use `tools/sweep_bands.py`: every ground-truth word is claimed at each of the 4 levels, and the validator should accept only the true level. State as of 2026-10-13, 12B reviewer plus code gate, one run each:

| Language | Wrong-level claims rejected | Correct-level claims accepted |
| --- | --- | --- |
| English (12 words, 48 calls) | 35/36 (the 1 miss was held by the review gate) | 9/12 |
| Korean (8 words) | 24/24 | 8/8 |
| Chinese (8 words) | 24/24 | 7/7 |

Read these numbers with care:

- **They show faithfulness to the word list, not accuracy.** For ko, zh and en the ground truth *is* the same list the code uses, so the code side is right by construction. Independent labels from a native speaker are still missing.
- The three English false rejections were complaints about distractor quality, not word level. The reviewer's verdict mixes level and quality. Splitting it into two verdicts is the next planned change.
- The test items and distractors were written by an AI and not checked by a native speaker.
- Only word-level items were tested. For paragraphs and conversations (levels 3-4) the code gate mostly returns `unknown`, so the LLM reviewer carries the judgement there.
- Choosing a different list changes the result: with an Oxford-based truth the English acceptance was 1/8.

---

## Project directory structure

```text
.
├── .env                        # Environment variables (API keys, endpoint, model)
├── main.py                     # CLI entrypoint (add --validate for the validator)
├── requirements.txt
│
├── agents/
│   ├── generator_agent.py      # Coordinator: generate, dedupe, save
│   ├── validated_agent.py      # GeneratorAgent + validator + review gate
│   └── level_generators/       # level1..level4 generators
│
├── validator/                  # The validator
│   ├── vocab.py                # Word-list code gate, LEVEL_BANDS
│   ├── evaluator.py            # LLM reviewer and the review-gate rules
│   ├── dry_run.py              # Stubs for --dry-run
│   └── prompts/                # Reviewer prompts (en, ja, ko, generic)
│
├── core/
│   ├── config.py               # API-key checks and default models per provider
│   ├── llm_client.py           # LLM client (OpenAI-compatible: Groq, OpenRouter, OpenAI, Ollama)
│   └── tts_engine.py           # Edge-TTS audio
│
├── loc/
│   ├── prompt_loader.py        # Loads generator prompts
│   ├── voice_config.py         # TTS voices per language
│   └── prompts/                # Generator prompts: en, ja, ko, zhs, zht
│
├── schemas/items_schemas.py    # Pydantic models: AssessmentItem, ItemBatch
├── utils/                      # audio_helper.py, chinese_converter.py
│
├── tools/                      # Experiments and word-list tooling
│   ├── fetch_vocab.py, build_zh_list.py   # build data/vocab/
│   ├── sweep_bands.py          # does the validator detect the true level? (main experiment)
│   └── check_*.py, review_*.py, sweep_validators.py, analyze_items.py, probe_model.py
│
├── data/vocab/                 # Word lists (built locally, not in git) + overrides.csv (in git)
├── docs/pipeline_flow.jpg      # The pipeline diagram above
└── output/                     # Generated items and audio (not in git)
```

---

## CLI usage

```bash
python main.py --lang <en|ja|ko|zhs|zht> --level <1|2|3|4> [--section <listening|reading|auto>] [--topic "<topic>"] [--count <n>] [--output-dir <dir>] [--no-audio] [--validate ...]
```

| Flag | Type | Description | Default |
| --- | --- | --- | --- |
| `--lang`, `-l` | string | Target language. Chinese is `zhs` (simplified) or `zht` (traditional). `--validate` supports en, ja, ko, zhs, zht | `en` |
| `--level`, `-lvl` | int | 1: words/phrases, 2: short sentences, 3: paragraphs, 4: conversations | `1` |
| `--section`, `-s` | string | `listening`, `reading`, or `auto` (balances the two) | `auto` |
| `--topic`, `-t` | string | Topic or theme for the stimulus | `daily_life` |
| `--count`, `-c` | int | Number of items to generate | `10` |
| `--output-dir`, `-o` | path | Where JSON and audio are written | `./output` |
| `--no-audio` | flag | Skip Edge-TTS audio | audio on |
| `--validate` | flag | Validator and review gate (see above) | off |

### Examples

```bash
# Level 1 Japanese greetings with audio
python main.py --lang ja --level 1 --topic "Greetings" --count 5

# Level 4 Korean reading, validated
python main.py --validate --lang ko --level 4 --section reading --topic "Academic Debates" --count 3
```

Output goes to `{output-dir}/{lang}_items.json`, plus `batch_{lang}.json`, a merged `{lang}_all_levels.json`, `token_usage.json`, and audio under `audio/{lang}/`. For Chinese, the other script is also written (`zhs` produces `zht` and the reverse).

---

## Output format

Items are validated against `schemas/items_schemas.py` (`AssessmentItem`). The bank file `{lang}_items.json` and `batch_{lang}.json` follow the `ItemBatch` format. A real item from a validated run (`audioUrl` shown as it looks when audio was generated):

```json
{
  "lang": "en",
  "level": 1,
  "topic": "daily_life",
  "count": 1,
  "items": [
    {
      "id": "en_l1_ffcf32",
      "section": "listening",
      "text": "Water",
      "phonetic": null,
      "translation": null,
      "question": "Select the correct spelling of the word you hear.",
      "options": [
        { "key": "A", "content": "Warter", "phonetic": null, "explanation": null },
        { "key": "B", "content": "Watter", "phonetic": null, "explanation": null },
        { "key": "C", "content": "Water",  "phonetic": null, "explanation": null },
        { "key": "D", "content": "Wather", "phonetic": null, "explanation": null }
      ],
      "correct_answer": "C",
      "explanation": null,
      "audioUrl": "audio/en/item_Water.mp3"
    }
  ]
}
```

`audioUrl` is `null` for reading items, and for listening items when audio was disabled (`--no-audio`).

### IRT parameters

The generator prompts in `loc/prompts/<lang>/` ask the LLM for IRT fields (`difficulty`, `discrimination`, `guessing`, `category_id`). The ranges differ per language and level, so read the prompt files for the exact values. The current `AssessmentItem` schema does not keep these fields, so they do not reach the output files.

---

## Module flow

1. **`main.py`** parses the arguments. With `--validate` it builds `ValidatedGeneratorAgent`, otherwise `GeneratorAgent`.
2. **`loc/prompt_loader.py`** loads the prompt template for the language, level and section.
3. **`agents/level_generators/levelN_generator.py`** calls the LLM through **`core/llm_client.py`** and builds the items.
4. **Validator (only with `--validate`):** `validator/vocab.py` runs the code gate, `validator/evaluator.py` runs the reviewer, and the review gate decides whether the item is banked, held, or discarded.
5. **Duplicate check:** an exact fingerprint of text, question and options against the bank.
6. **`schemas/items_schemas.py`** enforces the item structure.
7. **`core/tts_engine.py` and `utils/audio_helper.py`** create the `.mp3` for listening items.
8. The bank is saved to `{lang}_items.json`.
