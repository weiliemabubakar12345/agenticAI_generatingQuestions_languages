# Adaptive Test Item Generator Agent

An agentic item-generation pipeline for a multi-language assessment platform (Japanese, Korean, English, Chinese). A level generator asks an LLM for test items from language-specific prompt templates, a **validator** checks that each item really matches its target level, items the validator is unsure about are held for a human, and listening items are turned into audio with Edge-TTS.

---

## Pipeline

![Pipeline from the paper: generator, validator, review gate, duplicate check, audio, item bank, and human evaluation](docs/pipeline_flow.png)

*Solid = built and used for the main results. Dashed blue = revised validator tested on Round 3. Dashed orange and grey = human steps: blind surveys have been carried out; the review queue has not. Audio synthesis was off in the experiments.*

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

| Project level | en (CEFR) | ja (JLPT) | ko (TOPIK) | zh (TOCFL) |
| --- | --- | --- | --- | --- |
| L1 | below A1 | below N5 | below TOPIK 1 | Novice 1-2 (below Band A) |
| L2 | A1-A2 | N5-N4 | TOPIK 1-2 | Band A (levels 1-2) |
| L3 | B1-B2 | N3-N2 | TOPIK 3-4 | Band B (levels 3-4) |
| L4 | C1-C2 | N1 | TOPIK 5-6 | Band C (level 5) |

L1 and L2 follow the supervisor's instruction (L1 = below the standard scale, L2 = its first two levels; Chinese uses the TOCFL list he supplied). English L1/L2 follow the same pattern but were not confirmed. **Limit:** there is no word list below N5 / TOPIK 1 / A1, so for L1 the gate can only flag words *above* the lowest level; it cannot tell a "below N5" word from an N5 word. Chinese is the exception, because TOCFL has real Novice 1-2 lists.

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
- > damida - 2026-11-16 - changed: those Level-1 prompts are written for one spoken word (dictation / word meaning) and
  never ask whether a passage is complete or matches the question; on the four banks the gpt-4.1-mini reviewer with
  them accepted 109 of the 194 items the rule checks (section 4b) reject. Every item now gets the key-blind
  `validator/prompts/evaluate_item.txt` (the key is never shown; a model that sees it tends to agree with it): the target level's template description, all four options, a request to
  solve the item itself (`my_answer`), and six checks (complete stimulus, question matches
  stimulus, exactly one correct option = the key, correct language and script, level fit, distractors). An accept
  whose `my_answer` is not the key is counted as a reject. `--reviewer-prompt legacy` restores the old behaviour
  (the paper's runs up to 2026-11-15 used it).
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
  -> rule checks (validator/item_checks.py)   reject -> discard; hold -> review_queue.json
  -> validate (code gate + reviewer)
  -> reviewer rejected?     discard, and count the rejection
  -> needs review?          append to review_queue.json, do not bank
  -> solver (if --solver-model): not exactly one correct option = the key, or a major problem -> hold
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

### 4b. Rule checks and blind solver

> damida - 2026-11-16 - added: the human-evaluation form (paper_draft/gform) showed banked items that the reviewer
> and the judge had accepted although a learner cannot answer them. Two steps were added to the validator.

**Rule checks** (`validator/item_checks.py`, always on, no LLM, `--no-item-checks` turns them off). Faults visible in
the text itself:

| Code | Severity | Example from the banks |
| --- | --- | --- |
| `truncated_text` | reject | passage ends with "..." (`当前关于科技伦理的讨论...`) |
| `placeholder_text` | reject | `[INSERT CONTENT HERE]`, `[段落一]` left in the passage |
| `blank_missing` / `instruction_mismatch` | reject | question asks about `( ㄱ )`, or the instruction says `完成填空`, but the text has no blank |
| `question_in_text` / `text_is_question` | reject | the "passage" is the question itself (`上個週末，王先生和家人一起去了哪裡？`) |
| `person_not_in_text` | reject | question asks about 王先生, the passage is about 王太太 |
| `synonymous_options` | reject | `따라서` and `그러므로` both offered: two keys |
| `particle_mismatch` (ko) | reject | key gives `출구이 있습니다` (must be `출구가`) |
| `wrong_script` (zhs/zht) | reject | a zht item written in Simplified characters (`阅读短文`, `标准间`), needs opencc |
| `blank_repeats_next_word` (ko) | hold | `카페에 (가서) 갔습니다`: the key repeats the verb after the blank |
| `unused_blank` | hold | a `( ㄱ )` in the text that the question does not use |
| `text_ends_with_question` | hold | the passage ends with a question |
| `text_too_short` | hold | L3/L4 reading passage under 60/80 CJK characters or 30/45 English words |

**Blind solver** (`validator/solver.py`, on by default when `ANTHROPIC_API_KEY` is set: Claude Haiku 5.5; `--no-solver` turns it off). A second model answers the item WITHOUT the key:
it judges every option on its own (for a blank it writes the completed sentence first), says whether the stimulus alone
answers the question, and lists problems as major or minor. The item is banked only if exactly one option is correct,
that option is the key, and no major problem is named; otherwise it is held. A solver call failure also holds the item.
Use a model stronger than the generator (`--solver-model claude-sonnet-5-5 --solver-provider anthropic`).

Measured on the 50 items of the human form (2026-11-16, one run each): rules + Sonnet 5.5 held or rejected every item
with a structural or answer fault found by hand review, plus two more (en 2: options A and D both defensible; ja 2:
"yesterday" not in the text). Still let through: wording faults the solver calls minor (ja 3 `読み方を挙げて`, ja 7
question about "physical change" while the text is about social problems). Haiku 5.5 found almost the same set with
less accurate reasons. **No automatic check makes a bank error-free; keep a human check of a sample.**

Existing banks (nothing is generated, the original files are not changed):

```bash
../.venv_genq/bin/python tools/check_bank.py --out exp/check/rules RUNS...                       # rules only, free
../.venv_genq/bin/python tools/check_bank.py --out exp/check/sonnet55 --solver-model claude-sonnet-5-5 \
    --max-usd 15 --clean-dir exp/clean RUNS...                                                   # + solver, cleaned copies
```

### 4c. Template fixes (root cause of many faults)

> damida - 2026-11-16 - changed `loc/prompts` (backup of the old files: `exp/backup_templates_20261116/prompts`).
> Generation runs before this date used the old templates; compare models only within one template version.

What the banks showed and what was changed:

| Fault in the banks | Cause in the template | Change |
| --- | --- | --- |
| Chinese passages cut off with "..." (`…双重困境...`) | the example passage in the field list ended with "..." and models copied it | example passages completed (no "...") |
| zht items in Simplified characters (`阅读短文`, `学校`) | the zht templates themselves contained Simplified text (L1 reading example entirely Simplified) | all zht templates converted to Taiwan Traditional (OpenCC `s2tw`) |
| en L4 reading: `[INSERT CONTENT HERE]` in every item (7/7 old, 10/10 new in the 2026-11-16 pilot) | the example passage itself contained `[2] [INSERT CONTENT HERE] [3]` | replaced by a real sentence (2026-11-17); the example's key (position [3]) is unchanged |
| copied example passages (232 items), questions not matching the passage, two correct options | no rule against it | 【内容要求】 / 【內容要求】 block (zh) and `[CONTENT RULES]` block (en, ja, ko): new complete stimulus, no copy of the example, questions only about what the stimulus says, exactly one correct option, correct script |

Tools that read the templates as data use the version a run was made with (damida - 2026-11-17):
`tools/param_table.py` (leak, BLEU/ROUGE-L vs template) reads `TEMPLATES.txt` in the run folder, else the backup of
the old templates, so the paper's tables for runs made before the change do not move; `tools/judge_blind.py` reads
the level rubric from one fixed folder for every run (`--spec-prompts`, default the old templates, as in the first
Sonnet judge run). `tools/paper_numbers_by_judge.py` recomputes the main paper numbers per judge/reviewer setup
into a separate folder (`exp/tables_judge_compare`) without touching `exp/tables/`.

The format contract (`loc/template_contract.py`: keys, fixed values, ranges) is unchanged for all 40 templates
(checked by loading the contract from the old and the new files). The opening lines that the reviewer and the judge
use as level description changed only in the zh example line and the zht script.

### 4d. Revised validator (v2) and blind level guess

Added 2026-11-20 after the second round; the first validator (sections 1-4b) stays the default. Tested on a third run (1,322 items):
valid share of the bank 63.4% (v1) -> 68.3% (v2) -> 80.5% (v2 + blind level guess), bank 527 -> 460 -> 354 items
(`exp/check/validator_compare_v4_final.md`; the blind level guess was chosen after that run was scored, so 80.5% is not an independent estimate).

* `validator/level_check.py` splits the item with standard tokenizers (spaCy, fugashi, kiwipiepy, jieba + OpenCC) and looks the words up in the word lists.
  Level 4 items are held when fewer than 20% of the listed words belong to the Level-4 band (at least 3 listed words). Raises an error, never skips silently, when the tokenizers are missing (`../.venv_lex`).
* `validator/item_checks.py` with `v2=True`: three rule checks corrected (blank wording, person-name stem, person not in text = hold instead of reject).
* `validator/prompts/evaluate_item_v2.txt`: reviewer prompt with the full templates of all four levels.
* `validator/prompts/level_blind.txt` and `evaluator.predict_level_blind`: the reviewer names the level without the claimed level; below the claim = hold.
* `validator/level_model.py` + `level_model_v3.json`: exploratory logistic level model (trained on the second round only); not part of the validator of the paper.
* Re-evaluation on saved items needs no new generation: `tools/validator_compare.py --tag v4` (see `tools/README.md`). Tests: `tests/test_validator.py`.
* `--language-rules` (added 2026-11-21 after the human raters' comments; post-hoc, not part of v1/v2; **on by default since 2026-11-23**, off with `--no-language-rules`): holds items with characters or words of another language, or brackets that do not close. Measured by `tools/judge_language.py` + `tools/language_eval.py` (`exp/check/language_eval_v4.md`).
  Since 2026-11-23 the same flag also holds one character of the other Chinese script (`wrong_script_single`), a Korean particle blank right after a written particle (`blank_after_particle`, 학교에(____)), an option already written next to the blank (`option_next_to_blank`), Korean options in Chinese characters only (`foreign_option`), and strips an option's own label from its text ("A 商店" -> "商店"; a repair, not a hold).
* Optional `--language-judge [model]` (2026-11-23; default `claude-sonnet-5-5`, needs `ANTHROPIC_API_KEY`): after all other checks, `validator/language_judge.py` holds items with a language fault (another language, misspelling/non-word, cut-off text, wrong script, grammar). Measured in `exp/check/language_gate_v4.md` (`tools/language_gate_eval.py`).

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
| `--reviewer-prompt item\|item2\|legacy` | Reviewer prompt: `item` (default, key-blind, see section 2), `item2` (full level template of all four levels, section 4d) or the old key-visible Level-1 prompt |
| `--validator-v2` | Validator v2 (section 4d): revised rule checks, lexical hold for Level 4, reviewer prompt `item2` |
| `--blind-level` | The reviewer guesses the level of Level 3/4 items without the claimed level; items below the claim are held. **`--validator-v2 --blind-level --no-language-rules` reproduces the validator reported in the paper** |
| `--validator-v3` | Exploratory: validator v2 + the frozen level model (`validator/level_model.py`) + blind level guess. Not adopted (no gain over v2 + blind level) |
| `--no-language-rules` | Turn off the language rules (on by default since 2026-11-23; see section 4d): other-language text, unbalanced brackets, one character of the other Chinese script, misplaced Korean blank, option next to its blank; option labels stripped from option text |
| `--language-judge [MODEL]` | Optional Claude language judge (default `claude-sonnet-5-5`, needs `ANTHROPIC_API_KEY`, about US$0.003 per item that reaches it): holds items with a typo, non-word, foreign word, cut-off text, wrong script or grammar fault. **Recommended when building a bank that will be used**; held items go to `review_queue.json` for a native speaker to fix or drop |
| `--no-item-checks` | Skip the rule checks of section 4b |
| `--solver-model NAME` | Solver model; default `claude-haiku-5-5` (anthropic) when `ANTHROPIC_API_KEY` is set |
| `--no-solver` | Turn the blind solver off |
| `--solver-provider NAME` | Provider of the solver: `anthropic`, `openai`, `groq`, `openrouter`, `ollama` (default `--provider`) |

### 7. Word lists

One list per language, stored in `data/vocab/` (uploaded to the repository at the supervisor's request). **Licence warning:** the licences of the Re-RIGHT and JLPT sources have not been verified (see `tools/fetch_vocab.py`); the TOCFL list is the supervisor's file. To rebuild the lists:

```bash
pip install -r requirements.txt
python tools/fetch_vocab.py                                   # en, ko (Re-RIGHT), ja (elzup JLPT) -> data/vocab/
python tools/build_zh_list.py                                                                  # zh, step 1: HSK-based list (zh_project.csv, MIT source)
python tools/build_zh_tocfl.py data/vocab/source/tocfl_wordlist_20240923.xlsx data/vocab/zh_tocfl.csv --hsk data/vocab/zh_project.csv   # zh, step 2: TOCFL + HSK-only words
```

| Language | Source |
| --- | --- |
| en | Re-RIGHT list (derived from the English Vocabulary Profile), CEFR A1-C2 |
| ja | `elzup/jlpt-word-list`, JLPT N5-N1, with readings |
| ko | Re-RIGHT list (NIKL), TOPIK 1-6 |
| zh | `zh_tocfl.csv` = the supervisor's TOCFL 2.0 list (7 levels: Novice 1-2, Levels 1-5; Traditional, with Simplified added by OpenCC) **plus** the words that only the HSK-based list `zh_project.csv` has (7,338 entries, approved by the supervisor). Where a word is in both lists, the TOCFL level wins; variant forms of TOCFL words are skipped (73). HSK-only words get the TOCFL name of their project level (L1 = TOCFL-N2, L2 = TOCFL-2, L3 = TOCFL-4, L4 = TOCFL-5), so their levels follow the HSK mapping and were not reviewed by a teacher. 98% of them are L3/L4 The build writes three files in this order: `zht.csv` = the whole list in Traditional (TOCFL as it is written; HSK entries that exist only in Simplified are converted with OpenCC `s2tw`, 21 words, 15 of them also kept in their original spelling because `s2tw` can pick a rarer variant, e.g. 拐杖 to 柺杖); then `zhs.csv` = `zht.csv` converted to Simplified (OpenCC `t2s`, with `tw2s` deciding only 著/着, so 著急 becomes 着急 and 著名 stays). `zh_tocfl.csv` holds both and is what the tools use with `--lang zh`; the agent loads `zhs.csv` for `zhs` and `zht.csv` for `zht`. Known gaps: HSK words 熏陶 and 麻痹 are missing from both files, and the conversions were checked on the project's ground-truth items only, not by a native speaker |

`data/vocab/overrides.csv` holds hand-made corrections (for example こんにちは is N3 in the list but is taught on day one). Its seed rows are proposals and need a teacher's confirmation.

Without the lists the validator still runs, but only as the LLM reviewer, and it prints a warning at the start.

### 8. What has been measured, and what has not

> **Note:** every number below was measured with the earlier level mapping (L1 = N5 / A1 / TOPIK 1 / HSK 1-2, L2 = N4 / A2 / TOPIK 2 / HSK 3-4). The mapping has since changed (see the table in section 1) and the Chinese list is now TOCFL, so the sweeps must be re-run before these figures are quoted for ja, ko, zh or any L1/L2 claim.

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

## Template format (output contract)

> damida - 2026-11-05 - added: every generator reply is checked against its `loc/prompts` template, and the format mode is selectable for model comparisons.

The templates in `loc/prompts/<lang>/level<N>_<section>.txt` are the required output format. `loc/template_contract.py` reads the contract **from the template file itself**: the keys come from the JSON example under `[CRITICAL TEMPLATE CONTRACT]` (en, ja, ko) or from the field list under `【JSON 输出格式规范】` (zhs, zht), and the values come from the rule lines (`"level" MUST be set strictly to 1`, `range of -2.0 to -1.0`, ...). Nothing is hand-coded per file.

`validator/format_check.py` checks every reply in three layers, recorded separately:

| Layer | Passes when |
| --- | --- |
| parse | the reply is JSON (a ```` ```json ```` fence is removed for every model alike and recorded as `fenced`) |
| structure | top-level shape, keys and types are exactly the template's (no missing or extra keys) |
| contract | fixed `level` / `category_id` / `subTotal`, `difficulty` and `discrimination` inside the stated range, `subTotal` = number of `questionDetails`, `sequence` 1..n, 4 distinct options with exactly one `isAnswer: 1`, `guessing` = correct / options, `audioUrl` null for reading and `BROWSER_TTS:<script>` for listening |

Only rules a template states are enforced. A single example value (zh `discrimination: 0.75`) is an illustration, not a rule, and is not checked.

> damida - 2026-11-06 - note: three rules are checked for every template even where its text does not spell them out: `subTotal` = number of `questionDetails` and `guessing` = correct / options (they define the field), and options must be non-empty and distinct (an item with two identical options, one right and one wrong, cannot be answered; most templates do not state this rule, so it is our quality rule).

### Format modes (`--format-mode`)

The prompt text is identical in every mode; only what the API is told changes.

| Mode | API request | Reply that breaks the template |
| --- | --- | --- |
| `schema` (default) | structured output, `response_format: json_schema` (strict) built from the template | retried |
| `schema-strict` | as `schema`, plus the array lengths the template states: 4 choices per question (except the en L1 dictation, which allows none), a fixed `subTotal` (or its stated minimum), exactly one item when the template asks for one | retried |
| `prompt` | no `response_format`: the template in the prompt is the only instruction | retried |
| `legacy` | `response_format: json_object` (the original behaviour) | used anyway, only logged |

Retries are capped at `MAX_LLM_RETRIES` (3) attempts for every model alike; after that the generation call fails.

`--retry-feedback` (off by default, damida - 2026-11-05): on a retry, the prompt ends with the rules the previous reply broke, taken from the checker's output (same wording for every model; the first attempt and the template files are never changed). It helps the model, so `score_format.py` reports it as a separate row (`schema+fb`) and the two numbers are reported side by side: without help = the model's own adherence, with feedback = how far adherence can be raised. Strict structured output only allows an object at the top level, while en/ja/ko templates ask for an array, so `schema` asks for `{"items": [item]}` and stores `[item]`.

`prompt` measures how well a model follows the template on its own; `schema` makes the format the same for every model so the content can be compared fairly. Report both.

> damida - 2026-11-06 - added `schema-strict` (approved by Kak Weiliem). Plain `schema` leaves array lengths open, so a model may return an empty `choices` list or several items; how often depends on the Ollama version (qwen2.5:7b on the same 10 templates: 74% on the Mac's Ollama vs 96% on the server's). `schema-strict` closes that gap: 93% for qwen2.5:7b and 56% -> 71% for gemma3 4B on the Mac. The prompt is unchanged and `schema` produces exactly the same JSON schema as before, so runs made with `schema` stay comparable. Compare models only within one mode.

### Files written per run (in `--output-dir`)

| File | Content |
| --- | --- |
| `format_log.jsonl` | one line per attempt: model, mode, lang, level, section, layer results, violations, tokens, seconds |
| `{lang}_template_items.json` | every reply that followed the template, exactly as the model wrote it (also items later dropped by the reviewer or as duplicates) |
| `llm_raw_*.json` / `.raw.txt` | the accepted reply, parsed and as raw text (as before) |

### Compare models

```bash
# same prompt, temperature and count for every model; one fresh output dir per run
python main.py --provider ollama --model qwen2.5:7b --temperature 0.7 --format-mode prompt \
    --lang en --level 1 --section reading --count 10 --no-audio --output-dir exp/fmt/qwen2.5_prompt_en_l1
python main.py --provider ollama --model qwen2.5:7b --temperature 0.7 --format-mode schema \
    --lang en --level 1 --section reading --count 10 --no-audio --output-dir exp/fmt/qwen2.5_schema_en_l1

python tools/score_format.py exp/fmt/* --csv exp/fmt/format_scores.csv
```

`score_format.py` reports per model, mode, language, level and section: first-try adherence, the pass rate of each layer, the final rate after retries, attempts per call, and the most frequent violation.

### Ollama: context size

> damida - 2026-11-05 - added: Ollama requests use the native `/api/chat` with `num_ctx`.

Ollama's OpenAI-compatible `/v1` endpoint ignores `num_ctx`, so the server default applies (4096 tokens on the project server, measured) and a longer prompt is cut **from the front without an error**. L3/L4 prompts plus the avoid list and a long reply pass that limit. `LLMClient` therefore calls Ollama's native `/api/chat` and sends `num_ctx` with every request:

| `.env` variable | Default | Meaning |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | as before; the native URL is the same without `/v1` |
| `OLLAMA_NUM_CTX` | `16384` | context window per request (prompt + reply) |
| `OLLAMA_TIMEOUT` | `900` | seconds per request |

An attempt whose prompt + reply fill `num_ctx` is logged with `context_full: true` (column `ctx` in `score_format.py`). Structured output (`format`) works for any model Ollama can run; which models can run depends on the server's Ollama version (0.6.8 on the project server).

### Known issues in the templates themselves

Found by running the checker on each template's own example; the templates were not changed.

- `ko/level1_listening.txt`: the example has the option 감사합니다 twice (once correct, once wrong).
- `ko/level4_listening.txt`: the example JSON is invalid (`“...”` quotes around `description`).
- `ja/level1_listening.txt`, `ja/level2_listening.txt`: the rules ask for `BROWSER_TTS:<script>`, the example writes `<script>.mp3`. Both forms are accepted.
- `zhs/`, `zht/`: no JSON example, no `{avoid_list}`, an unfilled `主题：[请指定主题…]` line, and the audio prefix is `BROWSER TTS:` (space) while the generators strip `BROWSER_TTS:`.
- No template uses `{topic}`, so `--topic` does not reach the model.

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
│   └── level_generators/       # level1..level4 generators + template_request.py (template check, format mode)
│
├── validator/                  # The validator
│   ├── vocab.py                # Word-list code gate, LEVEL_BANDS
│   ├── evaluator.py            # LLM reviewer and the review-gate rules
│   ├── item_checks.py          # Rule checks (v1; v2 with the level hold)
│   ├── level_check.py          # Tokenizer-based level check (validator v2)
│   ├── level_model.py          # Exploratory level model (not adopted)
│   ├── solver.py               # Blind solver
│   ├── format_check.py         # Reply vs template: parse / structure / contract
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
│   ├── template_contract.py    # Output contract + JSON schema read from each template
│   ├── voice_config.py         # TTS voices per language
│   └── prompts/                # Generator prompts: en, ja, ko, zhs, zht
│
├── schemas/items_schemas.py    # Pydantic models: AssessmentItem, ItemBatch
├── utils/                      # audio_helper.py, chinese_converter.py
│
├── archive/                    # Backups of files before the validator revisions (not used by the code)
├── tests/test_validator.py     # Tests of the rule checks, reviewer prompt and level check
├── tools/                      # Experiments, analysis and paper tables: see tools/README.md
│   ├── fetch_vocab.py, build_zh_tocfl.py   # build data/vocab/
│   ├── sweep_bands.py          # does the validator detect the true level? (main experiment)
│   ├── score_format.py         # template format adherence per model (reads format_log.jsonl)
│   └── check_*.py, review_*.py, sweep_validators.py, analyze_items.py, probe_model.py
│
├── data/vocab/                 # Word lists (built locally, not in git) + overrides.csv (in git)
├── docs/pipeline_flow.png      # The pipeline diagram above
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
| `--provider` | string | `ollama`, `openrouter`, `openai`, `groq` | `DEFAULT_LLM_PROVIDER` in `.env` |
| `--model` | string | Generator model (also the reviewer's, unless `--evaluator-model`) | provider model in `.env` |
| `--temperature` | float | Sampling temperature for every call; fix it when comparing models | provider default |
| `--format-mode` | string | `schema`, `schema-strict`, `prompt` or `legacy` (see *Template format*) | `schema` |
| `--retry-feedback` | flag | On a retry, name the template rules the last reply broke | off |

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
      "audioUrl": "audio/en/item_Water.mp3",
      "difficulty": -1.75,
      "discrimination": 0.8,
      "guessing": 0.25,
      "category_id": 3
    }
  ]
}
```

`audioUrl` is `null` for reading items, and for listening items when audio was disabled (`--no-audio`).

### IRT parameters

> damida - 2026-11-06 - changed: the bank now keeps the IRT fields for every question (they used to be dropped).

The generator prompts in `loc/prompts/<lang>/` ask the LLM for IRT fields. `AssessmentItem` now keeps them, so every question in `{lang}_items.json` carries:

| Field | Value |
| --- | --- |
| `difficulty` | As written by the generator, inside the range the template states for the level |
| `discrimination` | As written by the generator, inside the template's range |
| `guessing` | 1 / number of options of this question (0.0 for a question without options). For replies that passed the format check this equals the model's own value |
| `category_id` | From the template (3 = en, 4 = ja, 5 = ko, 1 = zh listening, 2 = zh reading) |

Levels 3 and 4 split one generated item into one question per `questionDetails` entry. The template states `difficulty`, `discrimination` and `category_id` once per item, so each question of that item inherits them; `guessing` is computed per question from its own options. This is an assumption: if the IRT values must differ per sub-question, the templates have to ask for them per sub-question.

---

## Module flow

1. **`main.py`** parses the arguments. With `--validate` it builds `ValidatedGeneratorAgent`, otherwise `GeneratorAgent`.
2. **`loc/prompt_loader.py`** loads the prompt template for the language, level and section.
3. **`agents/level_generators/levelN_generator.py`** calls the LLM through **`template_request.py`** and **`core/llm_client.py`**; the reply is checked against the template (`validator/format_check.py`) and retried if it breaks it. Then the items are built.
4. **Validator (only with `--validate`):** `validator/vocab.py` runs the code gate, `validator/evaluator.py` runs the reviewer, and the review gate decides whether the item is banked, held, or discarded.
5. **Duplicate check:** an exact fingerprint of text, question and options against the bank.
6. **`schemas/items_schemas.py`** enforces the item structure.
7. **`core/tts_engine.py` and `utils/audio_helper.py`** create the `.mp3` for listening items.
8. The bank is saved to `{lang}_items.json`.
