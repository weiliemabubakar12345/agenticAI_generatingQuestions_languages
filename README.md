# Adaptive Test Item Generator Agent

A language-assessment item generator for English, Japanese, Korean, Simplified Chinese, and Traditional Chinese. The system uses language- and level-specific templates to generate reading and listening questions, checks their output format, and optionally validates their content before adding them to an item bank.

The project supports four target levels, configurable language models, vocabulary checks, independent solving, review queues, and text-to-speech audio. It also includes evaluation tools and the released data used in the accompanying paper.

## Pipeline

![Item-generation pipeline from the paper](GeneratingQuestions_AgenticAI/docs/pipeline_flow.png)

Solid lines show the pipeline used in the study. Dashed grey lines show how written items were sampled for the two native-speaker surveys. Dashed orange lines show the planned human review workflow. Audio synthesis is implemented and was disabled in the experiments.

With validation enabled, an item passes through these stages:

1. **Request and generation.** Select a language, target level, section, and number of items. The generator fills the appropriate template. In the checked format modes, invalid replies are retried up to three attempts.
2. **Rule checks.** Detect structural and language faults, such as placeholders, incomplete passages, missing blanks, inconsistent names, or invalid options. Depending on the fault, reject the item or hold it for review.
3. **Vocabulary code gate.** Look up words and readings in the configured level lists. Give the reviewer vocabulary facts independently of its own judgment.
4. **LLM reviewer.** Check the stimulus, question, options, language, and target level. The default prompt hides the answer key and asks the reviewer to solve the item; code compares its answer with the key.
5. **Additional validation.** Run the blind solver, and, when selected, revised level checks, a blind level guess, or a language judge.
6. **Review gate.** Hold uncertain items in `review_queue.json`. Rejected items are counted and excluded from the bank.
7. **Duplicate check and audio.** Skip items whose text, question, and options match an existing fingerprint. Synthesize audio for listening items when audio is enabled; reading items need no audio.
8. **Item bank.** Save items that pass. When audio is enabled, listening items whose audio generation fails are held for review.

Without `--validate`, generation still uses the template-format checks, item schema, duplicate filtering, and optional audio, but skips content validation.

## Quick start

Use Python 3.9 or later. Run the CLI from `GeneratingQuestions_AgenticAI/` so the commands below resolve correctly.

```bash
git clone https://github.com/weiliemabubakar12345/agenticAI_generatingQuestions_languages.git
cd agenticAI_generatingQuestions_languages/GeneratingQuestions_AgenticAI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Check the pipeline without external services

```bash
python main.py --validate --dry-run --provider ollama \
  --lang en --level 1 --count 4 --no-audio \
  --output-dir output/dry_run
```

This uses stub generation and review, disables audio and the external solver, and requires no API key or running model server. It checks orchestration and output writing rather than model quality. Language rules are disabled for the stub content.

### Configure a model provider

Create a local `.env` in `GeneratingQuestions_AgenticAI/`. For an Ollama installation with a model already available:

```dotenv
DEFAULT_LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_MODEL=qwen2.5:7b
OLLAMA_NUM_CTX=16384
OLLAMA_TIMEOUT=900
```

For a hosted provider, select `openrouter`, `openai`, or `groq` and set the corresponding credential: `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY` (`GROQ_TOKEN` is also accepted). Default models can be configured with `OPENROUTER_MODEL`, `OPENAI_MODEL`, or `GROQ_MODEL`. CLI options `--provider` and `--model` select the generator for an individual run.

Keep `.env` local; it is ignored by Git.

### Generate questions

```bash
# Generate reading questions without content validation or audio.
python main.py --provider ollama --model qwen2.5:7b \
  --lang en --level 2 --section reading --count 5 \
  --no-audio --output-dir output/en_reading

# Add rule checks, vocabulary checks, a reviewer, and a blind solver.
python main.py --validate --provider ollama --model qwen2.5:7b \
  --evaluator-model gemma3:12b \
  --solver-provider ollama --solver-model gemma3:12b \
  --lang en --level 2 --section reading --count 5 \
  --no-audio --output-dir output/en_validated
```

Each model named in these examples must be available on the selected server. Choose reviewer and solver models appropriate for the target language; reusing the generator for review introduces self-assessment bias.

By default, a validated run requires a solver. You can configure it explicitly as above. If `ANTHROPIC_API_KEY` is set and no solver model is supplied, the CLI selects its configured Anthropic default (`claude-haiku-5-5`); install the optional `anthropic` package for that path. To deliberately run validation without a solver, pass `--no-solver`. A run with neither a configured solver nor that flag stops with an error.

Omit `--no-audio` to enable Edge-TTS for listening items. Audio synthesis requires access to the TTS service. Use a fresh output directory when comparing experiments, since existing bank items affect duplicate detection.

## Languages and target levels

The supplied assessment templates and validator support `en`, `ja`, `ko`, `zhs`, and `zht`, the five languages of the paper. Spanish (`es`) was added afterwards: it has templates and validator support (see [Spanish](#spanish) below) but no experimental results. Although the argument parser accepts additional language codes, those do not have supplied templates or validation support.

The project levels describe increasing stimulus complexity:

- **L1:** words and short phrases.
- **L2:** short sentences.
- **L3:** paragraphs.
- **L4:** conversations.

The vocabulary code gate uses the bands defined in `validator/vocab.py`:

- **English:** L1 below A1 as a project target; L2 A1–A2; L3 B1–B2; L4 C1–C2.
- **Spanish:** the same CEFR bands as English. The word list stops at C1, so band 4 holds C1 words only.
- **Japanese:** L1 below N5 as a project target; L2 N5–N4; L3 N3–N2; L4 N1.
- **Korean:** L1 below TOPIK 1 as a project target; L2 TOPIK 1–2; L3 TOPIK 3–4; L4 TOPIK 5–6.
- **Chinese:** L1 TOCFL Novice 1–2; L2 Band A; L3 Band B; L4 Band C. The code gate shares these bands across Simplified and Traditional Chinese and loads a separate word list for each script.

These are project mappings, not calibrated equivalences between proficiency frameworks. The English, Japanese, and Korean lists do not distinguish vocabulary below their lowest listed level: for L1, the gate can flag harder vocabulary but cannot establish a below-scale level. Vocabulary alone also cannot establish an item's grammatical or reading difficulty.

### Spanish

Spanish uses the templates in `loc/prompts/es/` and the same validation stages as the other languages:

- **Word list:** `data/vocab/es.csv` is built from ELELex (CEFRLex project, CENTAL, UCLouvain; CC BY-NC-SA 4.0) with `python tools/fetch_vocab.py es`. A lemma takes the first CEFR level at which it occurs in the source corpus. The list holds lemmas, so the code gate also tries plural and feminine forms; it does not lemmatize verb forms.
- **Rule checks:** passage length is counted in words; the person check knows Spanish titles (Sr., señora, don, ...); Spanish connectives that mean the same are treated as duplicate keys; Spanish blank wording is recognized.
- **Language rules:** á, é, í, ó, ú, ü and ñ are not treated as foreign characters. A new hold, `inverted_punctuation`, flags a question or exclamation that lacks its opening or closing mark (¿ ? ¡ !).
- **Reviewer, solver, and language judge:** these are told the item is Spanish and use the CEFR level labels.

Two checks are not applied to Spanish because they are not calibrated for it: the Level-4 lexical hold of `--validator-v2` (advanced Spanish words are mostly outside the list, so a C1-style passage would be held) and the level model of `--validator-v3`. `validator/level_check.py` can still profile Spanish text; that needs `python -m spacy download es_core_news_sm`.

In the sentence-completion task of the Level 1 and Level 2 reading templates (Spanish and English), the sentence with the blank is the stimulus (`description`) and the question is a fixed instruction. Until 2026-12-17 these templates put the instruction in the stimulus and the blank in the question; the rule checks reject that layout (`blank_missing`) and the blind solver holds it. The English templates used for the paper are kept in `data_release/templates/`.

## Validation options

### Rules, reviewer, and solver

The default reviewer prompt is `item`, implemented in `validator/prompts/evaluate_item.txt`. It hides the key, asks for the reviewer's own answer, and checks stimulus completeness, question alignment, answer uniqueness, language, level, and distractors. An accepted verdict whose answer differs from the key becomes a rejection.

The blind solver separately evaluates the answer options without the key. An item passes only when the solver identifies one correct option, that option matches the key, and it reports no major problem. Solver errors or disagreement hold the item when the review gate is enabled.

Useful controls:

- `--evaluator-model NAME`: choose a reviewer model through the selected generator provider.
- `--reviewer-prompt item|item2|legacy`: select the current default, the revised full-template prompt, or the older key-visible prompt.
- `--solver-provider PROVIDER --solver-model NAME`: configure the blind solver. Solver providers include `anthropic` and the generator providers.
- `--solver-v2`: enable revised solver instructions and stimulus-evidence checks.
- `--no-solver`, `--no-item-checks`, or `--no-vocab`: disable the corresponding stage for controlled comparisons.
- `--no-review-gate`: bypass holds for uncertain items. This changes acceptance behavior and should be recorded when reporting a run.

The review gate can hold items because of rule findings, reviewer errors or conflicts with vocabulary facts, solver disagreement, level mismatch, language problems, or failed audio. A word missing from a vocabulary list is recorded as unknown; that absence alone does not hold the item.

### Revised validator and language checks

`--validator-v2` enables revised rules, the `item2` reviewer prompt, and a lexical check for Level 4. The lexical check holds an item when fewer than 20% of its listed words reach the Level-4 band, provided at least three listed words are available. `--blind-level` additionally asks the reviewer to infer the level of L3/L4 items without seeing the claimed level and holds items placed below it.

The lexical checks need optional tokenization packages and an English model:

```bash
python -m pip install spacy fugashi unidic-lite kiwipiepy jieba
python -m spacy download en_core_web_sm
```

Language rules are enabled by default. They check issues such as foreign-language text, unbalanced brackets, Chinese script or word-conversion faults, and misplaced Korean blanks. They also normalize supported formatting, including option labels, Chinese script, and listening speaker labels. Use `--no-language-rules` for comparisons that exclude these additions.

`--language-judge [MODEL]` adds an optional Anthropic language-quality review after the other checks. It requires the `anthropic` package and `ANTHROPIC_API_KEY`; failures and major language issues are held for review.

`--validator-v3` is an exploratory variant using a frozen level model plus blind level prediction. It was not adopted as the paper's revised validator.

For the revised validator configuration reported in the paper, use `--validator-v2 --blind-level --no-language-rules` together with the recorded generator, reviewer, solver, template version, and other experiment settings. These flags alone do not reproduce an entire experiment.

## Template format and generation controls

`loc/template_contract.py` derives each output contract from the template example, field descriptions, and stated constraints. `validator/format_check.py` records checks at three layers:

1. **Parse:** the reply is valid JSON; removal of a Markdown JSON fence is recorded.
2. **Structure:** the shape, required keys, and value types match the template.
3. **Contract:** fixed values, numeric ranges, question counts, option validity, answer flags, and audio fields satisfy the applicable rules.

Select a mode with `--format-mode`:

- `schema` (default): request structured output using the template-derived JSON schema, then check the reply.
- `schema-strict`: also constrain the array lengths stated by the template.
- `prompt`: rely on prompt instructions for the format, then check and retry invalid replies.
- `legacy`: request a JSON object and retain historical behavior; contract violations are logged but do not force regeneration.

Checked modes allow up to three attempts. `--retry-feedback` appends the previous violations to a retry prompt and is off by default. Keep mode, template version, retry feedback, temperature, and validation settings consistent when comparing models. Schema compliance establishes format, not content correctness.

Other CLI controls include `--lang`, `--level`, `--section reading|listening|auto`, `--count`, `--output-dir`, `--no-audio`, and `--temperature`. `--topic` is accepted, but a template must actually use its placeholder for it to affect generation. Run `python main.py --help` for the complete argument list.

Ollama requests use its native `/api/chat` interface so `OLLAMA_NUM_CTX` can be passed explicitly. The defaults are 16,384 context tokens and a 900-second timeout. Check that the context window covers both prompt and reply; `tools/score_format.py` reports recorded context-full events.

Optional Chinese vocabulary hints can be enabled with `GENQ_VOCAB_HINT=zhs,zht` and configured with `GENQ_VOCAB_HINT_N` (default 80 sampled words). They append level-band vocabulary to the generator prompt and are off by default. `GENQ_PROMPTS_OVERRIDE` selects a directory of replacement templates; missing overrides fall back to the normal template directory. Record either setting when comparing runs.

## Output files

Files are written under `--output-dir`:

- `{lang}_items.json`: cumulative item bank, stored as a flat JSON list.
- `batch_{lang}.json`: the current batch with batch metadata and an `items` array.
- `{lang}_all_levels.json`: merged, deduplicated bank and batch items.
- `review_queue.json`: held items and their review reasons, when validation is enabled.
- `validation_log.json`: validation decisions and run statistics, when validation is enabled.
- `format_log.jsonl`: per-attempt format checks, violations, model settings, timing, and usage.
- `{lang}_template_items.json`: replies that passed the template-format check, including ones later filtered by validation or duplicate detection.
- `llm_raw_*`: saved model replies for inspection.
- `token_usage.json`: recorded LLM usage for the run.
- `audio/{lang}/`: synthesized audio when enabled.

For Chinese generation, the CLI also writes a converted bank and batch in the other script. Conversion does not constitute an independent validation of the converted items.

Each assessment item contains an identifier, section, stimulus text, question, options, answer key, and optional audio and explanation fields. The schema also retains `difficulty`, `discrimination`, `guessing`, and `category_id`.

The generator supplies difficulty and discrimination within the template's ranges. Guessing is computed as `1 / number_of_options`, or zero when there are no options. Questions split from one multi-question template item inherit its difficulty, discrimination, and category. These are generated IRT fields, not parameters calibrated from learner responses.

Validated generation saves progress after each round, caps rounds at `max(10, count × 4)`, and stops after three consecutive generator failures. Rejections and holds can therefore leave a run with fewer banked questions than requested.

## Vocabulary resources

Vocabulary files live in `GeneratingQuestions_AgenticAI/data/vocab/`. The gate uses English and Korean Re-RIGHT resources, a Japanese JLPT list, Chinese TOCFL-based resources supplemented with HSK-only entries, and the Spanish ELELex list (`es.csv`). Chinese script-specific files are `zhs.csv` and `zht.csv`; manual corrections are applied through `overrides.csv`. Set `VOCAB_DIR` to use another resource directory.

The default code gate logs a warning and continues without vocabulary facts when its list is unavailable. Optional lexical checks require their supporting resources and tokenizers. Missing words, incomplete coverage, and different source definitions limit the conclusions that can be drawn from list membership.

Rebuild tools include [fetch_vocab.py](GeneratingQuestions_AgenticAI/tools/fetch_vocab.py), [build_zh_list.py](GeneratingQuestions_AgenticAI/tools/build_zh_list.py), and [build_zh_tocfl.py](GeneratingQuestions_AgenticAI/tools/build_zh_tocfl.py). See their source comments and command-line help for provenance and build instructions. The licences of the Re-RIGHT and JLPT source resources have not been verified; check their terms before redistributing those resources.

## Evaluation and reproducibility

The [released data](GeneratingQuestions_AgenticAI/data_release/README.md) documents the five experimental rounds (Rounds 1-4: pipeline paper; Round 5, five newer open generators: generator paper), item-level fields, template snapshots, the anonymised Survey 4 ratings, and corrections to released Chinese items. The [tools guide](GeneratingQuestions_AgenticAI/tools/README.md) covers bank validation, model comparisons, format scoring, language evaluation, statistics, and survey processing.

Example format-summary command, run from the project directory:

```bash
python tools/score_format.py exp/fmt/* --csv exp/fmt/format_scores.csv
```

For a reproducible comparison, record the model and provider, template version or override, format mode, temperature, retry settings, vocabulary resources and hints, reviewer and solver configuration, and enabled validation stages. Keep original replies and validation logs alongside the resulting bank.

The original validator, revised validator, and subsequent language or solver checks are different experimental configurations. Older vocabulary-sweep results also used earlier level mappings and should not be treated as current estimates. Model-based judgments are not human ground truth, and selecting a revision after inspecting a run does not give an independent estimate of that revision's accuracy. Human acceptance, editing, and rejection through an operator interface remain planned.

## Project layout and further documentation

All paths below are relative to `GeneratingQuestions_AgenticAI/`:

- `main.py`: CLI and pipeline assembly.
- `agents/`: generation, validation orchestration, template requests, and level generators.
- `core/`: provider configuration, LLM clients, and speech synthesis.
- `loc/`: template loading, output contracts, voice settings, and generator prompts.
- `validator/`: vocabulary checks, rules, reviewer prompts, solver, and optional level and language checks.
- `schemas/`: assessment-item and batch models.
- `utils/`: audio paths and Chinese conversion helpers.
- `data/vocab/`: vocabulary resources and overrides.
- `data_release/`: released experimental items (Rounds 1-5), anonymised Survey 4 ratings and template snapshots.
- `exp/`: runs and results (`fmt/`, `validate/`, `check/`, `judge/`) and run logs of Rounds 4-5 (`logs/`).
- `tests/`: validator tests and synthetic survey fixtures.
- `tools/`: experiment runners, evaluation scripts, and analysis utilities.
- `docs/`: pipeline images.

Outside the code folder: `paper_draft/` holds the pipeline paper (Rounds 1-4, Surveys 1-3) and `paper_r5/` the generator paper (Round 5, Survey 4).

Use this README for setup and current behavior. The [tools guide](GeneratingQuestions_AgenticAI/tools/README.md) and [data-release guide](GeneratingQuestions_AgenticAI/data_release/README.md) provide more focused documentation.

## Tests

From `GeneratingQuestions_AgenticAI/`, with the project dependencies installed:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The lexical and exploratory level-model tests require the optional tokenization dependencies and English model. They are skipped when those dependencies are unavailable. The suite tests local behavior; live model quality, provider availability, and speech synthesis require separate integration checks.
