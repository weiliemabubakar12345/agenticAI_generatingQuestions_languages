Here is the updated **`README.md`** accurately matching your exact workspace directory structure, file hierarchy, and module setup from the screenshot (including `level_generators/`, `core/`, `schemas/`, `utils/`, `output/`, and language folders `en`, `ja`, `ko`, `zh`).

---

# Item Generator AI Agent (`README.md`)

```markdown
# 🤖 Adaptive Test Item Generator Agent

An agentic AI item generation pipeline designed for an adaptive multi-language assessment platform supporting Japanese, Korean, English, and Chinese. The system leverages Item Response Theory (IRT) parameters, language-specific prompt templates, and dedicated level generator agents to output structured, psychometrically calibrated test items and audio assets.

---

## 📐 System Architecture


```

┌─────────────────┐      ┌──────────────────────────┐      ┌──────────────────────────┐
│   CLI Command   │ ───► │ Generator Agent &        │ ───► │ Core LLM & TTS Engines   │
│   (main.py)     │      │ Level Generators         │      │ (llm_client / tts_engine)│
└─────────────────┘      └──────────────────────────┘      └──────────────────────────┘
│
▼
┌─────────────────┐      ┌──────────────────────────┐      ┌──────────────────────────┐
│ Audio Files     │ ◄─── │ Output Writer            │ ◄─── │ Pydantic Validation      │
│ (.mp3 in output)│      │ (.json in output/)       │      │ (items_schemas.py)       │
└─────────────────┘      └──────────────────────────┘      └──────────────────────────┘

```

---

## 📂 Project Directory Structure

```text
.
├── .env                        # Environment variables (API keys, path configs)
├── main.py                     # Primary CLI execution entrypoint
│
├── agents/                     # Agent execution module
│   ├── generator_agent.py      # Main coordinator agent
│   ├── __init__.py             
│   └── level_generators/       # Specialized level-based generators
│       ├── __init__.py
│       ├── level1_generator.py
│       ├── level2_generator.py
│       ├── level3_generator.py
│       └── level4_generator.py
│
├── core/                       # Core service engines
│   ├── config.py               # System & IRT configuration settings
│   ├── llm_client.py           # LLM API wrapper & prompt executor
│   └── tts_engine.py           # Text-to-speech engine for audio generation
│
├── loc/                        # Localization & prompt asset management
│   ├── prompt_loader.py        # Utility to load text prompts dynamically
│   ├── voice_config.py         # TTS voice parameters per language/level
│   └── prompts/                # Language prompt template directories
│       ├── en/                 # English prompt templates
│       ├── ja/                 # Japanese prompt templates
│       ├── ko/                 # Korean prompt templates
│       └── zh/                 # Chinese prompt templates
│
├── output/                     # Generated data & audio output directory
│   ├── batch_ja.json           # Batch evaluation JSON output
│   ├── ja_items.json           # Output items collection
│   └── audio/                  # Generated TTS audio assets (.mp3)
│       └── ja/
│           ├── item_おねがいします.mp3
│           └── item_こんにちは.mp3
│
├── schemas/                    # Data models & validation
│   └── items_schemas.py        # Pydantic JSON schemas for testlets & IRT parameters
│
└── utils/                      # Auxiliary utilities
    └── audio_helper.py         # Audio post-processing & file management helpers

```

---

## 🛠️ CLI Operations & Command Usage

### Basic Command Syntax

```bash
python3 main.py --lang <ja|ko|en|zh> --level <1|2|3|4> [--section <listening|reading>] [--topic "<topic_name>"] [--count <number>]

```

### Supported Arguments & Options

| Flag | Type | Description | Example / Default |
| --- | --- | --- | --- |
| `--lang` | `string` | Target language (`ja`, `ko`, `en`, `zh`). | `ja` |
| `--level` / `--level1` | `int` / `flag` | Targeted proficiency level (`1`, `2`, `3`, or `4`). | `1` |
| `--section` | `string` | Assessment section (`listening` or `reading`). | `listening` |
| `--topic` | `string` | Focus topic or domain context for stimulus. | `"Greetings"` |
| `--count` | `int` | Total number of items/testlets to generate. | `5` |

---

## 💡 Practical Examples

### 1. Generating Level 1 Japanese Greeting Testlets with TTS Audio

```bash
python3 main.py --lang ja --level 1 --topic "Greetings" --count 5

```

*Outputs JSON data to `output/ja_items.json` and generated audio clips to `output/audio/ja/`.*

### 2. Generating Level 4 Advanced Korean Reading Testlets

```bash
python3 main.py --lang ko --level 4 --section reading --topic "Academic Debates" --count 3

```

### 3. Generating Level 2 Listening Items

```bash
python3 main.py --lang ja --level 2 --section listening --count 2

```

---

## 📊 Psychometric & IRT Calibration Rules

| Level | Target Proficiency | Category ID | Difficulty ($b$) Range | Discrimination ($a$) | Guessing ($c$) |
| --- | --- | --- | --- | --- | --- |
| **Level 1** | Novice / Basic | `4` (JA) / `5` (KO) | `-2.0` to `-1.0` | `0.7` – `1.2` | `0.25` |
| **Level 2** | Elementary | `4` (JA) / `5` (KO) | `-1.0` to `0.0` | `0.8` – `1.3` | `0.25` |
| **Level 3** | Intermediate | `4` (JA) / `5` (KO) | `0.0` to `1.0` | `1.0` – `1.8` | `0.25` |
| **Level 4** | Advanced / Native-Mastery | `4` (JA) / `5` (KO) | `1.0` to `2.5` | `1.2` – `2.0` | `0.25` |

---

## 📄 Output JSON Schema Contract

Outputs generated into `output/*.json` are validated against `schemas/items_schemas.py`:

```json
[
  {
    "description": "音声を聞いて、後の質問に答えなさい。",
    "picUrl": null,
    "audioUrl": "BROWSER_TTS:こんにちは",
    "subTotal": 1,
    "level": 1,
    "difficulty": -1.5,
    "discrimination": 0.8,
    "guessing": 0.25,
    "category_id": 4,
    "questionDetails": [
      {
        "sequence": 1,
        "description": "聞こえた言葉として正しいものを選びなさい。",
        "picUrl": null,
        "audioUrl": null,
        "choices": [
          { "description": "こんにちは", "isAnswer": 1, "picUrl": null },
          { "description": "こんちにわ", "isAnswer": 0, "picUrl": null },
          { "description": "こんちには", "isAnswer": 0, "picUrl": null },
          { "description": "こんばんは", "isAnswer": 0, "picUrl": null }
        ]
      }
    ]
  }
]

```

---

## ⚙️ Module Execution Flow

1. **CLI Parsing (`main.py`):** Receives language, level, section, topic, and count flags.
2. **Prompt Resolution (`loc/prompt_loader.py`):** Dynamically loads prompt templates from `loc/prompts/{lang}/`.
3. **Agent Delegation (`agents/generator_agent.py`):** Delegates execution to the specific level generator (`agents/level_generators/levelN_generator.py`).
4. **LLM Execution (`core/llm_client.py`):** Requests JSON items matching IRT parameter constraints defined in `core/config.py`.
5. **Schema Validation (`schemas/items_schemas.py`):** Validates raw JSON output structure, subTotal counts, and choice options.
6. **TTS Audio Synthesizer (`core/tts_engine.py` & `utils/audio_helper.py`):** Converts `BROWSER_TTS:` texts into `.mp3` files stored in `output/audio/{lang}/`.

```

```
