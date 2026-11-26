# damida - 2026-11-24 - new: run v5: the formatting repairs that main.py --validate --language-rules does per batch, applied to a run made
# without --validate (tools/run_format_subset.sh): fill_shared_blanks() per template file, strip_option_labels() per item,
# normalize_speaker_labels() per listening item (A:/B: for the app's audio player).
"""
    ../.venv_lex/bin/python -W ignore -B tools/v5_repair.py exp/fmt/qwen3.8_27b_schema_v5

The original items are kept once as {lang}_items.raw.json next to {lang}_items.json; reruns start from the raw copy, so the repair is idempotent.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from validator.item_checks import fill_shared_blanks, normalize_speaker_labels, strip_option_labels  # noqa: E402


def main(run: Path):
    tot_fill = tot_lab = 0
    for d in sorted(p for p in run.iterdir() if p.is_dir()):
        lang = d.name.split("_")[0]
        f, raw = d / f"{lang}_items.json", d / f"{lang}_items.raw.json"
        if not f.exists():
            continue
        if not raw.exists():
            shutil.copy(f, raw)
        data = json.loads(raw.read_text(encoding="utf-8"))
        items = data["items"] if isinstance(data, dict) else data
        n_fill = fill_shared_blanks(items)
        n_lab = sum(strip_option_labels(it) > 0 for it in items)
        n_spk = sum(normalize_speaker_labels(it, lang) > 0 for it in items) if d.name.endswith("listening") else 0
        f.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tot_fill += n_fill
        tot_lab += n_lab
        if n_fill or n_lab:
            print(f"{d.name}: {len(items)} items, shared blanks filled {n_fill}, option labels stripped {n_lab}, speaker labels normalized {n_spk}")
        elif n_spk:
            print(f"{d.name}: {len(items)} items, speaker labels normalized {n_spk}")
    print(f"total: shared blanks filled {tot_fill}, items with option labels stripped {tot_lab}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
