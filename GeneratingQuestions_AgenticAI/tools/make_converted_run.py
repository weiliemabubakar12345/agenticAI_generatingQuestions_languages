# damida - 2026-11-11 - new: extra condition "Traditional Chinese by conversion" (generate zhs, convert to zht with OpenCC)
"""
Build a derived run folder in which every zht template is filled with the zhs items of the same model, converted
to Traditional with the repo's own converter (utils/chinese_converter.convert_item_dict, OpenCC s2t). This is the
twin-file design of main.py (lines 291-317), which never worked before the converter fix of 2026-11-11.

    python tools/make_converted_run.py exp/fmt/qwen2.5_7b_schema exp/fmt/qwen2.5_7b_schema_zht_from_zhs

Rule (decided before any converted item was evaluated, same for every model): source = Simplified, because all four
models wrote the requested script in 100% of their zhs items but only 58-88% of their zht items.
The original zht results stay untouched; this folder is reported as a separate condition.

Per template zht_l<k>_<section>/ the folder gets:
  zht_items.json      converted zhs_items.json (the bank items: what the validator and judge read)
  llm_raw_*.json      converted raw replies (for the copy-of-template and BLEU/ROUGE checks)
  format_log.jsonl    copy of the zhs generation log: structure compliance, tokens and time ARE those of the zhs
                      generation (conversion changes no structure and costs no LLM call)
  .done               marker, as in every finished template folder
"""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.chinese_converter import convert_item_dict, converter_zhs_to_zht  # noqa: E402


def main(src: Path, dst: Path) -> int:
    if converter_zhs_to_zht is None:
        sys.exit("OpenCC converter not available; nothing written")
    dst.mkdir(parents=True, exist_ok=True)
    n_items = 0
    for lv in (1, 2, 3, 4):
        for sec in ("reading", "listening"):
            s = src / f"zhs_l{lv}_{sec}"
            d = dst / f"zht_l{lv}_{sec}"
            if not (s / "zhs_items.json").exists():
                continue
            d.mkdir(exist_ok=True)
            data = json.loads((s / "zhs_items.json").read_text(encoding="utf-8"))
            data["items"] = [convert_item_dict(it, target="zht") for it in data["items"]]
            data["lang"] = "zht"
            (d / "zht_items.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            n_items += len(data["items"])
            for raw in sorted(s.glob("llm_raw_*.json")):
                obj = json.loads(raw.read_text(encoding="utf-8"))
                # convert_item_dict accepts one dict only; raw replies are a dict or a list of dicts
                conv = ([convert_item_dict(x, target="zht") if isinstance(x, dict) else x for x in obj]
                        if isinstance(obj, list) else convert_item_dict(obj, target="zht"))
                (d / raw.name).write_text(json.dumps(conv, ensure_ascii=False, indent=2), encoding="utf-8")
            shutil.copy2(s / "format_log.jsonl", d / "format_log.jsonl")
            (d / ".done").write_text(f"derived from {s} by OpenCC s2t\n", encoding="utf-8")
    (dst / "README.txt").write_text(
        f"damida - derived condition: zht = zhs items of {src} converted with OpenCC s2t (tools/make_converted_run.py).\n"
        "Structure compliance, tokens and time are those of the zhs generation. Original zht results: see the source run.\n",
        encoding="utf-8")
    print(f"{dst}: {n_items} converted items")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
