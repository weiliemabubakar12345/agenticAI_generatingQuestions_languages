# damida - 2026-11-11 - new: item position for result files (item ids written by the model are not unique, e.g. "1")
"""Shared helper for tools/validate_existing.py, tools/judge_items.py and tools/param_table.py.

Items are identified by (run, template folder, position in {lang}_items.json). Older result lines carry no
position; they were written in file order, so the position is rebuilt from that order and checked against the
item id at that position. A mismatch raises, so a wrong join can never pass silently.
"""

import json
from collections import defaultdict
from pathlib import Path


def items_of(run_dir: Path, template: str, lang: str):
    f = Path(run_dir) / template / f"{lang}_items.json"
    if not f.exists():
        return []
    data = json.loads(f.read_text(encoding="utf-8"))
    return data["items"] if isinstance(data, dict) else data


def load_indexed(results: Path, run_dirs):
    """{(run, template, idx): record}. run_dirs = {run name: run folder}."""
    out, seen = {}, defaultdict(int)
    cache = {}
    if not Path(results).exists():
        return out
    for line in Path(results).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        group = (r["run"], r["template"])
        idx = r.get("idx")
        if idx is None:
            idx = seen[group]
        seen[group] = max(seen[group], idx + 1)
        if r["run"] in run_dirs:
            if group not in cache:
                cache[group] = items_of(run_dirs[r["run"]], r["template"], r["template"].split("_")[0])
            items = cache[group]
            if idx >= len(items) or items[idx].get("id") != r["item_id"]:
                raise ValueError(f"{results}: line for {group} position {idx} has id {r['item_id']!r}, "
                                 f"item file has {items[idx].get('id') if idx < len(items) else 'nothing'!r}")
        out[(r["run"], r["template"], idx)] = r
    return out
