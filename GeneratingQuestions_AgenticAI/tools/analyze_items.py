#!/usr/bin/env python3
"""
Hitung metrik kualitas item dari dump mentah LLM.

Tujuan: membandingkan kondisi eksperimen (misal prompt P0 vs P1) dengan angka,
bukan dengan kesan. Skrip ini HANYA MEMBACA file, tidak mengubah apa pun di
pipeline, jadi aman dijalankan kapan saja.

Input  : direktori output sebuah run (berisi file llm_raw_*.json)
Output : ringkasan metrik + daftar item yang gagal, dicetak ke layar

Contoh:
    python tools/analyze_items.py ./exp/p0 --lang ja --level 1
"""

import argparse
import json
import re
from pathlib import Path

# Rentang IRT yang DIINSTRUKSIKAN ke model di dalam prompt level 1 bahasa ja.
# Catatan: README proyek menyebut discrimination 0.7-1.2 untuk level 1,
# sedangkan file prompt-nya menyebut 0.5-1.0. Angka di bawah mengikuti PROMPT,
# karena itulah yang benar-benar dibaca model. Ketidakcocokan spec ini sendiri
# adalah temuan yang layak dilaporkan.
DIFFICULTY_RANGE = {1: (-2.0, -1.0), 2: (-1.0, 0.0), 3: (0.0, 1.0), 4: (1.0, 2.5)}
DISCRIMINATION_RANGE = {1: (0.5, 1.0), 2: (0.8, 1.3), 3: (1.0, 1.8), 4: (1.2, 2.0)}

EXPECTED_CHOICE_COUNT = 4

# Rentang karakter Jepang (hiragana, katakana, kanji)
CJK_PATTERN = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
# Placeholder gaya <TARGET_PHRASE> yang dipakai di template P2
PLACEHOLDER_PATTERN = re.compile(r"<[A-Z_0-9]+>")
# Huruf Latin tidak boleh muncul di teks soal bahasa Jepang level 1
LATIN_PATTERN = re.compile(r"[A-Za-z]")


def collect_template_examples(prompts_dir: Path, lang: str, level: int) -> set:
    """
    Kumpulkan semua nilai contoh dari file prompt, untuk mendeteksi kebocoran contoh.

    Kita ambil semua isi "description" di template (termasuk blok contoh JSON di
    bagian TEMPLATE CONTRACT). Kalau item yang di-generate memakai nilai yang sama,
    berarti model menyalin contoh alih-alih membuat konten baru.
    """
    examples = set()
    for section in ("listening", "reading"):
        path = prompts_dir / lang / f"level{level}_{section}.txt"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        # Ambil semua string setelah "description": "..."
        for match in re.findall(r'"description"\s*:\s*"([^"]+)"', text):
            examples.add(match.strip())
        # audioUrl contoh juga sering berisi naskah ucapan
        for match in re.findall(r'"audioUrl"\s*:\s*"([^"]+)"', text):
            cleaned = match.replace("BROWSER_TTS:", "").strip()
            if cleaned.lower().endswith(".mp3"):
                cleaned = cleaned[:-4].strip()
            if cleaned:
                examples.add(cleaned)
        # Contoh juga muncul di TEKS INSTRUKSI, bukan cuma di blok JSON.
        # Misal: - description: ... signage like "出口", menu item "ラーメン", ...
        # Karena itu setiap string dalam tanda kutip yang memuat karakter CJK
        # ikut dihitung sebagai nilai contoh. Batasan CJK dipakai supaya potongan
        # instruksi berbahasa Inggris tidak ikut terjaring.
        for match in re.findall(r'"([^"\n]{1,40})"', text):
            candidate = match.replace("BROWSER_TTS:", "").strip()
            if candidate and any(
                "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af"
                for ch in candidate
            ):
                examples.add(candidate)
    return examples


def load_raw_items(output_dir: Path, pattern: str = "llm_raw_*.json") -> list:
    """Baca semua file yang cocok pola dan kembalikan daftar (nama_file, item_dict)."""
    found = []
    for path in sorted(output_dir.glob(pattern)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  [!] gagal baca {path.name}: {exc}")
            continue
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict):
                    found.append((path.name, entry))
        elif isinstance(data, dict) and isinstance(data.get("items"), list):
            for entry in data["items"]:
                if isinstance(entry, dict):
                    found.append((path.name, entry))
        elif isinstance(data, dict):
            found.append((path.name, data))
    return found


def get_stimulus_text(item: dict) -> str:
    """Ambil teks stimulus: naskah audio untuk listening, atau description untuk reading."""
    raw_audio = item.get("audioUrl") or ""
    if raw_audio:
        cleaned = str(raw_audio).replace("BROWSER_TTS:", "").strip()
        if cleaned.lower().endswith(".mp3"):
            cleaned = cleaned[:-4].strip()
        if cleaned:
            return cleaned
    return str(item.get("description") or "").strip()


def get_choices(item: dict) -> list:
    """Ambil daftar choices dari questionDetails[0], atau dari item langsung."""
    details = item.get("questionDetails")
    if isinstance(details, list) and details and isinstance(details[0], dict):
        choices = details[0].get("choices")
        if isinstance(choices, list):
            return choices
    choices = item.get("choices")
    return choices if isinstance(choices, list) else []


def evaluate_item(item: dict, level: int, examples: set) -> dict:
    """Jalankan semua pemeriksaan terhadap satu item, kembalikan hasilnya sebagai dict."""
    choices = get_choices(item)
    contents = [str(c.get("description", "")).strip() for c in choices if isinstance(c, dict)]
    answer_flags = [int(c.get("isAnswer", 0) or 0) for c in choices if isinstance(c, dict)]
    stimulus = get_stimulus_text(item)

    difficulty = item.get("difficulty")
    discrimination = item.get("discrimination")
    d_lo, d_hi = DIFFICULTY_RANGE.get(level, (float("-inf"), float("inf")))
    a_lo, a_hi = DISCRIMINATION_RANGE.get(level, (float("-inf"), float("inf")))

    def in_range(value, lo, hi):
        return isinstance(value, (int, float)) and lo <= float(value) <= hi

    # Kebocoran contoh: stimulus ATAU salah satu pilihan sama dengan nilai di template
    leaked_values = [v for v in ([stimulus] + contents) if v and v in examples]

    # Teks yang diperiksa: stimulus + semua pilihan
    all_text = [t for t in ([stimulus] + contents) if t]
    no_placeholder = not any(PLACEHOLDER_PATTERN.search(t) for t in all_text)
    # Teks Jepang yang sehat: mengandung karakter Jepang dan bebas huruf Latin
    text_is_clean = bool(all_text) and all(
        CJK_PATTERN.search(t) and not LATIN_PATTERN.search(t) for t in all_text
    )

    return {
        "no_placeholder": no_placeholder,
        "text_is_clean": text_is_clean,
        "stimulus": stimulus,
        "section": "listening" if item.get("audioUrl") else "reading",
        "choice_count_ok": len(contents) == EXPECTED_CHOICE_COUNT,
        "options_unique": len(set(contents)) == len(contents) and len(contents) > 0,
        "exactly_one_answer": sum(answer_flags) == 1,
        "difficulty_ok": in_range(difficulty, d_lo, d_hi),
        "discrimination_ok": in_range(discrimination, a_lo, a_hi),
        "guessing_ok": item.get("guessing") == 0.25,
        "leaked": bool(leaked_values),
        "leaked_values": leaked_values,
        "contents": contents,
        "difficulty": difficulty,
        "discrimination": discrimination,
    }


def main():
    parser = argparse.ArgumentParser(description="Hitung metrik kualitas item dari dump mentah LLM")
    parser.add_argument("output_dir", help="Direktori output sebuah run (berisi llm_raw_*.json)")
    parser.add_argument("--lang", default="ja", help="Kode bahasa (default: ja)")
    parser.add_argument("--level", type=int, default=1, help="Level (default: 1)")
    parser.add_argument(
        "--glob",
        default="llm_raw_*.json",
        help="Pola nama file yang dibaca (pipeline v2 memakai 'item_*.json')",
    )
    parser.add_argument(
        "--prompts-dir",
        default=None,
        help="Direktori prompt untuk deteksi kebocoran contoh (default: loc/prompts di sebelah skrip ini)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        raise SystemExit(f"Direktori tidak ditemukan: {output_dir}")

    prompts_dir = Path(args.prompts_dir) if args.prompts_dir else Path(__file__).resolve().parent.parent / "loc" / "prompts"
    examples = collect_template_examples(prompts_dir, args.lang, args.level)

    raw_items = load_raw_items(output_dir, args.glob)
    if not raw_items:
        raise SystemExit(f"Tidak ada file cocok pola {args.glob!r} di {output_dir}")

    print(f"\n=== {output_dir} | lang={args.lang} level={args.level} ===")
    print(f"Panggilan LLM terekam : {len(raw_items)}")
    print(f"Nilai contoh di template: {len(examples)} string")

    results = [(name, evaluate_item(item, args.level, examples)) for name, item in raw_items]
    total = len(results)

    checks = [
        ("Jumlah pilihan = 4", "choice_count_ok"),
        ("Pilihan unik (tak ada duplikat)", "options_unique"),
        ("Tepat satu jawaban benar", "exactly_one_answer"),
        ("difficulty dalam rentang", "difficulty_ok"),
        ("discrimination dalam rentang", "discrimination_ok"),
        ("guessing = 0.25", "guessing_ok"),
        ("Tanpa placeholder mentah", "no_placeholder"),
        ("Teks Jepang bersih (tanpa Latin)", "text_is_clean"),
    ]

    print("\n--- Metrik ---")
    for label, key in checks:
        passed = sum(1 for _, r in results if r[key])
        print(f"{label:35s} : {passed}/{total}  ({passed / total * 100:5.1f}%)")

    leaked = sum(1 for _, r in results if r["leaked"])
    print(f"{'Menyalin contoh template':35s} : {leaked}/{total}  ({leaked / total * 100:5.1f}%)  <- makin kecil makin baik")

    fully_valid = sum(
        1 for _, r in results if all(r[key] for _, key in checks)
    )
    print(f"\n{'ITEM VALID PENUH (semua cek lolos)':35s} : {fully_valid}/{total}  ({fully_valid / total * 100:5.1f}%)")

    unique_stimuli = len({r["stimulus"] for _, r in results if r["stimulus"]})
    print(f"{'Stimulus unik (variasi konten)':35s} : {unique_stimuli}/{total}")

    print("\n--- Item bermasalah ---")
    any_problem = False
    for name, r in results:
        problems = [label for label, key in checks if not r[key]]
        if r["leaked"]:
            problems.append(f"menyalin contoh: {r['leaked_values']}")
        if problems:
            any_problem = True
            print(f"\n[{name}] section={r['section']} stimulus='{r['stimulus']}'")
            print(f"  pilihan : {r['contents']}")
            print(f"  IRT     : difficulty={r['difficulty']} discrimination={r['discrimination']}")
            for p in problems:
                print(f"  X {p}")
    if not any_problem:
        print("(tidak ada)")
    print()


if __name__ == "__main__":
    main()
