"""
Stubs for `python main.py --validate --dry-run`: exercise the whole validated flow (gate, queue,
dedup, persistence) with no LLM and no TTS. Not used in real runs.
"""


class DryReviewer:
    """Stub reviewer. Rejects 'rejectme', fails on 'breakme', accepts the rest."""

    def generate_json(self, prompt, system_prompt=None, **kwargs):
        stim = ""
        for label in ("Stimulus:", "Spoken word:", "Spoken phrase:"):
            if label in prompt:
                stim = prompt.split(label)[1].split("\n")[0].strip()
                break
        if stim == "rejectme":
            return {"verdict": "reject", "reason": "stub reject", "feedback": "stub"}
        if stim == "breakme":
            raise RuntimeError("stub reviewer failure")
        return {"verdict": "accept", "reason": "stub accept", "feedback": ""}


class DryGenerator:
    """Stub level generator: returns one fixed word per call, cycling."""
    WORDS = ["water", "apple", "abandon", "breakme", "rejectme", "table", "water", "window"]

    def __init__(self, lang, level):
        self.i = 0
        self.lang = lang
        self.level = level

    def generate(self, lang, topic, count=1, mode="reading", extra_vars=None, output_dir=None):
        from schemas.items_schemas import AssessmentItem, ItemBatch, OptionChoice
        w = self.WORDS[self.i % len(self.WORDS)]
        self.i += 1
        opts = [OptionChoice(key=k, content=c) for k, c in
                zip("ABCD", [w, w + "e", w[:-1] or w, "x" + w])]
        item = AssessmentItem(id=f"dry_{self.i}", section=mode if mode in ("listening", "reading") else "reading",
                              text=w, question="Choose the best answer.", options=opts, correct_answer="A")
        return ItemBatch(lang=lang, level=self.level, section=mode, topic=topic, count=1, items=[item])
