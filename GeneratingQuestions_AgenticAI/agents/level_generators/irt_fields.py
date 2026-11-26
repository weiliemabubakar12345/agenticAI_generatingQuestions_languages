# damida - 2026-11-06 - new: IRT fields of one question for the bank (the generators used to drop them)
"""
IRT fields that go into the bank with every question.

The templates give one set of IRT values per generated item. Levels 3 and 4 split one item into one
question per questionDetails entry; each question inherits the item's difficulty, discrimination and
category_id (the template states them once per item). guessing is the chance of a blind guess, so it
is taken from the question itself: 1 / number of options, and 0.0 when the question has no options
(the dictation type). For items that passed validator.format_check this equals the model's own value.
"""


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def irt_fields(item: dict, n_options: int) -> dict:
    category = item.get("category_id")
    return {
        "difficulty": _number(item.get("difficulty")),
        "discrimination": _number(item.get("discrimination")),
        "guessing": round(1.0 / n_options, 4) if n_options else 0.0,
        "category_id": category if isinstance(category, int) and not isinstance(category, bool) else None,
    }
