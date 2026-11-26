# damida - 2026-11-06 - edit: AssessmentItem keeps the IRT fields (difficulty, discrimination, guessing, category_id)
from typing import List, Optional, Union
from pydantic import BaseModel, Field


class OptionChoice(BaseModel):
    """Represents a single choice option in a multiple-choice question."""

    key: str = Field(..., description="Option identifier, e.g., 'A', 'B', 'C', 'D'")
    content: str = Field(..., description="The option text in the target language")
    phonetic: Optional[str] = Field(
        None, description="Optional phonetic reading (Furigana, Pinyin, etc.)"
    )
    explanation: Optional[str] = Field(
        None, description="Explanation for why this option is correct or incorrect"
    )


class AssessmentItem(BaseModel):
    """Represents a single assessment question or exercise item."""

    id: Union[int, str] = Field(..., description="Unique item identifier within the batch")
    section: str = Field(
        ..., description="Skill section mode: 'listening' or 'reading'"
    )
    text: str = Field(
        ..., description="Primary target language text (passage, sentence, or phrase)"
    )
    phonetic: Optional[str] = Field(
        None,
        description="Phonetic notation for the primary text (Furigana for JA, Pinyin for ZHS, Zhuyin for ZHT, Romaja for KO)",
    )
    translation: Optional[str] = Field(
        None, description="Reference translation (typically in English)"
    )
    question: str = Field(
        ..., description="The actual question prompt presented to the user"
    )
    options: List[OptionChoice] = Field(
        ..., description="List of 4 multiple-choice options"
    )
    correct_answer: str = Field(
        ..., description="The key of the correct choice (e.g., 'A')"
    )
    explanation: Optional[str] = Field(
        None, description="General explanation or grammar point breakdown"
    )
    audioUrl: Optional[str] = Field(
        None, description="Relative file path to the generated TTS MP3 file ending with .mp3"
    )
    # IRT parameters of the question (README "IRT parameters"): kept in the bank for every question.
    difficulty: Optional[float] = Field(
        None, description="IRT difficulty (b), as written by the generator inside the template's range"
    )
    discrimination: Optional[float] = Field(
        None, description="IRT discrimination (a), as written by the generator inside the template's range"
    )
    guessing: Optional[float] = Field(
        None, description="IRT guessing (c): 1 / number of options of this question (0.0 without options)"
    )
    category_id: Optional[int] = Field(
        None, description="Category id from the template (3 = en, 4 = ja, 5 = ko, 1 = zh listening, 2 = zh reading)"
    )


class ItemBatch(BaseModel):
    """Container schema for a batch of generated items returned by agents."""

    lang: str = Field(..., description="Target language code (ja, zhs, zht, en, ko, etc.)")
    level: int = Field(..., description="Proficiency level (1, 2, 3, 4)")
    section: str = Field(..., description="Target section ('listening', 'reading', 'auto')")
    topic: str = Field(..., description="Topic or theme of the generated batch")
    count: int = Field(..., description="Total number of requested items")
    items: List[AssessmentItem] = Field(
        default_factory=list, description="List of generated assessment items"
    )