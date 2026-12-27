from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=64)
    mode: Literal["documents", "research", "calculator"] = "documents"
    document_ids: list[str] | None = Field(default=None, max_length=200)
    broaden: bool = False
    allow_ollama_fallback: bool = True
    context_id: int | None = Field(default=None, ge=1, le=9223372036854775807)


    @field_validator("message")
    @classmethod
    def non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter a question.")
        return value.strip()


class FallbackChoice(BaseModel, extra="forbid"):
    conversation_id: str = Field(min_length=1, max_length=64)
    offer_id: str = Field(min_length=1, max_length=64)
    action: Literal["use_ollama", "search_again", "cancel"]


class Citation(BaseModel):
    n: int
    chunk_id: str
    document_id: str
    filename: str
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    group_id: str | None = None
    group_label: str | None = None
    position: int
    char_start: int | None = None
    char_end: int | None = None
    text: str
    quotes: list[str]
    retrieved_by: str = ""
    retrieval_reason: str = ""
    page_label: str | None = None        # "Page 3", "Slide 4", "Sheet “Q3”", "Image"
    file_type: str | None = None
    ocr: bool = False                    # text on this page came from OCR
    ocr_confidence: float | None = None
    role: str | None = None              # which compared item / sub-question this evidence supports


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: int
    answer: str
    abstained: bool
    general_knowledge: bool = False
    error: str | None = None
    citations: list[Citation]
    details: dict
    suggestions: list[str]
    question_type: str | None = None
    missing_information: list[str] = Field(default_factory=list)


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class MemorySearch(BaseModel):
    query: str = Field(default="", max_length=500)
    document_ids: list[str] | None = Field(default=None, max_length=200)


class SaveContext(BaseModel):
    saved: bool


class Rating(BaseModel):
    vote: Literal["helpful", "missed", "clear"]
