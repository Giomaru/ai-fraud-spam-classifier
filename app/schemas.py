from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import get_settings

_s = get_settings()

Label = Literal["fraude", "spam", "legitimo"]
Engine = Literal["ml", "llm", "ml-fallback"]


class ClassifyRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=_s.max_text_length,
        examples=["Tu cuenta BCP fue bloqueada, ingresa a bcp-seguro.net"],
    )


class BatchRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=_s.max_batch_size)


class ClassifyResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    label: Label
    confidence: float
    engine: Engine
    reasons: list[str]
    latency_ms: float


class HistoryItem(ClassifyResponse):
    text: str
    created_at: datetime


class Stats(BaseModel):
    total: int
    by_label: dict[str, int]
    by_engine: dict[str, int]
    avg_latency_ms: float
