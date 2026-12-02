"""Orquestación híbrida ML + LLM.

1. El modelo ML clasifica siempre (milisegundos, costo cero).
2. Si su confianza es baja y hay LLM configurado, se consulta a Claude.
3. Si el LLM falla o se niega, se devuelve el resultado ML ("ml-fallback").
"""

from __future__ import annotations

import logging
import time

from sqlalchemy.orm import Session

from app.config import Settings
from app.database import Classification
from app.llm_classifier import LLMClassifier, LLMUnavailable
from app.ml_classifier import MLClassifier

logger = logging.getLogger(__name__)


class ClassifierService:
    def __init__(self, settings: Settings, ml: MLClassifier, llm: LLMClassifier | None) -> None:
        self.settings = settings
        self.ml = ml
        self.llm = llm

    def classify(self, db: Session, text: str) -> Classification:
        start = time.perf_counter()
        pred = self.ml.predict(text)
        label, confidence, reasons, engine = pred.label, pred.confidence, pred.reasons, "ml"

        if self.llm is not None and pred.confidence < self.settings.ml_confidence_threshold:
            try:
                result = self.llm.classify(text)
                label, confidence, reasons, engine = result.label, result.confidence, result.reasons, "llm"
            except LLMUnavailable as e:
                logger.warning("LLM no disponible, se usa ML: %s", e)
                engine = "ml-fallback"

        record = Classification(
            text=text,
            label=label,
            confidence=round(confidence, 4),
            engine=engine,
            reasons="|".join(reasons),
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
