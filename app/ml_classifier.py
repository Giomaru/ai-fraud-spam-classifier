"""Motor de clasificación clásico: TF-IDF + Regresión Logística (scikit-learn).

Es rápido, barato y funciona sin internet. Se usa como primera capa y como
respaldo cuando el LLM no está disponible.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "messages.csv"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "classifier.joblib"

LABELS = ("fraude", "spam", "legitimo")

# Señales típicas de fraude: se reportan como "razones" para que el resultado sea explicable.
RISK_PATTERNS: dict[str, str] = {
    r"https?://|\b[\w-]+\.(com|net|info|co|pe)\b": "Contiene un enlace o dominio",
    r"\b(clave|contraseña|cvv|otp|token|código|codigo|pin)\b": "Pide claves o códigos de seguridad",
    r"\b(urgente|hoy|inmediat\w*|bloquead\w*|suspendid\w*|desactivad\w*|anulad\w*)\b": "Crea urgencia o amenaza",
    r"\b(deposit\w*|transfier\w*|yapea\w*|paga\w*|comisión|comision)\b": "Solicita un pago o transferencia",
    r"\b(ganaste|premio|sorteo|bono|duplica)\b": "Promete premios o ganancias",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def risk_reasons(text: str) -> list[str]:
    t = normalize(text)
    return [reason for pattern, reason in RISK_PATTERNS.items() if re.search(pattern, t)]


@dataclass
class Prediction:
    label: str
    confidence: float
    reasons: list[str]


def load_dataset(path: Path = DATA_PATH) -> tuple[list[str], list[str]]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [normalize(r["text"]) for r in rows], [r["label"] for r in rows]


def build_pipeline() -> Pipeline:
    # Palabras + n-gramas de caracteres: robusto a errores ortográficos y variaciones.
    features = FeatureUnion(
        [
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    return Pipeline(
        [("features", features), ("clf", LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"))]
    )


def train(save: bool = True, report: bool = False) -> Pipeline:
    texts, labels = load_dataset()
    if report:
        # Validación cruzada estratificada (5 folds): más estable que un solo split con pocos datos.
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        preds = cross_val_predict(build_pipeline(), texts, labels, cv=cv)
        print(classification_report(labels, preds, zero_division=0))
    model = build_pipeline().fit(texts, labels)
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
    return model


class MLClassifier:
    def __init__(self) -> None:
        self.model: Pipeline = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else train(save=True)

    def predict(self, text: str) -> Prediction:
        probs = self.model.predict_proba([normalize(text)])[0]
        classes = list(self.model.classes_)
        best = max(range(len(classes)), key=lambda i: probs[i])
        return Prediction(label=classes[best], confidence=round(float(probs[best]), 4), reasons=risk_reasons(text))


if __name__ == "__main__":
    train(save=True, report=True)
    print(f"Modelo guardado en {MODEL_PATH}")
