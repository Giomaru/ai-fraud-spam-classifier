"""API REST: clasificación de mensajes en fraude / spam / legítimo."""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import Classification, get_db, init_db
from app.llm_classifier import LLMClassifier
from app.ml_classifier import MLClassifier
from app.schemas import BatchRequest, ClassifyRequest, ClassifyResponse, HistoryItem, Stats
from app.service import ClassifierService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    llm = LLMClassifier(settings) if settings.anthropic_api_key else None
    app.state.service = ClassifierService(settings, MLClassifier(), llm)
    logging.getLogger(__name__).info("Motores activos: ml%s", " + llm" if llm else "")
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Clasificador híbrido (scikit-learn + Claude) de mensajes SMS/WhatsApp/correo "
    "en **fraude**, **spam** o **legítimo**.",
    lifespan=lifespan,
)


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    # Comparación en tiempo constante para evitar ataques de temporización.
    if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "API key inválida o ausente")


def get_service(request: Request) -> ClassifierService:
    return request.app.state.service


DB = Annotated[Session, Depends(get_db)]
Service = Annotated[ClassifierService, Depends(get_service)]
protected = [Depends(require_api_key)]


def to_response(c: Classification) -> dict:
    return {
        "id": c.id,
        "label": c.label,
        "confidence": c.confidence,
        "engine": c.engine,
        "reasons": [r for r in c.reasons.split("|") if r],
        "latency_ms": c.latency_ms,
    }


@app.get("/health", tags=["ops"])
def health(request: Request) -> dict:
    return {"status": "ok", "llm_enabled": request.app.state.service.llm is not None}


@app.post("/v1/classify", response_model=ClassifyResponse, dependencies=protected, tags=["clasificación"])
def classify(body: ClassifyRequest, db: DB, service: Service):
    return to_response(service.classify(db, body.text))


@app.post("/v1/classify/batch", response_model=list[ClassifyResponse], dependencies=protected, tags=["clasificación"])
def classify_batch(body: BatchRequest, db: DB, service: Service):
    for t in body.texts:
        if not t.strip() or len(t) > settings.max_text_length:
            raise HTTPException(422, f"Cada texto debe tener entre 1 y {settings.max_text_length} caracteres")
    return [to_response(service.classify(db, t)) for t in body.texts]


def query_history(db: Session, label: str | None, limit: int, offset: int) -> list[dict]:
    q = select(Classification).order_by(Classification.id.desc()).limit(limit).offset(offset)
    if label:
        q = q.where(Classification.label == label)
    return [{**to_response(c), "text": c.text, "created_at": c.created_at} for c in db.scalars(q)]


def query_stats(db: Session) -> Stats:
    total = db.scalar(select(func.count(Classification.id))) or 0
    by_label = dict(db.execute(select(Classification.label, func.count()).group_by(Classification.label)).all())
    by_engine = dict(db.execute(select(Classification.engine, func.count()).group_by(Classification.engine)).all())
    avg = db.scalar(select(func.avg(Classification.latency_ms))) or 0.0
    return Stats(total=total, by_label=by_label, by_engine=by_engine, avg_latency_ms=round(float(avg), 2))


LabelFilter = Annotated[str | None, Query(pattern="^(fraude|spam|legitimo)$")]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]


@app.get("/v1/classifications", response_model=list[HistoryItem], dependencies=protected, tags=["historial"])
def history(db: DB, label: LabelFilter = None, limit: Limit = 20, offset: Offset = 0):
    return query_history(db, label, limit, offset)


@app.get("/v1/stats", response_model=Stats, dependencies=protected, tags=["historial"])
def stats(db: DB):
    return query_stats(db)


# --- Demo web --------------------------------------------------------------
# La interfaz web usa estos endpoints sin API key. Solo clasifican un mensaje a la vez
# y se pueden desactivar con PUBLIC_DEMO=false; la API /v1 sigue protegida.

STATIC_DIR = Path(__file__).parent / "static"
demo = APIRouter(prefix="/demo", tags=["demo web"])


@demo.post("/classify", response_model=ClassifyResponse)
def demo_classify(body: ClassifyRequest, db: DB, service: Service):
    return to_response(service.classify(db, body.text))


@demo.get("/classifications", response_model=list[HistoryItem])
def demo_history(db: DB, limit: Annotated[int, Query(ge=1, le=20)] = 8):
    return query_history(db, None, limit, 0)


@demo.get("/stats", response_model=Stats)
def demo_stats(db: DB):
    return query_stats(db)


if settings.public_demo:
    app.include_router(demo)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")
