"""Configuración centralizada leída de variables de entorno (12-factor)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "AI Fraud & Spam Classifier"
    # SQLite por defecto para desarrollo; PostgreSQL en Docker / producción.
    database_url: str = "sqlite:///./classifier.db"

    # Clave que los clientes envían en el header X-API-Key. Vacía = sin auth (solo dev).
    api_key: str = ""

    # Motor LLM (opcional). Si no hay ANTHROPIC_API_KEY se usa solo el modelo ML.
    anthropic_api_key: str = ""
    llm_model: str = "claude-opus-5-5"
    llm_timeout_seconds: float = 20.0

    # Si el modelo ML tiene confianza >= a este umbral, no se consulta al LLM (ahorra costo).
    ml_confidence_threshold: float = 0.80

    # Interfaz web de demostración en "/" (endpoints /demo sin API key).
    public_demo: bool = True

    max_text_length: int = 2000
    max_batch_size: int = 50


@lru_cache
def get_settings() -> Settings:
    return Settings()
