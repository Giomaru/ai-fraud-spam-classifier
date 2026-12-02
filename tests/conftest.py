import os

# Base de datos aislada en memoria y API key de prueba, antes de importar la app.
os.environ["DATABASE_URL"] = "sqlite:///./test_classifier.db"
os.environ["API_KEY"] = "test-key"
os.environ["ANTHROPIC_API_KEY"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture()
def client():
    Base.metadata.drop_all(engine)
    with TestClient(app) as c:
        c.headers["X-API-Key"] = "test-key"
        yield c


def pytest_sessionfinish(session, exitstatus):
    engine.dispose()
    if os.path.exists("test_classifier.db"):
        os.remove("test_classifier.db")
