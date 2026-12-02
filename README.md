# Centinela · AI Fraud & Spam Classifier

**Demo en vivo:** https://centinela-lt42.onrender.com · Documentación de la API: [/docs](https://centinela-lt42.onrender.com/docs)

> En el plan gratuito de Render el servicio se duerme tras 15 minutos sin visitas: la primera carga puede tardar unos 30–60 segundos.

![Interfaz web de Centinela](docs/screenshot.png)

Aplicación web + API REST que clasifica mensajes (SMS, WhatsApp, correo) en **fraude**, **spam** o **legítimo**, pensada para el contexto peruano (suplantación de BCP, Yape, SUNAT, Reniec, "familiar en apuros", etc.).

Combina dos motores de IA:

| Motor | Tecnología | Cuándo se usa |
|---|---|---|
| **ML clásico** | scikit-learn (TF-IDF de palabras + n-gramas de caracteres, Regresión Logística) | Siempre. Rápido (~ms), sin costo, funciona offline |
| **LLM** | Claude (Anthropic API) con salida estructurada validada con Pydantic | Solo cuando el modelo ML tiene baja confianza |

Si el LLM no responde, alcanza un límite de uso o se niega, la API devuelve el resultado ML marcado como `ml-fallback`. **El servicio nunca se cae por depender de un tercero.**

## Interfaz web

Al abrir `http://localhost:8000` aparece **Centinela**, una interfaz para probar el detector:

- Pegas un mensaje o eliges un ejemplo (falso Yape, falsa SUNAT, "familiar en apuros", promoción, mensaje normal).
- Ves el veredicto con su color, el porcentaje de confianza, el motor que respondió y las señales detectadas.
- Actividad reciente y distribución de resultados en tiempo real.
- Diseño adaptable a celular, tablet y PC, sin frameworks ni dependencias externas (HTML, CSS y JavaScript).
- Enlaces compartibles: `/?q=texto` analiza el mensaje al abrir la página.

La interfaz usa endpoints `/demo` sin API key (un mensaje a la vez); se desactivan con `PUBLIC_DEMO=false`. La API `/v1` sigue protegida.

## Publicarla

`render.yaml` la despliega en Render (plan gratuito, Docker); así corre la demo en vivo. El contenedor toma el puerto de `PORT` si el hosting lo asigna (en local, 8000). La interfaz usa `/demo`; la API `/v1` queda protegida con una `API_KEY` que Render genera sola. `ANTHROPIC_API_KEY` es opcional.

## Arquitectura

```
                ┌──────────────┐  confianza ≥ 0.80  ┌───────────────┐
 POST /classify │  Modelo ML   │ ─────────────────► │  Respuesta    │
 ─────────────► │ (scikit-learn)│                    │  + razones    │
                └──────┬───────┘                    └───────▲───────┘
                       │ confianza < 0.80                   │
                       ▼                                    │
                ┌──────────────┐   error / refusal          │
                │  LLM Claude  │ ──── ml-fallback ──────────┤
                │ (JSON schema)│ ───────────────────────────┘
                └──────────────┘
                       │
                       ▼
                 PostgreSQL (historial, métricas)
```

## Stack

- **Python 3.12**, **FastAPI**, Pydantic v2, pydantic-settings
- **SQLAlchemy 2.0** con **PostgreSQL** (SQLite para desarrollo y tests)
- **scikit-learn** para el modelo base, **Anthropic SDK** para el LLM
- **Docker** + docker-compose, **GitHub Actions** (lint con ruff, tests, build de imagen)
- **pytest** con el LLM simulado (los tests no gastan tokens ni necesitan clave)

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/` | Interfaz web |
| GET | `/health` | Estado del servicio y si el LLM está activo |
| POST | `/v1/classify` | Clasifica un mensaje |
| POST | `/v1/classify/batch` | Clasifica hasta 50 mensajes |
| GET | `/v1/classifications` | Historial paginado, filtrable por etiqueta |
| GET | `/v1/stats` | Totales por etiqueta y motor, latencia promedio |

Documentación interactiva (Swagger) en `http://localhost:8000/docs`.

Ejemplo:

```bash
curl -X POST http://localhost:8000/v1/classify \
  -H "Content-Type: application/json" -H "X-API-Key: dev-key" \
  -d '{"text": "Yape: recibiste S/ 850. Para liberarlo confirma tu clave en yape-validar.net"}'
```

```json
{
  "id": 1,
  "label": "fraude",
  "confidence": 0.8564,
  "engine": "ml",
  "reasons": ["Contiene un enlace o dominio", "Pide claves o códigos de seguridad"],
  "latency_ms": 11.71
}
```

## Ejecutar

**Con Docker (API + PostgreSQL):**

```bash
docker compose up --build
```

**Local:**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env          # opcional: agrega tu ANTHROPIC_API_KEY
python -m app.ml_classifier     # entrena el modelo y muestra métricas
uvicorn app.main:app --reload
```

**Tests y lint:**

```bash
pytest -q
ruff check .
```

## Resultados del modelo ML

Validación cruzada estratificada de 5 folds sobre el dataset incluido (75 mensajes sintéticos, 25 por clase):

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| fraude | 0.68 | 0.76 | 0.72 |
| legítimo | 0.69 | 0.72 | 0.71 |
| spam | 0.86 | 0.72 | 0.78 |
| **Accuracy** | | | **0.73** |

Con un dataset tan pequeño el modelo ML por sí solo no basta; justamente por eso los casos dudosos se derivan al LLM. El siguiente paso natural es ampliar el dataset con mensajes reales anonimizados.

## Seguridad

- Autenticación por `X-API-Key` con comparación en tiempo constante (`hmac.compare_digest`).
- Validación estricta de entrada (longitud y tamaño de lote) con Pydantic.
- El mensaje se envía al LLM delimitado y el prompt indica tratarlo como dato, no como instrucciones (mitiga *prompt injection*).
- Secretos solo por variables de entorno; `.env` está en `.gitignore`.
- El contenedor corre con un usuario sin privilegios.

## Roadmap

- [ ] Ampliar el dataset y probar modelos de embeddings
- [ ] Rate limiting por API key
- [ ] Migraciones con Alembic
- [ ] Panel web con métricas en tiempo real

## Nota

El dataset es **sintético** y fue escrito para este proyecto; no contiene datos personales reales. Los dominios de ejemplo son ficticios.

---

Desarrollado por **Giomar Ramirez** · [LinkedIn](https://www.linkedin.com/in/giomaru/) · [GitHub](https://github.com/Giomaru)
