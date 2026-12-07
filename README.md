# ml-service

Inferencia del clasificador de intención de ShopLab Helpdesk (FastAPI, Python 3.12). Sirve la versión de
`intent-classifier` que MLflow señala como `champion`. **No guarda nada**: ni mensajes ni resultados. Decisión y límites
en `shoplab-helpdesk`, `docs/adr/0039-servicio-de-inferencia-de-intencion.md`.

## API

| Ruta | Qué hace |
|---|---|
| `POST /v1/intent` | Clasifica de 1 a 32 mensajes. Devuelve la versión del modelo y, por mensaje y en orden, la intención y las cinco probabilidades. |
| `POST /admin/reload` | Carga el `champion` actual sin reiniciar. Requiere `Authorization: Bearer <token>`. |
| `GET /health/live` | El proceso está vivo. |
| `GET /health/ready` | `200` con la versión cargada, o `503` con el motivo. |
| `GET /metrics` | Métricas Prometheus. |

Contrato completo en [`openapi.json`](openapi.json) (y en `shoplab-contracts`, `openapi/ml/v1`). Tras cambiar la API:
`uv run python -m app.openapi_export`.

```bash
curl -X POST http://localhost:8086/v1/intent -H 'Content-Type: application/json' \
  -d '{"messages":[{"text":"onde esta meu pedido?","language":"pt"}]}'
```

Intenciones: `politica`, `producto`, `pedido`, `escalado`, `charla`. `language` es opcional (`es` o `pt`): se valida, no se
detecta, y no cambia el resultado. El servicio no aplica umbrales.

En PowerShell o `cmd`, envía el cuerpo desde un archivo UTF-8: `curl.exe -d @cuerpo.json`.

### Errores

`{code, message, detail?}`. El detalle nunca repite lo que se envió.

| Código | HTTP | Cuándo |
|---|---|---|
| `SLHD_ML_00001` | 422 | Petición inválida (indica posición y campo; un mensaje malo rechaza el lote) |
| `SLHD_ML_00002` | 413 | Cuerpo de más de 1 MiB |
| `SLHD_ML_00003` | 401 | Credencial de administración ausente o errónea |
| `SLHD_ML_00004` | 403 | Recarga desactivada (no hay token configurado) |
| `SLHD_ML_00005` | 503 | Todavía no hay modelo cargado (con `Retry-After`) |
| `SLHD_ML_00006` | 502 | La recarga falló; sigue el modelo anterior |
| `SLHD_ML_00007` | 500 | Fallo inesperado |

Motivos de `ready` y de `00006`: `LOADING`, `REGISTRY_UNAVAILABLE`, `NO_CHAMPION`, `INCOMPATIBLE_MODEL`.

## Levantarlo en local

Con este repositorio clonado junto a `shoplab-helpdesk`, desde `shoplab-helpdesk`:

```bash
make ml-service                                     # MLflow + ml-service en http://localhost:8086
cd ml && uv run python -m intent train && uv run python -m intent promote   # la primera vez: obtener un champion
curl http://localhost:8086/health/ready
```

Sin `champion` el servicio queda vivo pero no listo y reintenta solo (2, 4, 8… hasta 60 s).

### Cambiar de versión y volver atrás

`promote` (o la interfaz de MLflow, en <http://localhost:5001>) mueve `champion`; el servicio no se entera hasta que se le
pide:

```bash
curl -X POST http://localhost:8086/admin/reload -H 'Authorization: Bearer change-me-local-only'
# {"previousVersion":"1","currentVersion":"2","changed":true}
```

Para volver atrás, apunta `champion` a la versión anterior y recarga. `change-me-local-only` es el marcador **solo local**
del compose.

## Configuración

| Variable | Defecto | Significado |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5001` | Registro de modelos |
| `ML_SERVICE_MODEL_NAME` | `intent-classifier` | Modelo registrado |
| `ML_SERVICE_MODEL_ALIAS` | `champion` | Alias que se sirve |
| `ML_SERVICE_ADMIN_TOKEN` | vacío (recarga desactivada) | Credencial de `/admin/reload` |
| `ML_SERVICE_MAX_TEXT_LENGTH` | `4000` | Caracteres por mensaje |
| `ML_SERVICE_MAX_BATCH_SIZE` | `32` | Mensajes por petición |
| `ML_SERVICE_MAX_BODY_BYTES` | `1048576` | Tamaño del cuerpo |
| `ML_SERVICE_LOAD_RETRY_MAX_SECONDS` | `60` | Espera máxima entre reintentos de la primera carga |

## Métricas y registros

| Métrica | Etiquetas |
|---|---|
| `ml_intent_request_duration_seconds` (histograma) | `outcome` (`ok`, `rejected`, `failed`) |
| `ml_intent_predictions_total` | `intent`, `model_version` |
| `ml_intent_confidence` (histograma; la media es `_sum / _count`) | `intent`, `model_version` |
| `ml_service_errors_total` | `code` |
| `ml_model_info` | `model_version` (1 en la activa) |
| `ml_model_loads_total` | `trigger` (`startup`, `reload`), `outcome` |

Registros en JSON con `requestId` (cabecera `X-Request-Id`) y `traceId` (`traceparent`). Nunca contienen el texto de los
mensajes ni el token.

## Reglas del modelo

El modelo trae su propio código (`intent`, `intent_dataset`) y su enmascarado. Antes de activarlo se comprueban la firma
(`text` → `intent` y `proba_*`), el enmascarado y una clasificación de ejemplo. **Cargar un modelo ejecuta código**:
apunta solo a un registro propio. Las versiones de `scikit-learn`, `numpy`, `pandas`, `joblib` y `mlflow-skinny` de
`pyproject.toml` deben coincidir con las de `ml/` en `shoplab-helpdesk`.

El servicio corre con **un solo proceso**: con varios, la recarga cambiaría el modelo de uno solo.

## Pruebas

```bash
uv sync --frozen
uv run ruff check . && uv run ruff format --check .
uv run pytest        # sin servidor MLflow ni red; cobertura mínima 80 %
```

### Prueba de carga

```bash
uv run python loadtest/load_test.py --url http://localhost:8086
```

1000 peticiones de un mensaje, 10 concurrentes. Sale con código 1 si el p95 llega a 50 ms o falla alguna. Los números
dependen del equipo: anota cuál.
