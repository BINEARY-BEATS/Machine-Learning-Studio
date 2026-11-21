# ML Studio Exported Service — $MODEL_NAME

Task: `$TASK` · Target: `$TARGET` · Model ID: `$MODEL_ID`

## Quickstart

```bash
pip install -r requirements.txt
export API_KEY="$API_KEY"
uvicorn app:app --host 127.0.0.1 --port 8000
```

## Endpoints (`curl` examples)

### Health check (no auth required)

```bash
curl http://127.0.0.1:8000/health
```

### Schema

```bash
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/schema
```

### Single prediction with local explanation

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"features": $EXAMPLE_FEATURES, "explain": true}'
```

### Batch prediction (up to 1000 rows)

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"rows": [$EXAMPLE_FEATURES]}'
```
