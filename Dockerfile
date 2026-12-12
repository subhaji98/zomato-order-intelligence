FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV HF_HOME=/app/.cache/huggingface

WORKDIR /app

COPY requirements-api.txt .

RUN python -m pip install --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements-api.txt

COPY app/ app/
COPY guardrails/ guardrails/

COPY models/eta_model.joblib models/eta_model.joblib
COPY models/cancellation_model.joblib models/cancellation_model.joblib
COPY data/help_center.json data/help_center.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
