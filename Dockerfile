# TCGA-BRCA Conformal Survival & Subtype Service Dockerfile
# Production container decoupled from R - loads JSON/CSV artifacts with Python/Numpy/Scikit-Learn

FROM python:3.12-slim AS base

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ARTIFACTS_DIR=/app/artifacts \
    DRIFT_DB_PATH=/tmp/tcga_survival_drift.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY conformal/ /app/conformal/
COPY api/ /app/api/
COPY artifacts/ /app/artifacts/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
