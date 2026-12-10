FROM python:3.11-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 POLYGEN_ARTIFACT_DIR=/data/artifacts
WORKDIR /app
COPY requirements-production.txt .
RUN python -m pip install --no-cache-dir -r requirements-production.txt \
    && groupadd --system polygen \
    && useradd --system --gid polygen polygen \
    && mkdir -p /data/artifacts \
    && chown -R polygen:polygen /data/artifacts
COPY polygen_core.py .
COPY backend backend
COPY export_engine export_engine
COPY generation_engine generation_engine
COPY native_engine native_engine
COPY scripts/evaluate_reconstruction.py scripts/
COPY frontend/src/assets/*Catalog.json frontend/src/assets/
COPY mesh_processing mesh_processing
COPY texture_engine texture_engine
USER polygen
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers", "--no-access-log"]
