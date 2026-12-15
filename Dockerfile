# Multi-stage Dockerfile for Hugging Face Spaces (port 7860) & Cloud Deployment

FROM node:22-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY ml/ ./ml/
COPY --from=frontend-build /app/frontend/dist ./frontend_dist

ENV PYTHONPATH=/app/backend
ENV FRONTEND_DIST_DIR=/app/frontend_dist
ENV MODEL_PATH=/app/ml/artifacts/truthcode_forensic_v2.onnx
ENV METRICS_PATH=/app/ml/artifacts/metrics.json
ENV PORT=7860

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
