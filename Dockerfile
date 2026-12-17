FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/models
WORKDIR /app
COPY backend/requirements.txt backend/requirements-local.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-local.txt
COPY backend/app ./app
COPY backend/scripts ./scripts
COPY backend/data/docs ./data/docs
COPY backend/evals ./evals
COPY --from=frontend /frontend/dist ./static
RUN mkdir -p /app/storage /app/models
EXPOSE 8000
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
