FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE = 1 \
    PYTHONUNBUFFERED = 1

WORKDIR /app

RUN useradd --create-home --uid 10001 appuser

COPY pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

USER appuser
EXPOSE 8000

CMD ["uvicorn", "ml_systems.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]