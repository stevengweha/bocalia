FROM ghcr.io/astral-sh/uv:0.8.15 AS uv-bin

FROM python:3.10-slim AS converter

WORKDIR /conversion

COPY --from=uv-bin /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-convert.txt .
RUN uv pip install --system --no-cache \
    --index-strategy unsafe-best-match \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    -r requirements-convert.txt

COPY models ./models
COPY convert_models.py .
RUN python convert_models.py --output-dir /converted

FROM python:3.10-slim AS runtime-deps

COPY --from=uv-bin /uv /uvx /bin/
COPY requirements.txt .
RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-cache -r requirements.txt

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=runtime-deps /opt/venv /opt/venv
COPY app.py .
COPY --from=converter /converted/cloud_model.onnx ./models/cloud_model.onnx
COPY --from=converter /converted/digit_model.onnx ./models/digit_model.onnx
COPY templates ./templates
COPY static ./static

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
