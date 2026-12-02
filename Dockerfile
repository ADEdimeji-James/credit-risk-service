# Credit Risk Service: FastAPI + calibrated LightGBM.
#
# The model is NOT in this image (Home Credit licence: no redistribution of anything
# derived from the data). Mount it at run time:
#   docker build -t credit-risk-service .
#   docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" credit-risk-service
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime, which the slim image lacks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, code second: editing code then reuses the cached dependency layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
# --no-deps: every dependency is already installed at the exact locked version.
RUN pip install --no-deps .

# Run as an unprivileged user: a compromised process cannot modify the image or the mount.
RUN useradd --create-home --uid 10001 appuser
USER appuser

ENV MODEL_DIR=/app/models
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "credit_risk.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
