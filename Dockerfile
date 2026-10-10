FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU wheels keep inference portable without requiring an NVIDIA runtime.
COPY requirements-torch.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-torch.txt \
    && pip install --no-cache-dir -r requirements.txt \
    && pip check

RUN groupadd --system appuser && useradd --system --gid appuser appuser
COPY --chown=appuser:appuser app ./app
# Training happens separately. The server loads this bundled checkpoint at startup.
COPY --chown=appuser:appuser models/cifar10_cnn.pt ./models/cifar10_cnn.pt
COPY --chown=appuser:appuser models/training_metrics.json ./models/training_metrics.json
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
