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
COPY --chown=appuser:appuser helper_lib ./helper_lib
# Training happens separately. The server loads these bundled checkpoints at startup.
COPY --chown=appuser:appuser models/cifar10_cnn.pt ./models/cifar10_cnn.pt
COPY --chown=appuser:appuser models/training_metrics.json ./models/training_metrics.json
COPY --chown=appuser:appuser models/mnist_gan.pt ./models/mnist_gan.pt
COPY --chown=appuser:appuser models/gan_training_metrics.json ./models/gan_training_metrics.json
COPY --chown=appuser:appuser models/cifar10_diffusion.pt ./models/cifar10_diffusion.pt
COPY --chown=appuser:appuser models/diffusion_training_metrics.json ./models/diffusion_training_metrics.json
COPY --chown=appuser:appuser models/cifar10_ebm.pt ./models/cifar10_ebm.pt
COPY --chown=appuser:appuser models/ebm_training_metrics.json ./models/ebm_training_metrics.json
COPY --chown=appuser:appuser models/ebm_chain_bank.pt ./models/ebm_chain_bank.pt
# Assignment 5: question-answering GPT before (SFT) and after RL post-training, plus its tokenizer.
COPY --chown=appuser:appuser models/qa_tokenizer.json ./models/qa_tokenizer.json
COPY --chown=appuser:appuser models/qa_sft.pt ./models/qa_sft.pt
COPY --chown=appuser:appuser models/qa_rl.pt ./models/qa_rl.pt
COPY --chown=appuser:appuser models/rl_training_metrics.json ./models/rl_training_metrics.json
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
