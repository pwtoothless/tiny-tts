# syntax=docker/dockerfile:1

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    NLTK_DATA=/app/.cache/nltk_data

RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-wyoming.txt pyproject.toml setup.py README.md LICENSE ./
COPY tiny_tts ./tiny_tts
COPY onnx ./onnx


FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS gpu

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/app/.cache/huggingface \
    NLTK_DATA=/app/.cache/nltk_data

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip libsndfile1 \
    && ln -sf /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=base /app /app

RUN pip3 install --no-cache-dir -r requirements-wyoming.txt onnxruntime-gpu \
    && pip3 install --no-cache-dir --no-deps --no-build-isolation . \
    && python3 -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', quiet=True); nltk.download('averaged_perceptron_tagger', quiet=True); nltk.download('cmudict', quiet=True)" \
    && python3 -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('bert-base-uncased')" \
    && python3 -c "from tiny_tts.text.english import normalize_text, grapheme_to_phoneme; grapheme_to_phoneme(normalize_text('Hello world.'))"

ENV HF_HUB_OFFLINE=1

EXPOSE 10200

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python3 -c "import socket; s = socket.create_connection(('127.0.0.1', 10200), timeout=3); s.close()"

ENTRYPOINT ["tiny-tts-wyoming"]


FROM base AS cpu

RUN pip install --no-cache-dir -r requirements-wyoming.txt onnxruntime \
    && pip install --no-cache-dir --no-deps --no-build-isolation . \
    && python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', quiet=True); nltk.download('averaged_perceptron_tagger', quiet=True); nltk.download('cmudict', quiet=True)" \
    && python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('bert-base-uncased')" \
    && python -c "from tiny_tts.text.english import normalize_text, grapheme_to_phoneme; grapheme_to_phoneme(normalize_text('Hello world.'))"

ENV HF_HUB_OFFLINE=1

EXPOSE 10200

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import socket; s = socket.create_connection(('127.0.0.1', 10200), timeout=3); s.close()"

ENTRYPOINT ["tiny-tts-wyoming"]
