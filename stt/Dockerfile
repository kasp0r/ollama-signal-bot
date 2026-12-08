FROM python:3.11-slim@sha256:b7a9e5f6a93d6d4a31f129bbd4bdee69efccb6ded0fb230d78aafaf37af98377

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10002 sttuser

WORKDIR /app
COPY stt/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Whisper model cache; persist this directory in Compose to avoid re-downloads.
RUN mkdir -p /app/.cache/huggingface && chown -R sttuser:sttuser /app/.cache
ENV XDG_CACHE_HOME=/app/.cache \
    HF_HOME=/app/.cache/huggingface \
    PYTHONDONTWRITEBYTECODE=1

COPY stt/server.py observability.py ./

USER sttuser
EXPOSE 8090
CMD ["python", "server.py"]
