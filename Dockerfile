FROM python:3.11-slim@sha256:b7a9e5f6a93d6d4a31f129bbd4bdee69efccb6ded0fb230d78aafaf37af98377

# Run as a non-root user for defense-in-depth.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py webui.py bot_config.py commands.py constants.py dispatcher.py \
     history.py http_utils.py metrics.py observability.py ollama_client.py \
     signal_transport.py text_utils.py voice.py ./

# Runtime config directory (mounted as a volume), writable by the app user.
RUN mkdir -p /app/data && chown -R appuser:appuser /app/data

ENV PYTHONDONTWRITEBYTECODE=1
USER appuser

CMD ["python", "main.py"]
