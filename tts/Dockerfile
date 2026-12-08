FROM python:3.11-slim@sha256:b7a9e5f6a93d6d4a31f129bbd4bdee69efccb6ded0fb230d78aafaf37af98377

ARG PIPER_VERSION=2023.11.14-2
ARG VOICE=en_US-lessac-medium
# Docker BuildKit sets TARGETARCH automatically for the requested platform.
ARG TARGETARCH=amd64

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10003 ttsuser

WORKDIR /opt/piper

# Fetch the prebuilt piper binary for the requested Docker architecture.
RUN set -eu; \
    case "${TARGETARCH}" in \
      amd64) piper_arch="x86_64" ;; \
      arm64) piper_arch="aarch64" ;; \
      *) echo "Unsupported TARGETARCH '${TARGETARCH}' (expected amd64 or arm64)" >&2; exit 1 ;; \
    esac; \
    curl -fsSL -o /tmp/piper.tar.gz \
      "https://github.com/rhasspy/piper/releases/download/${PIPER_VERSION}/piper_linux_${piper_arch}.tar.gz"; \
    tar -xzf /tmp/piper.tar.gz --strip-components=1 -C /opt/piper; \
    rm /tmp/piper.tar.gz

# Fetch a default voice model + config.
RUN mkdir -p /opt/piper/voices \
    && curl -fsSL -o /opt/piper/voices/${VOICE}.onnx \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/${VOICE}.onnx" \
    && curl -fsSL -o /opt/piper/voices/${VOICE}.onnx.json \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/${VOICE}.onnx.json"

WORKDIR /app
COPY tts/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tts/server.py observability.py .

ENV PYTHONDONTWRITEBYTECODE=1
USER ttsuser

EXPOSE 8091
CMD ["python", "server.py"]
