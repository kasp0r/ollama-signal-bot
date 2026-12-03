FROM python:3.11-slim

ARG PIPER_VERSION=2023.11.14-2
ARG VOICE=en_US-lessac-medium
ARG ARCH=amd64

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/piper

# Fetch the prebuilt piper binary (CPU).
RUN curl -fsSL -o /tmp/piper.tar.gz \
      "https://github.com/rhasspy/piper/releases/download/${PIPER_VERSION}/piper_linux_x86_64.tar.gz" \
    && tar -xzf /tmp/piper.tar.gz --strip-components=1 -C /opt/piper \
    && rm /tmp/piper.tar.gz

# Fetch a default voice model + config.
RUN mkdir -p /opt/piper/voices \
    && curl -fsSL -o /opt/piper/voices/${VOICE}.onnx \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/${VOICE}.onnx" \
    && curl -fsSL -o /opt/piper/voices/${VOICE}.onnx.json \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/${VOICE}.onnx.json"

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py .

EXPOSE 8091
CMD ["python", "server.py"]
