FROM --platform=linux/arm64 ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY requirements.txt .
RUN uv pip install --system -r requirements.txt aws-opentelemetry-distro
ENV PYTHONUNBUFFERED=1 DOCKER_CONTAINER=1 CACHE_DIR=/tmp/cache
COPY agent ./agent
COPY data/synthetic/taxonomy_a.json ./taxonomy/taxonomy.json
ENV TAXONOMY_URI=/app/taxonomy/taxonomy.json
EXPOSE 8080
CMD ["opentelemetry-instrument", "python", "-m", "agent.app"]
