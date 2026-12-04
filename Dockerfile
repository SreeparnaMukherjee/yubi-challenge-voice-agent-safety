# Production image for the Voice Agent Safety Auditor (Yubi challenge, Problem 4).
# Base image pinned to an exact patch version; all Python packages pinned in requirements.txt.
FROM python:3.12.7-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml Makefile ./
COPY src ./src
COPY tests ./tests

# Default: the full end-to-end evaluation (sample data is generated deterministically).
CMD ["python", "-m", "voiceaudit", "run", "--out", "/app/out"]
