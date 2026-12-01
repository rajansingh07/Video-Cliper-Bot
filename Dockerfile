# Multi-stage production Dockerfile for Telegram AI Video Clipper
FROM python:3.12-slim-bookworm

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Install FFmpeg, libass, free font packages for subtitles, build tools, and curl for health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-liberation \
    fonts-dejavu-core \
    build-essential \
    python3-dev \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt

# Copy application source code
COPY . .

# Create directory for SQLite and ephemeral video processing
RUN mkdir -p storage/temp && chmod -R 777 storage

# Expose HTTP port for FastAPI and Railway health checks
EXPOSE 8000

# Health check probe for Railway / Docker
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default execution mode: runs unified FastAPI server + background worker & bot
CMD ["python", "main.py", "server"]

