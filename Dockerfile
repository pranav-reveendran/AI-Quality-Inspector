# AI Quality Inspector Dockerfile
# Multi-stage build for optimized image size

# Stage 1: Base image with dependencies
FROM python:3.10-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Application
FROM base as app

# Copy application code
COPY ai_quality_inspector/ /app/ai_quality_inspector/
COPY README.md /app/

# Create necessary directories
RUN mkdir -p /app/models/checkpoints \
             /app/data/raw \
             /app/data/outputs \
             /app/logs

# Expose ports
# 8000 for FastAPI
# 8050 for Dash dashboard
EXPOSE 8000 8050

# Set Python path
ENV PYTHONPATH=/app

# Default command (can be overridden)
CMD ["python", "-m", "ai_quality_inspector.src.api", "--host", "0.0.0.0", "--port", "8000"]

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"


# Alternative Dockerfile for GPU support
# Uncomment and modify as needed for CUDA support
