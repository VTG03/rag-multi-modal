FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install UV
RUN pip install uv

WORKDIR /app

# Copy UV configuration
COPY pyproject.toml uv.lock ./

# Install dependencies with UV
RUN uv sync --frozen

# Copy application code
COPY . .

# Create data directory
RUN mkdir -p data/uploads data/faiss_index logs

# Expose port
EXPOSE 8000

# Activate virtual environment and run the application
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
