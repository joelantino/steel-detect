# Use NVIDIA CUDA base image if possible, or python:3.9-slim
FROM python:3.9-slim

# Install system dependencies for OpenCV and Grounding DINO
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create directories for volumes
RUN mkdir -p test_images dataset

# Expose API port
EXPOSE 8000

# Default command: Run the API
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
