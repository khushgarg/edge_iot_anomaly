# Dockerfile for IoT Edge Gateway Simulation
# ============================================
# Emulates a resource-constrained edge gateway
# for testing anomaly detection inference.
#
# Build:
#   docker build -t iot-edge -f docker/Dockerfile .
#
# Run with resource limits (simulating a 512MB gateway with 0.5 CPU):
#   docker run --rm -it --memory=512m --cpus=0.5 \
#     -v %cd%:/work -w /work iot-edge bash
#
# Inside container:
#   pip install -r requirements.txt
#   python src/infer.py --model models/iforest.joblib \
#     --data data/preprocessed/sample_proc.csv --profile

FROM python:3.11-slim

LABEL maintainer="IoT Edge Anomaly Detection Project"
LABEL description="Simulated edge gateway for anomaly detection inference"

# Set working directory
WORKDIR /work

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements first (for Docker layer caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project code
COPY src/ src/
COPY models/ models/
COPY data/ data/

# Default command
CMD ["bash"]
