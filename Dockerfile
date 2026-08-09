FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies (python3.12 comes from the deadsnakes PPA on 22.04)
RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.12 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# Bootstrap pip for 3.12 (apt python3-pip would target the base image's 3.10)
RUN python -m ensurepip --upgrade \
    && python -m pip install --upgrade pip setuptools wheel

# Set working directory
WORKDIR /app

# Copy pyproject.toml first for better caching
COPY pyproject.toml README.md ./

# Copy the rest of the project
COPY . .

# Install dependencies (single editable install)
RUN pip install -e ".[dev]"

# Create necessary directories
RUN mkdir -p datasets/raw datasets/cleaned datasets/processed outputs reports wandb

# Default entrypoint
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["--help"]