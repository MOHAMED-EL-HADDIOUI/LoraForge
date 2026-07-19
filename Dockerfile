FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.12 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Set working directory
WORKDIR /app

# Copy pyproject.toml first for better caching
COPY pyproject.toml README.md ./

# Install project dependencies
RUN pip install -e ".[wandb]" || pip install torch transformers peft trl datasets accelerate bitsandbytes evaluate scikit-learn pandas numpy matplotlib seaborn typer pydantic pyyaml sentencepiece protobuf rouge-score nltk bert-score

# Copy the rest of the project
COPY . .

# Install the package in editable mode
RUN pip install -e ".[dev]"

# Create necessary directories
RUN mkdir -p datasets/raw datasets/cleaned datasets/processed outputs reports wandb

# Default entrypoint
ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["--help"]
