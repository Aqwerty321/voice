# PersonaPlex inference server (NVIDIA/personaplex, Moshi-based full-duplex)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Runtime libs: libopus for Opus codec, libsndfile for audio I/O, git to clone
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopus-dev \
    libsndfile1 \
    curl \
    git \
    gcc \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

WORKDIR /personaplex

# Clone NVIDIA/personaplex repo
RUN git clone --depth=1 https://github.com/NVIDIA/personaplex /personaplex

# moshi's setup.py hard-pins torch==2.4.1 which installs +cu121 (no sm_120).
# Work around it: install moshi skipping its deps, then install those deps
# from PyPI, then install torch from the cu130 index last so it wins.
RUN pip install --no-cache-dir /personaplex/moshi/. --no-deps

# moshi runtime deps (everything except torch/torchvision/torchaudio)
RUN pip install --no-cache-dir \
    aiohttp \
    einops \
    huggingface-hub \
    numpy \
    pyyaml \
    safetensors \
    sentencepiece \
    sounddevice \
    sphn \
    tqdm

# Install torch for Blackwell (RTX 50xx, sm_120) — must come LAST so it is
# not overridden by any package above.  cu130 builds support sm_120 natively.
RUN pip install --no-cache-dir \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu130

# accelerate is required for --cpu-offload (comes after torch to keep that layer cached)
RUN pip install --no-cache-dir accelerate

# Expose the aiohttp WebSocket server port (HTTP, no SSL needed inside Docker)
EXPOSE 8998

# --cpu-offload keeps the model weights in CPU RAM and moves only active layers
# to GPU, which prevents OOM when the 3 vLLM services are also loaded.
# Remove --cpu-offload if you have sufficient free VRAM (~14 GB spare).
CMD ["python", "-m", "moshi.server", "--port", "8998", "--cpu-offload"]
