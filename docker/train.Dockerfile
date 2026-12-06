# Image huấn luyện LoRA (GPU). Torch wheel trên PyPI đã kèm CUDA runtime 12.8.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HOME=/cache/huggingface \
    PYTHONPATH=/workspace/src

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* \
    && pip install uv

WORKDIR /workspace
# Cài thư viện trước (layer được cache), mã nguồn copy sau -> đổi code không phải tải lại torch.
COPY pyproject.toml README.md ./
RUN uv pip install --system -r pyproject.toml --extra train
COPY src ./src

# Với docker compose, mã nguồn được mount đè vào /workspace; với Kubernetes Job, dùng src trong image.
CMD ["python", "-m", "vitoxic.train_lora"]
