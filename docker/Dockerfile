# Everything x5splat needs except the NVIDIA driver and the network weights.
# Build it yourself (docker/README.md). Do not upload the image: NVIDIA's terms do not allow passing on its compiler.
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg git g++ python3.12 python3.12-dev \
 && curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/3bf863cc.pub | gpg --dearmor -o /usr/share/keyrings/cuda.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /" > /etc/apt/sources.list.d/cuda.list \
 && apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-12-8 cuda-cudart-dev-12-8 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /opt/x5splat
# The packages come first, so that a change of the program does not load them again. Slow servers get more time.
ENV UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=10
COPY pyproject.toml .
RUN uv venv --python /usr/bin/python3.12 /opt/venv && VIRTUAL_ENV=/opt/venv uv pip install --no-cache -r pyproject.toml
COPY . .
# The headers of the optical flow (BSD licence) are fetched here, so that a first run needs the network only for the weights.
RUN VIRTUAL_ENV=/opt/venv uv pip install --no-cache -e . \
 && X5SPLAT_CACHE=/opt/headers /opt/venv/bin/python -c "from x5splat import build; build.flow_headers(download=True)" && rm -rf /opt/headers/optical-flow-headers/.git

# /cache is a folder of the user: weights, and the parts that are built for the user's own card at the first start.
ENV PATH=/opt/venv/bin:/usr/local/cuda-12.8/bin:$PATH CUDA_HOME=/usr/local/cuda-12.8 HOME=/cache USER=x5splat HF_HOME=/cache/huggingface X5SPLAT_CACHE=/cache/x5splat \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility,video PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /data
ENTRYPOINT ["/opt/x5splat/docker/start.sh"]
CMD ["x5splat", "--help"]
