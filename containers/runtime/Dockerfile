ARG PYTORCH_IMAGE=ghcr.io/snowllm/snowllm:pytorch-base

FROM python:3.14-slim-trixie@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e AS pytorch

RUN apt-get update && apt-get install -y --no-install-recommends \
        libatomic1 libdrm-amdgpu1 libelf1t64 libgomp1 libnuma1 \
    && ln -s libnuma.so.1 /usr/lib/x86_64-linux-gnu/libnuma.so \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
        'torch[device-gfx1103,device-gfx1150,device-gfx1151,device-gfx1152,device-gfx1153]==2.12.0+rocm7.14.0' \
        'torchvision==0.27.0+rocm7.14.0'

FROM ${PYTORCH_IMAGE} AS runtime

ARG SNOWLLM_VERSION
RUN test -n "${SNOWLLM_VERSION}" \
    && python -m pip install "snowllm==${SNOWLLM_VERSION}" \
    && python -m pip check \
    && python -c "import torch, torchvision; assert torch.version.hip" \
    && snowllm --version

LABEL org.opencontainers.image.source="https://github.com/SnowLLM/SnowLLM" \
      org.opencontainers.image.version="${SNOWLLM_VERSION}"
ENTRYPOINT ["snowllm"]
CMD ["--help"]
