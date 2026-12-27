ARG ROCM_IMAGE=rocm

FROM python:3.14-slim-trixie@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e AS rocm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libatomic1 libdrm-amdgpu1 libelf1t64 libgomp1 libnuma1 \
    && ln -s libnuma.so.1 /usr/lib/x86_64-linux-gnu/libnuma.so \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
        'rocm-sdk-core==7.14.0'

FROM ${ROCM_IMAGE} AS runtime

ARG SNOWLLM_VERSION
RUN test -n "${SNOWLLM_VERSION}" \
    && python -m pip install "snowllm==${SNOWLLM_VERSION}" \
    && python -m pip check \
    && python -c "from importlib.util import find_spec; import snowllm.tensor; assert find_spec('torch') is None and find_spec('triton') is None" \
    && snowllm --version

LABEL org.opencontainers.image.source="https://github.com/SnowLLM/SnowLLM" \
      org.opencontainers.image.version="${SNOWLLM_VERSION}"
ENTRYPOINT ["snowllm"]
CMD ["--help"]
