# SnowLLM runtime image

Build from the repository root. Select a published SnowLLM version. The example
uses the 0.4.1 stable release and includes ROCm device packages for gfx1103,
gfx1150, gfx1151, gfx1152 and gfx1153 in one Linux x86-64 image.

```sh
docker buildx build --platform linux/amd64 --load --build-arg SNOWLLM_VERSION=0.4.1 -t snowllm:0.4.1 containers/runtime
docker run --rm snowllm:0.4.1 --version
```

In GitHub Actions, run **Build runtime image** and enter the same version.
Select **Push the verified image to GHCR** to publish the version tag and record
its registry digest in the job summary. The build and package checks run on a CPU runner.

## Run the published image

```sh
docker pull ghcr.io/snowllm/snowllm:0.4.1
docker run --rm ghcr.io/snowllm/snowllm:0.4.1 --version
```

See the [installation guide](../../docs/getting-started/installation.md#container) for GPU device access, seccomp configuration and model serving with Docker or Podman.
