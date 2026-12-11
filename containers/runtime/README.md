# SnowLLM runtime image

Build from the repository root. Select a published SnowLLM version. The example
uses the 0.4.6 stable release and includes ROCm device packages for gfx1103,
gfx1150, gfx1151, gfx1152 and gfx1153 in one Linux x86-64 image.

```sh
docker buildx build --platform linux/amd64 --load --build-arg SNOWLLM_VERSION=0.4.6 -t snowllm:0.4.6 containers/runtime
docker run --rm snowllm:0.4.6 --version
```

After a stable or development release reaches PyPI, the Release workflow builds
and checks the Linux image, then pushes the matching version tag to GHCR.
To build an already published version, run **Build runtime image** manually.
Enable **Push the verified image to GHCR** to publish that build.

The `pytorch` stage contains the pinned Python base, ROCm PyTorch, torchvision
and all five GPU target packages. CI publishes it as
`ghcr.io/snowllm/snowllm:pytorch-base` with its build cache. Each SnowLLM
version adds its own application layer. Updating the Python image digest or
the PyTorch installation rebuilds the affected base layers.

## Run the published image

```sh
docker pull ghcr.io/snowllm/snowllm:0.4.2
docker run --rm -p 127.0.0.1:8000:8000 -p 127.0.0.1:8001:8001 -v "$HOME/models:/root/models" -v "$HOME/.config/snowllm:/root/.config/snowllm" ghcr.io/snowllm/snowllm:0.4.2 webui --host 0.0.0.0 --admin-host 0.0.0.0
```

See the [installation guide](../../docs/getting-started/installation.md#container) for Docker Web UI startup options.
