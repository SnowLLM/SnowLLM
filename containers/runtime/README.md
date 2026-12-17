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

## Reuse the PyTorch base

Local builds and releases use `ghcr.io/snowllm/snowllm:pytorch-base` directly.
It includes Python, ROCm PyTorch, torchvision and all five GPU target packages.
Each release adds the SnowLLM application layer and publishes only the versioned
image. A fresh runner still downloads and unpacks the base layers.

After changing Python, system libraries or PyTorch in the `pytorch` stage,
run **Build runtime image** manually and select **Rebuild the PyTorch base**.
The workflow tests the runtime with the rebuilt base. Enable **Push the verified
image to GHCR** to publish both images after the checks pass.

To test a base change locally, add `--build-arg PYTORCH_IMAGE=pytorch` to the
build command above.

## Run the published image

Follow the [Docker installation guide](https://snowllm.dev/docs/getting-started/installation#container)
to choose a published SnowLLM version, pull the image, and start the Web UI with GPU access.
