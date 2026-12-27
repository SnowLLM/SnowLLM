# SnowLLM runtime image

Build from the repository root. Set `SNOWLLM_VERSION` to a published version that includes `snowllm.tensor`. For versions before 0.5.0.dev1 use the Dockerfile at the matching release tag.

```sh
docker buildx build --platform linux/amd64 --load --build-arg SNOWLLM_VERSION="${SNOWLLM_VERSION:?select a published version}" -t snowllm:local containers/runtime
docker run --rm snowllm:local --version
```

After a stable or development release reaches PyPI, the Release workflow builds
and checks the Linux image, then pushes the matching version tag to GHCR.
To build an already published version, run **Build runtime image** manually.
Enable **Push the verified image to GHCR** to publish that build.

## Reuse the ROCm base

Local builds use the `rocm` stage by default.
It includes Python and the HIP runtime.
Each release adds the SnowLLM application layer and publishes only the versioned
image. A fresh runner still downloads and unpacks the base layers.

After changing Python, system libraries or ROCm in the `rocm` stage,
run **Build runtime image** manually and select **Rebuild the ROCm base**.
The workflow tests the runtime with the rebuilt base. Enable **Push the verified
image to GHCR** to publish both images after the checks pass.

To reuse a published base, add `--build-arg ROCM_IMAGE=ghcr.io/snowllm/snowllm:rocm-base` to the
build command above.

## Run the published image

Follow the [Docker installation guide](https://snowllm.dev/docs/getting-started/installation#container)
to choose a published SnowLLM version, pull the image, and start the Web UI with GPU access.
