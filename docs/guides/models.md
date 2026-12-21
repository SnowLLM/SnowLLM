# Model downloads

A recipe defines model files and launch settings, including model bundles. `snowllm pull` fetches it:

```sh
snowllm recipes                      # what there is
snowllm pull qwen3.6-35b-a3b-fp8     # or just `snowllm pull`, and pick from the list
```

The catalogue comes from the server by default. Use `snowllm recipes --bundle` to
view recipes shipped with the installed wheel. `snowllm pull --bundle RECIPE`
and `snowllm --bundle RECIPE` use that bundled catalogue, as do
`snowllm pull b/RECIPE` and `snowllm b/RECIPE`. Only the recipe definitions are
bundled; pulling still downloads model files. In the WebUI, select **Bundled** under **Recipe source** on Overview or Models.

- Resumes matching download chunks. If the server ignores byte ranges, use `--jobs 1` to stream the whole file.
- Verifies existing and newly downloaded files when the repository or catalogue provides a SHA-256 digest. A same-size file with a different digest is replaced after the new download passes verification.
- `--force` downloads every file from the beginning. Existing files stay available until all downloads and requested checks finish. Allow space for the replacement files alongside the installed copy.
- When the catalogue falls back to a local receipt, `--dry-run` can still report missing files. Fetching them requires a catalogue with download URLs.
- A recipe that wants a newer snowllm downloads anyway and says which version it wants

Checkpoints live in `~/models` by default. Set `models_dir` in the JSON configuration
or override it with `SNOWLLM_MODELS`. `snowllm <recipe>` looks there;
`snowllm pull RECIPE --dir PATH` downloads directly into that checkpoint directory. Use the printed `snowllm RECIPE --dir PATH` command to start it with the settings saved for that recipe. When the catalogue is unavailable and uncached, `recipes` and `pull` look for receipts in the roots selected by `--models-dir` or `--models-dirs`.

See [Configuration](../reference/configuration#environment-variables) for catalogue URLs, mirrors and download credentials.

Published recipes pin every model and auxiliary source to a commit. A new weight revision gets
a separate recipe and checkpoint directory, with its own minimum SnowLLM version. For example,
`qwen3.8-flash-next-q3-k-xl` retains the earlier weights;
`qwen3.8-flash-next-q3-k-xl-ud3.1` selects Dynamic v3.1 and requires SnowLLM 0.3.22.
The two can be installed together. Keep their directories separate when using `--dir`.

Or fetch it yourself. Use a local checkpoint directory with a supported architecture and weight format:

```sh
hf download Qwen/Qwen3.6-35B-A3B-FP8 --local-dir ~/models/Qwen3.6-35B-A3B-FP8
```

A GGUF works too — `snowllm pull qwen3.6-35b-a3b-q4-k-xl-dflash` gets the UD-Q4_K_XL quant with
its DFlash drafter beside it: a smaller download, and llama.cpp serves the same file.

## MinerU

| Recipe | Models | Integration |
| --- | --- | --- |
| `b/mineru-vlm` | VLM only | Change MinerU's VLM API address |
| `b/mineru` | VLM, layout, OCR, table and formula | Install `snowllm[mineru]` and launch with `snowllm-mineru` |

See [MinerU](../integrations/mineru) for startup commands and configuration.

## Choosing a model

[See supported models and resident weight sizes](../reference/models). Leave room for workspaces and caches beyond the listed weight memory.

To create a recipe for a local fine-tune or one on Hugging Face, see [Custom models](./custom-models).
