# Custom models

The Web UI lets users create recipes and presets for custom models and load **fine-tuned weights** from local storage or Hugging Face. [SnowLLM must support](../reference/models) the model used for fine-tuning, the weight file format and the quantization format.

Even within the same quantization format, different methods may use different weight precisions for some layers. This can prevent the model from loading. If this occurs, please [open an issue on GitHub](https://github.com/SnowLLM/SnowLLM/issues/new/choose).

## Recipes, resources and presets {#recipes-resources-and-presets}

| Term | Definition |
| --- | --- |
| Recipe | The configuration for a single model, identified by a unique recipe ID. It contains a list of resources and one or more presets. |
| Resource | A file or set of files used to load the model. Each recipe includes at least one set of main weights and may include other quantizations of the same model, draft model weights and vision heads. |
| Preset | A load configuration that specifies one set of main weights, optional auxiliary resources and inference settings. |

Multiple presets can share the same weights. For example, a GGUF model with a separate vision head can have a text-only preset that references the main weights and a multimodal preset that references both the main weights and the vision head. The main weights require only one download.

## Create a recipe in the Web UI {#create-a-recipe}

Run `snowllm webui` to start the [Web UI](../webui), then select **Models → Create recipe**.

1. Under **Select resources**, enter a recipe ID and an optional display name. Select **Local weights** or **Hugging Face**, add the main weights and any required auxiliary resources, then select **Next**.
2. Under **Configure presets**, select **Add preset**. Enter a preset name, select the model weights and configure inference settings. Select **Add to recipe** to return to the list. The first preset becomes the default.
3. Select **Save recipe**. The **Done** screen lists presets available to load and provides a **Download** option for presets with missing remote files.

SnowLLM stores local recipes on the host running the service regardless of the weight source. The native Web UI and [CLI](../reference/cli#local-recipes) share the same recipe files. [Sandbox](./sandbox#storage) stores its local recipes separately.

Both examples use text generation. To use a downloaded recipe, select **Models → Import JSON**, choose the file and select **Create recipe**. The steps below describe manual creation. Each recipe includes a default speculative decoding preset and a standard decoding preset that uses only the main model.

In Sandbox, to download weights, add the absolute path of the recipe JSON under **Settings → Developer settings → Recipe sources**. Select that source under **Models → Recipe source** to download the files. The offline Runtime cannot download files for imported local recipes. Keep local weights in a model directory visible to the sandbox.

## Example 1. Download and load Occamy-1.0 from Hugging Face {#hugging-face-example}

[Occamy-1.0](https://huggingface.co/Accio-Lab/occamy-1.0) is a fine-tune of Qwen3.6-35B-A3B. This example combines weights from two Hugging Face repositories. It uses the same DFlash draft model as the bundled Qwen3.6-35B-A3B recipe.

<a href="../recipes/occamy.json" download="occamy.json">Download occamy.json</a>

1. Under **Models → Create recipe**, set **Recipe ID** to `occamy` and **Display name** to `Occamy-1.0`. Expand **More model settings** and set **API model name** to `occamy`.
2. Select **Hugging Face**, enter `Accio-Lab/occamy-1.0-GGUF` in **Repository ID or URL** and select **List weights**. Under **Main weights**, select **Add** next to `occamy-1.0-Q4_K_M.gguf`.
3. Enter `z-lab/Qwen3.6-35B-A3B-DFlash` in the same field and select **List weights** again. Under **Speculative weights**, add the DFlash draft model. Leave **Revision** blank for both repositories. The recipe records the resolved commit for each.
4. Select **Next → Add preset**. Name the preset `Q4_K_M · DFlash`, select the Q4_K_M main weights and set **Speculative decoding method** to DFlash. Keep the remaining defaults and select **Add to recipe**.
5. Select **Add preset** again. Name the preset `Q4_K_M`, select the same main weights and set **Speculative decoding method** to **Off**. This preset loads only the main model.
6. Select **Add to recipe → Save recipe**. On the **Done** screen, select **Download** next to the default `Q4_K_M · DFlash` preset. Once the download finishes, go to **Models → Recipe source → Local recipes**, select Occamy-1.0 and choose **Load model**.

::: details View occamy.json
<<< @/public/recipes/occamy.json
:::

## Example 2. Load local MedGemma 2 weights {#local-example}

[MedGemma 2 26B-A4B IT](https://huggingface.co/google/medgemma-2-26B-A4B-it) is a fine-tune of Gemma 4 26B-A4B. This example uses the separate Q8_0 assistant and adaptive MTP settings from the bundled Gemma 4 26B-A4B recipe.

<a href="../recipes/medgemma-2-26b.json" download="medgemma-2-26b.json">Download medgemma-2-26b.json</a>

Place both files on the SnowLLM host. The example recipe uses `/models/`. For a different directory, replace every occurrence of `/models/` in the JSON with the absolute directory path before importing the recipe.

| Role | File |
| --- | --- |
| MedGemma 2 main weights | [medgemma-2-26B-A4B-it-Q4_K_M.gguf](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF/blob/81e8c820099d82ce84cdc907dcc9618f9749e976/medgemma-2-26B-A4B-it-Q4_K_M.gguf) |
| Gemma 4 MTP assistant | [mtp-google_gemma-4-26B-A4B-it-Q8_0.gguf](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/blob/10f3b41bcf8d3047f4e136e7197ffc2dd1654c9d/mtp-google_gemma-4-26B-A4B-it-Q8_0.gguf) |

1. Under **Models → Create recipe**, set **Recipe ID** to `medgemma-2-26b` and **Display name** to `MedGemma 2 26B-A4B IT`. Expand **More model settings** and set **API model name** to `medgemma-2-26b`.
2. Select **Local weights → Browse** and choose the main GGUF file. Under **Other files in this directory**, select **Add** next to the MTP assistant.
3. Select **Next → Add preset**. Name the preset `Q4_K_M · MTP`, select the Q4_K_M main weights and choose the MTP file under **Speculative decoding method**.
4. Expand **Speculative decoding**, set **MTP depth** to `15` and enable **Adaptive MTP**, **Prompt lookup** and **Tool-call drafting**. Select **Add to recipe**.
5. Select **Add preset** again. Name the preset `Q4_K_M`, select the same main weights and set **Speculative decoding method** to **Off**. Select **Add to recipe → Save recipe**.
6. On the **Done** screen, select **Load model** next to `Q4_K_M · MTP`. Both presets reference local files directly.

The default MTP depth is 2. This preset enables adaptive MTP and raises the limit to 15 draft tokens per step, matching the bundled recipe. The main model's verification results determine the actual depth. Prompt lookup and tool-call drafting are off by default. This preset enables them to reuse matching input text and draft tool-call syntax.

::: details View medgemma-2-26b.json
<<< @/public/recipes/medgemma-2-26b.json
:::
