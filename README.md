<div align="center">

# eIQ AAF Connector

### An OpenAI-compatible REST server for LLM / VLM inference on NXP edge platforms with the ARA-240 DNPU

Supports FRDM i.MX boards and S32N7-based platforms, providing a common OpenAI-compatible interface for deploying AI workloads on NXP hardware.

[![License](https://img.shields.io/badge/License-Proprietary-red?logo=addthis&logoColor=white)](./LICENSE)
[![Platforms](https://img.shields.io/badge/Platforms-FRDM_i.MX_8M_Plus_|_FRDM_i.MX_95_|_S32N7-blue?logo=arm&logoColor=white)](https://www.nxp.com/products/processors-and-microcontrollers/arm-processors/i-mx-applications-processors:IMX_HOME)
[![Language](https://img.shields.io/badge/Python_3.12+-00599C?logo=python&logoColor=white)](https://python.org/)
[![AI/ML](https://img.shields.io/badge/AI/ML-GenAI-orange?logo=openai&logoColor=white)](https://www.nxp.com/docs/en/user-guide/UG10166.pdf)
[![BSP](https://img.shields.io/badge/BSP_>=-LF6.18.54--2.2.0-purple.svg?logo=linux&logoColor=white)](https://www.nxp.com/design/design-center/software/embedded-software/i-mx-software/embedded-linux-for-i-mx-applications-processors:IMXLINUX)

</div>

---

## Table of Contents

- [What is the eIQ AAF Connector?](#what-is-the-eiq-aaf-connector)
- [Supported platforms](#supported-platforms)
- [How it works](#how-it-works)
- [Key features](#key-features)
- [Prerequisites](#prerequisites)
- [Quick start (5 minutes)](#quick-start-5-minutes)
- [Running from sources](#running-from-sources)
- [Configuration](#configuration)
  - [Top-level options](#top-level-options)
  - [LLM generation parameters](#llm-generation-parameters)
  - [Model entries](#model-entries)
  - [Semantic cache](#semantic-cache)
  - [Example server_config.json](#example-server_configjson)
- [Using the API](#using-the-api)
  - [Endpoint reference](#endpoint-reference)
  - [Examples](#examples)
- [Tested models](#tested-models)
- [Advanced topics](#advanced-topics)
  - [Tool calling](#tool-calling)
  - [Guided generation](#guided-generation)
  - [Semantic prompt caching](#semantic-prompt-caching)
  - [Multiple models and multiple ARA devices](#multiple-models-and-multiple-ara-devices)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Further reading](#further-reading)

---

## What is the eIQ AAF Connector?

The eIQ AAF Connector turns a supported NXP host platform equipped with an **ARA-240 DNPU** into a small, self-hosted inference server. Whether deployed on an FRDM i.MX board or an S32N7-based platform, it exposes a consistent OpenAI-compatible interface for running generative AI workloads locally at the edge.

It exposes an **OpenAI-compatible HTTP API** (`/v1/chat/completions`, `/v1/models`, ...), so any
client that already speaks the OpenAI Chat Completions protocol - the `openai` Python SDK,
LangChain, eIQ-AAF, a `curl` one-liner, or your own app - can talk to a model running locally on the
accelerator, with **no cloud and no internet connection required**.

Typical uses:

- Local chat assistants and agents running fully on the edge
- Tool / function calling against on-device APIs
- Image and video understanding with Multimodal models
- Benchmarking and evaluating generative models on real NXP hardware

## Supported platforms

The eIQ AAF Connector is designed to provide a common deployment and serving experience across NXP edge computing platforms using the ARA-240 DNPU.

Validated host platforms include (but not limited to):

- FRDM i.MX 8M Plus
- FRDM i.MX 95
- S32N7-based platforms

The connector exposes the same OpenAI-compatible API and runtime behavior across supported platforms, enabling applications, tools, and frameworks to be reused without modification. Platform-specific differences are generally limited to BSP integration, ARA Runtime SDK installation, and system bring-up.

## How it works

```mermaid
graph LR
    subgraph NXP_Host["**NXP Host Platform (FRDM i.MX or S32N7)**"]
        subgraph AAF_Server["**eIQ AAF Connector**"]
                API["REST API Server"]
                Optimum["Optimum Ara"]
            end
        subgraph proxy["**Ara240 Runtime SDK**"]
            LB["Proxy"]
        end
    end

    subgraph Accelerator["**Ara240 DNPU**"]
            Model["Loaded LLM<br/>(model.dvm)"]
    end
        API -->|Prompt| Optimum
    Optimum <-->|socket| proxy

    %% Hardware Communication
    proxy <-->|PCIe | Model

    %% Response Flow
    Optimum -.->|Streaming Tokens| API

    linkStyle default stroke: #FF7400, stroke-width: 2px;

    style FRDM_iMX fill:#EBE7DD,stroke:#262626,color:#262626
    style Accelerator fill:#EBE7DD,stroke:#262626,color:#262626
    style AAF_Server fill:#HEX #262626,stroke:#000000,color:#F7F5F1
    style proxy fill:#HEX #262626,stroke:#000000,color:#F7F5F1

    style API fill:#69CA00,stroke:#262626,color:#262626
    style Optimum fill:#0EAFE0,stroke:#262626,color:#262626
    style Model fill:#FFD800,stroke:#262626,color:#262626
    style LB fill:#F7F5F1,stroke:#262626,color:#262626
```

1. A client sends an OpenAI-style chat request to the FastAPI server.
2. The connector builds the prompt (chat template, tool schemas, truncation) and forwards it to
   **Optimum Ara**.
3. Optimum Ara talks over a socket to the **ARA Runtime SDK proxy**, which drives the DNPU over PCIe.
4. Tokens stream back and are returned either as a single JSON response or as Server-Sent Events (SSE).

## Key features

|                                |                                                                          |
| ------------------------------ | ------------------------------------------------------------------------ |
| **OpenAI-compatible**          | Drop-in `/v1/chat/completions`, `/v1/models` endpoints                   |
| **Streaming**                  | Token-by-token SSE streaming, including streamed tool calls              |
| **Tool calling**               | Native (model chat template) or non-native (prompt-based)                |
| **Guided generation**          | Constrained decoding so tool calls always match the JSON schema          |
| **Multimodal**                 | Image and video input                                                    |
| **Semantic caching**           | Reuse answers for semantically similar prompts                           |
| **Multi-model / multi-device** | Load several models, pin them to specific ARA endpoints                  |
| **Runtime model management**   | Load and unload models via the REST API, no restart needed               |
| **Observability**              | Per-model metrics (TTFT, TPS), device memory stats, guided-gen benchmark |
| **Interactive docs**           | Auto-generated OpenAPI UI at `/docs`                                     |

## Prerequisites

- **Host platform:** FRDM i.MX boards or S32N7-based platforms with PCIe connectivity to the ARA-240 accelerator
- **BSP:** LF 6.18.54_2.2.0 (Q4 2026) or newer
- **Accelerator:** ARA-240 DNPU module, with the **ARA Runtime SDK installed** on the board
- **Image build and deployment:** Refer to the i.MX Yocto User Guide or S32N79 User Guide for instructions on building and deploying images to the supported platforms.
- **Python:** 3.12 (tested). Newer versions are expected to work.
- **Models:** converted model artifacts (`model.dvm` + tokenizer) available on the board, typically under `/usr/share/llm/<model-name>/`

> **Tip:** connect to the board over **SSH** rather than the serial console. If you must use the
> serial port, add `--no-progress` to any `uv sync` command so the progress bar does not flood the
> link.

## Quick start (5 minutes)

### 1. Install the eIQ AAF Connector service

```bash
/usr/share/eiq/aaf-connector/install.sh
```

The installation script creates a Python 3.12 virtual environment and installs the eIQ AAF Connector in it.

### 2. Enable a model

Edit the installed configuration file and set `"enabled": true` for the model you want to serve:

```bash
vi /usr/share/eiq/aaf-connector/server_config.json
```

Make sure the model files actually exist at the path produced by `model_config_path`
(for example `/usr/share/llm/Qwen2.5-7B-Instruct/`).

### 3. Start the eIQ AAF Connector server as a service

```bash
systemctl start eiq-aaf-connector
```

### 4. Start the server in the foreground
Alternatively, run the server in the foreground, specifying the host, port, and configuration file path.
By default, the connector listens on 127.0.0.1:8000. To accept requests from other devices, start it as shown below.

```bash
source /usr/share/eiq/aaf-connector/venv/bin/activate
connector --host 0.0.0.0 --port 8000 --config /usr/share/eiq/aaf-connector/server_config.json
```

`connector` is a thin wrapper around `uvicorn`, so **any uvicorn CLI flag works**
(`--port`, `--workers`, `--log-level`, ...). The only connector-specific flag is `--config`.

### 5. Say hello

```bash
curl -H 'Content-Type: application/json' \
     -d '{"model":"Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Who are you?"}]}' \
     -X POST http://0.0.0.0:8000/v1/chat/completions
```

Then open **<http://0.0.0.0:8000/docs>** in a browser for the interactive OpenAPI UI.

## Running from sources

Useful for development on a board or a workstation with the SDK available:

```bash
uv sync                      # add --no-progress over serial
uv run connector --host 0.0.0.0 --port 8000
```

## Configuration

The server is driven by a single JSON file, `server_config.json`. It is resolved in this order:

1. The path given with `connector --config <path>`
2. The path in the `EIQ_CONNECTOR_SERVER_CONFIG_PATH` environment variable (or a `.env` file -
   see [`.env.example`](.env.example))
3. `./config/server_config.json` (relative to the current working directory)
4. `/usr/share/eiq/aaf-connector/server_config.json` (installed default)

If none of these exist, the server refuses to start with a clear error.

### Top-level options

| Parameter                    | Type    | Required | Default  | Description                                                                                        |
| ---------------------------- | ------- | -------- | -------- | -------------------------------------------------------------------------------------------------- |
| `log_level`                  | string  | Yes      | `"INFO"` | `DEBUG`, `INFO`, `WARNING`, `ERROR`                                                                |
| `model_config_path`          | string  | Yes      | -        | Path template for model and tokenizer configuration files; `{}` is replaced by the model name, e.g. `/usr/share/llm/{}/` |
| `use_tool_guided_generation` | boolean | No       | `true`   | Enable constrained decoding for tool calls                                                         |
| `llm_params`                 | object  | Yes      | -        | Default generation parameters, see [below](#llm-generation-parameters)                             |
| `available_models`           | array   | Yes      | -        | Models the server knows about, see [below](#model-entries)                                         |
| `semantic_cache`             | object  | No       | disabled | Semantic prompt cache settings, see [below](#semantic-cache)                                       |

**Notes**

- Set `log_level` to `DEBUG` to append every `/v1/chat/completions` request and response to
  `latest_response.json` in the working directory. Very handy for reproducing issues.
- Because of the `{}` templates, per-model `llm_path` can usually be omitted as long as all models follow the same folder layout.

### LLM generation parameters

These are the server-wide defaults. Clients may override them per request, and models may override
them per entry.

| Parameter               | Type    | Default | Valid values | Description                                      |
| ----------------------- | ------- | ------- | ------------ | ------------------------------------------------ |
| `max_completion_tokens` | integer | `512`   | any int      | Maximum tokens generated per response            |
| `seed`                  | integer | `42`    | any int      | Random seed, for reproducible output             |
| `temperature`           | float   | `0.0`   | 0.0 - 2.0    | Higher = more random; `0.0` = deterministic      |
| `top_k`                 | integer | `0`     | >= 0         | Keep only the K most likely tokens; `0` disables |
| `top_p`                 | float   | `0.0`   | 0.0 - 1.0    | Nucleus sampling threshold; `0.0` disables       |
| `repeat_penalty` | float | `1.0` | `> 0.0` | Controls repeated-token scores. `1.0` disables the penalty; values above `1.0` discourage repetition; values between `0.0` and `1.0` encourage repetition |
| `ngram_penalty` | integer | `0` | `>= 0` | Size of token n-grams that must not repeat. `0` disables blocking; a positive integer `n` blocks repeated sequences of `n` tokens |

Instead of tuning these by hand, a request can send
`"post_processing_strategy": "greedy"` (temperature/top_k/top_p = 0) or `"sampling"`
(0.2 / 40 / 0.9). `post_processing_strategy` and explicit sampling parameters are mutually
exclusive in the same request.

### Model entries

Each entry in `available_models` supports the following fields:

| Parameter         | Type    | Required | Default  | Valid values                             | Description                                   |
| ----------------- | ------- | -------- | -------- | ---------------------------------------- | --------------------------------------------- |
| `name`            | string  | Yes      | -        | alphanumeric, `.`, `-`, `_`              | Model id used by clients in the `model` field |
| `description`     | string  | Yes      | -        | any string                               | Human-readable description                    |
| `llm_path`        | string  | No       | `""`     | path                                     | Overrides the `model_config_path` template    |
| `type`            | string  | No       | `"text"` | `text`, `qwen_vl_image`, `qwen_vl_video`, `qwen_vl_multimodal`, `qwen3_vl_image`, `qwen3_vl_video`, `qwen3_vl_multimodal` | Model modality                                |
| `tool_calling`    | string  | No       | `"none"` | `native`, `non-native`, `none`           | Tool calling mode                             |
| `max_prompt_size` | integer | No       | `2047`   | 1 - 4096\*                               | Max input prompt / context size in tokens     |
| `ara_endpoint`    | integer | No       | `null`   | device id                                | Pin this model to a specific ARA device       |
| `llm_params`      | object  | No       | -        | see above                                | Per-model generation overrides                |
| `enabled`         | boolean | No       | `false`  | `true`, `false`                          | Load this model at startup                    |

**Notes**

- `max_prompt_size` depends on the amount of context window remaining at compile time.
- Several models can be enabled at once, as long as the ARA device(s) have enough memory. The
  client then picks one via the `model` field of each request.
- If nothing is enabled, the server still starts but every completion request returns
  `404 Model not found` until you load a model through `POST /v1/models`.

### Semantic cache

| Parameter                     | Type    | Default                                  | Valid values                         | Description                                    |
| ----------------------------- | ------- | ---------------------------------------- | ------------------------------------ | ---------------------------------------------- |
| `enabled`                     | boolean | `false`                                  | `true`, `false`                      | Enable semantic caching                        |
| `similarity_threshold`        | float   | `0.85`                                   | 0.0 - 1.0                            | Minimum similarity to count as a cache hit     |
| `embedding_model`             | string  | `sentence-transformers/all-MiniLM-L6-v2` | HF model id/path                     | Embedding model                                |
| `max_cache_size`              | integer | `1000`                                   | >= 1                                 | Maximum number of cached entries               |
| `max_size_percentage_trigger` | float   | `0.95`                                   | 0.0 - 1.0                            | Fill ratio at which eviction kicks in          |
| `eviction_percentage`         | float   | `0.1`                                    | 0.0 - 1.0                            | Fraction of the cache evicted each time (FIFO) |
| `similarity_metric`           | string  | `"cosine"`                               | `cosine`, `euclidean`, `dot_product` | Similarity metric                              |

### Example server_config.json

```json
{
    "log_level": "INFO",
    "model_config_path": "/usr/share/llm/{}/",
    "use_tool_guided_generation": true,

    "semantic_cache": {
        "enabled": false,
        "similarity_threshold": 0.85,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "max_cache_size": 1000,
        "max_size_percentage_trigger": 0.95,
        "eviction_percentage": 0.1,
        "similarity_metric": "cosine"
    },

    "llm_params": {
        "max_completion_tokens": 512,
        "seed": 42,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 0.0,
        "repeat_penalty": 1.0,
        "ngram_penalty": 0
    },

    "available_models": [
        {
            "name": "Qwen2.5-7B-Instruct",
            "description": "Qwen2.5 7B Instruct unimodal model",
            "type": "text",
            "tool_calling": "native",
            "max_prompt_size": 2047,
            "enabled": true
        },
        {
            "name": "Qwen2.5-VL-3B-Image",
            "description": "Qwen2.5-VL 3B with image inference capabilities",
            "type": "qwen_vl_image",
            "tool_calling": "no",
            "max_prompt_size": 2047,
            "enabled": false
        },
        {
            "name": "Qwen2.5-VL-7B-Instruct",
            "description": "Qwen2.5-VL 7B Instruct multimodal model.",
            "type": "qwen_vl_multimodal",
            "tool_calling": "no",
            "max_prompt_size": 2047,
            "enabled": false
        }
    ]
}
```

## Using the API

### Endpoint reference

#### Chat

| Method | Path                   | Description                                                           |
| ------ | ---------------------- | --------------------------------------------------------------------- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible completion. Set `"stream": true` for SSE streaming. |

#### Models

| Method   | Path                      | Description                                                                          |
| -------- | ------------------------- | ------------------------------------------------------------------------------------ |
| `GET`    | `/v1/models`              | List loaded models and readiness       |
| `GET`    | `/v1/models/{model_name}` | Details for one model                                                                |
| `POST`   | `/v1/models`              | Load / update a model at runtime (body = a model entry). Returns `202` while loading |
| `POST`   | `/v1/models/{model_name}/cancel` | Request cancellation of active generation for the specified model               |
| `DELETE` | `/v1/models/{model_name}` | Unload a model and free device memory                                                |

#### Introspection

| Method | Path                          | Description                                                       |
| ------ | ----------------------------- | ----------------------------------------------------------------- |
| `GET`  | `/v1/devices`                 | ARA devices: memory usage and models loaded on each               |
| `GET`  | `/metrics/?model_name=<name>` | TTFT, generation time, tokens/s, input/output token counts, etc.       |
| `GET`  | `/params/{model_name}`        | Effective generation params, generation config, `max_prompt_size` |
| `POST` | `/bench/guided_gen_perf`      | Benchmark guided-generation overhead; requires local tokenizer files and `tools`, but no loaded NPU model |
| `GET`  | `/docs`                       | Interactive OpenAPI documentation                                 |

#### Semantic cache

| Method         | Path                           | Description                                                            |
| -------------- | ------------------------------ | ---------------------------------------------------------------------- |
| `GET`          | `/semantic_cache/stats`        | Hit/miss statistics                                                    |
| `GET` / `POST` | `/semantic_cache/config`       | Read or update the cache configuration at runtime                      |
| `GET`          | `/semantic_cache/entries`      | List entries (`offset`, `max_entries`, `model_name`, `with_embedding`) |
| `GET`          | `/semantic_cache/entries/{id}` | Fetch a single entry                                                   |
| `DELETE`       | `/semantic_cache/entries/{id}` | Delete a single entry                                                  |
| `POST`         | `/semantic_cache/clear`        | Drop all entries                                                       |
| `POST`         | `/semantic_cache/save`         | Save the cache to a JSON file (`{"filepath": "/tmp/cache.json"}`)      |
| `POST`         | `/semantic_cache/load`         | Replace the cache with the contents of a JSON file                     |

### Examples

**Text chat**

```bash
curl -H 'Content-Type: application/json' \
     -d '{"model":"Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Who are you?"}]}' \
     -X POST http://0.0.0.0:8000/v1/chat/completions
```

**Streaming**

```bash
curl -N -H 'Content-Type: application/json' \
     -d '{"model":"Qwen2.5-7B-Instruct","stream":true,
          "messages":[{"role":"user","content":"Write a haiku about edge AI."}]}' \
     -X POST http://0.0.0.0:8000/v1/chat/completions
```

**Image input (Qwen2.5-VL)**

```bash
curl -H 'Content-Type: application/json' \
     -d '{"model":"Qwen2.5-VL-3B-Image","messages":[{"role":"user","content":[
            {"type":"text","text":"Describe the image"},
            {"type":"image_url","image_url":{"url":"/root/test_image.jpg"}}]}]}' \
     -X POST http://0.0.0.0:8000/v1/chat/completions
```

**Video input**

```bash
curl -H 'Content-Type: application/json' \
     -d '{"model":"Qwen2.5-VL-3B-Video","messages":[{"role":"user","content":[
            {"type":"text","text":"What happens in this video?"},
            {"type":"video_url","video_url":{"url":"/root/test_video.mp4"}}]}]}' \
     -X POST http://0.0.0.0:8000/v1/chat/completions
```

`image_url.url` and `video_url.url` accept a local file path, an HTTP(S) URL, or a Base64-encoded data URI.

**Overriding generation parameters per request**

```bash
curl -H 'Content-Type: application/json' \
     -d '{"model":"Qwen2.5-7B-Instruct","temperature":0.7,"top_p":0.9,"max_completion_tokens":256,
          "messages":[{"role":"user","content":"Give me three startup ideas."}]}' \
     -X POST http://0.0.0.0:8000/v1/chat/completions
```

**Using the OpenAI Python SDK**

```python
from openai import OpenAI

client = OpenAI(base_url="http://<board-ip>:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

**Loading a model at runtime**

```bash
curl -H 'Content-Type: application/json' \
     -d '{"name":"qwen3-4b","description":"Qwen3 4B","type":"text",
          "tool_calling":"native","max_prompt_size":2047,"enabled":true}' \
     -X POST http://0.0.0.0:8000/v1/models
```

## Tested models

The connector is model-agnostic: any model supported by the ARA toolchain can be served, and it is
up to you to pick a model whose capabilities match your use case. The table below lists the models
we have actually validated on hardware, with the `type` value to use in `server_config.json`.

| Model                  | Modality             | `type` to use                      |
| ---------------------- | -------------------- | ---------------------------------- |
| Qwen2.5-7B-Instruct    | text                 | `text`                             |
| Qwen2.5-Coder-1.5B     | text (code)          | `text`                             |
| Qwen3-4B               | text                 | `text`                             |
| Llama2-7B              | text                 | `text`                             |
| Llama-3.2-3B-Instruct  | text                 | `text`                             |
| Qwen2.5-VL-3B-Instruct | text / image / video | `qwen_vl_multimodal` |
| Qwen2.5-VL-7B-Instruct | text / image / video | `qwen_vl_multimodal` |
| Qwen3-VL-2B-Instruct | text / image / video | `qwen3_vl_multimodal` |

Variants of the above families (other parameter sizes, fine-tuned variants, instruct/base, quantization levels) are
expected to work as well, as long as the converted artifacts fit in the ARA device memory.

Notes:

- For vision-language models, choose `qwen_vl_image` for still images and `qwen_vl_video` for
  video input. Use `qwen_vl_multimodal` when your application requires support for both. For Qwen3 models, use `qwen3_vl_image`, `qwen3_vl_video` and `qwen3_vl_multimodal` instead.
- Tool calling, guided generation and semantic caching apply to text models; set `tool_calling`
  only for models that genuinely support it (see [Tool calling](#tool-calling)).
- Auto prompt truncation drops the oldest messages once a conversation exceeds `max_prompt_size`.

## Advanced topics

### Tool calling

Set `tool_calling` per model:

- **`none`** - tools in the request are ignored and no tool calls are produced.
- **`non-native`** - prompt-based tool calling. Use this for models without a tool-calling chat
  template.
- **`native`** - uses the model's own tool-calling mechanism and chat template. The model must support native tool calling; otherwise, results are undefined.

Tools are sent in the standard OpenAI `tools` array, and tool calls come back in
`message.tool_calls` (with `id` and `index` populated when streaming, so multiple calls can be
reassembled).

### Guided generation

With `use_tool_guided_generation: true`, the server applies constrained decoding so emitted tool
calls always conform to the JSON schema of the `tools` in the request.

Things worth knowing:

- Constraints activate **only after** the model emits its tool-call token (for example
  `<tool_call>` for Qwen2.5). Normal text generation is unconstrained.
- If the model struggles to emit that token, prompt engineering usually helps.
- Compiling a tool schema into the decoding state machine is CPU intensive and can take a while
  for large or complex schemas. The result is cached, so later requests with the same schema are
  much cheaper.
- `POST /bench/guided_gen_perf` accepts the same body as `/v1/chat/completions` and measures the
  guided-generation overhead alone (random tokens, no loaded NPU model required, caching bypassed)
  across several runs - a good way to decide whether the feature is worth it for your use case.
  The request must include `tools`, and local tokenizer files for `model` must exist under
  `/usr/share/llm/<model>/`.

### Semantic prompt caching

When enabled, each incoming prompt is embedded with a sentence-transformers model and compared
against cached prompts. If the similarity exceeds `similarity_threshold`, the stored response is
returned immediately - no NPU inference at all. The cache is in-memory, evicts FIFO once
`max_size_percentage_trigger` of `max_cache_size` is reached, and can be inspected, saved and
restored through the `/semantic_cache/*` endpoints.

Semantic caching applies to **text-only models**; VLM requests always run inference.

### Multiple models and multiple ARA devices

- Enable as many models as the device memory allows; clients choose with the `model` field.
- `ara_endpoint` pins a model to a specific ARA device. Non-streaming inference is serialized
  **per endpoint**, so models on different endpoints run in parallel while models sharing an
  endpoint queue in FIFO order.
- `GET /v1/devices` shows per-device memory usage and which models are resident, which makes
  planning placement easy.
- Models on different endpoints can run simultaneously. Models on the same endpoint will run sequentially.

## Troubleshooting

| Symptom                                      | What to do                                                                                                                                                       |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Server config file not found` at startup    | Pass `--config <path>` or create `./config/server_config.json`                                                                                                   |
| `404 Model not found`                        | The `model` field must match a `name` in `available_models`; check `GET /v1/models`                                                                              |
| `503 Model is loading. Try again later.`     | Loading is asynchronous - poll `GET /v1/models/{name}` until `ready` is true                                                                                     |
| `422` validation error                       | The response body lists the offending fields; note that `post_processing_strategy` and explicit sampling params cannot be combined                               |
| Cryptic runtime errors / model load failures | Usually an ARA module crash. Power-cycle the ARA module (PCIe or USB), restart the host, and remount the model drive, e.g. `sudo mount /dev/sdb1 /usr/share/llm` |
| Cannot reach the server from another machine | Start it with `--host 0.0.0.0` and check firewall rules                                                                                                          |
| Truncated or odd answers                     | Raise `max_completion_tokens`; verify `max_prompt_size` matches the model's real context window                                                                    |
| `uv sync` hangs over serial                  | Add `--no-progress`, or use SSH instead                                                                                                                          |

To capture a reproducible trace, set `log_level` to `DEBUG` and collect `latest_response.json`
from the working directory.

## Development

Install dev dependencies and run the suites with `tox` (recommended) or `pytest`:

> **Note:** Before running `tox`, ensure no `connector` processes are running.

```bash
uv run tox                      # everything
uv run tox -e dev               # source-based tests
uv run tox -e built             # tests against the built wheel
uv run tox -e eval              # evaluation suite
uv run tox -e semantic-cache    # semantic cache tests
```

```bash
make test                       # all tests via pytest
make test-setup                 # just install test dependencies
uv run pytest tests/test_main.py::test_load_model
```

Code quality:

```bash
uv run ruff check --fix src tests     # lint + import sorting (line length 100)
uv run ruff format src tests          # formatting
uv run ty check                       # type checking
```

## Further reading

- [BUILD.md](BUILD.md) - building and installing the Debian package
- [eIQ GenAI user guide (UG10166)](https://www.nxp.com/docs/en/user-guide/UG10166.pdf)
- [i.MX Embedded Linux BSP](https://www.nxp.com/design/design-center/software/embedded-software/i-mx-software/embedded-linux-for-i-mx-applications-processors:IMXLINUX)
- [LICENSE](LICENSE) - NXP proprietary license terms

---

<div align="center">
Copyright 2025-2026 NXP. NXP Proprietary - use is subject to the applicable license terms.
</div>
