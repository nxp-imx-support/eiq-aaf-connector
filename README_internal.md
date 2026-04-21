# REST-based server for inference on LLMs running on i.MX devices with Kinara NPU

## Prerequisites
- i.MX 8MP FRDM or i.MX 95 FRDM board
- imx-image-full lf-6.12.34

The ARA Runtime SDK must be installed on the board.

*Note:* It is highly recommended to use ssh instead of the serial port when running the uv commands.
*NOTE for HF-API models:* The DV_TGT_ROOT variable needs to be set to the Kinara SDK installation directory. We suggest using a .env file to set it.

## Instructions

### I. Setup
1. Install the deb package
2. Activate the virtual environment
```bash
source /usr/share/llm/.connector-venv
```
3. Run the connector:
```bash
connector
```
4. By default, the connector will start on `127.0.0.1:8000`. To be able to run requests from another device, you can use the `--host` flag:
```bash
connector --host 0.0.0.0
```

### II. Configuration
The server uses a JSON configuration file, server_config.json, to define running parameters and models to load.
The description of the main configuration parameters is as follows:
The default path of the file is `/usr/share/eiq/aaf_connector/server_config.json`.

| Parameter | Type | Required | Default | Description | Example |
|-----------|------|----------|---------|-------------|---------|
| `log_level` | string | Yes | `"INFO"` | Controls server log verbosity | `"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"` |
| `model_config_path` | string | Yes | - | Template path for model config files (use `{}` for model name) | `/usr/share/llm/{}/` |
| `model_tokenizer_path` | string | Yes | - | Template path for model tokenizer files (use `{}` for model name) | `"/usr/share/llm/{}/tokenizer"` |
| `llm_params` | dict | Yes | - | Generation parameters for LLM inference | See LLM Parameters below |
| `available_models` | array | Yes | - | List of available language models | See Model Parameters below |
| `semantic_cache` | array | No | - | Controls semantic prompt caching | See Semantic Cache Parameters below |

Notes:
1. To capture requests and responses to the /v1/chat/completions endpoint, use DEBUG as the log level. Then, when sending a completion request, the server will log the latest full request and response JSONs to the latest_response.json file in the root of the project. This can be used for analysis and to easily reproduce issues.
2. Assuming the models are all kept in storage using the same folder structure, the model_config_path and model_tokenizer_path parameters can be used to provide the default template, allowing users to skip the values in the JSON config for each model.The model name will be used to fill in the {} placeholder in the paths.
3. Multiple models can be enabled and loaded at the same time. The client must specify which model to use in the request. Make sure the ARA2 model has enough memory to load all enabled models.


The LLM generation parameters are as follows:

| Parameter | Type | Required | Default | Description | Valid Values | Example |
|-----------|------|----------|---------|-------------|--------------|---------|
| `generate_max_tokens` | integer | Yes | `512` | Maximum number of tokens to generate in the response | Any integer | `512` |
| `seed` | integer | Yes | `42` | Random seed for reproducible generation | Any integer | `42` |
| `temperature` | float | Yes | `0.0` | Controls randomness in token selection. Lower values make output more deterministic | 0.0 - 2.0 | `0.0` |
| `top_k` | integer | Yes | `0` | Limits sampling to top K most likely tokens. 0 disables top-k filtering | ≥ 0 | `0` |
| `top_p` | float | Yes | `0.0` | Nucleus sampling threshold. 0.0 disables top-p filtering | 0.0 - 1.0 | `0.0` |
| `repeat_penalty` | float | Yes | `1.12` | Penalty applied to repeated tokens to reduce repetition | Any float | `1.12` |
| `repeat_last_n` | integer | Yes | `32` | Number of previous tokens to consider for repeat penalty | Any integer | `32` |
| `ngram_penalty` | integer | Yes | `10` | Penalty for repeated n-grams to prevent repetitive patterns | Any integer | `10` |
| `target_token_post_mcp` | integer | Yes | `1` | Target token count after MCP processing | `0`, `1` | `1` |
| `target_token_pre_mcp` | integer | Yes | `1` | Target token count before MCP processing | `0`, `1` | `1` |
| `target_prompt_post_mcp` | integer | Yes | `1` | Target prompt count after MCP processing | `0`, `1` | `1` |
| `target_prompt_pre_mcp` | integer | Yes | `1` | Target prompt count before MCP processing | `0`, `1` | `1` |
| `is_model_specd` | integer | Yes | `0` | Flag indicating if model-specific parameters are enabled | Any integer | `0` |
| `frequency_penalty` | float | Yes | `1.12` | Penalty applied based on token frequency in the generated text | Any float | `1.12` |
| `suppress_penalty` | float | Yes | `100.0` | Penalty value used to suppress specific tokens during generation | Any float | `100.0` |


The model configuration parameters are as follows:

| Parameter | Type | Required | Default | Description | Valid Values | Example |
|-----------|------|----------|---------|-------------|--------------|---------|
| `name` | string | Yes | - | Unique model identifier | Alphanumeric, dots, hyphens, underscores | `"qwen2_5-7b"` |
| `description` | string | Yes | - | Human-readable model description | Any non-empty string | `"Qwen2.5 7B instance"` |
| `llm_path` | string | No | `""` | path to the llm config file. If missing, the template in model_config_path will be used. | `"valid_path"`, `""` | `"/usr/share/llm/qwen2_5-7b/config.json"` |
| `tokenizer_path` | string | No | `""` | path to the tokenizer files. If missing, the template in model_tokenizer_path will be used. | `"valid path"`, `""` | `"/usr/share/llm/qwen2_5-7b/tokenizer"` |
| `type` | string | No | `"text"` | Model functionality type. Only text supported currently. | `"text"` | `"text"` |
| `tool_calling` | string | No | "none" | Tool calling support level | `"native"`, `"non-native"`, `"none"` | `"native"` |
| `max_prompt_size` | integer | No | `2047` | Maximum input prompt size in tokens | 1 - 1,000,000 | `2047` |
| `enabled` | boolean | No | `false` | Whether model will be loaded on startup | `true`, `false` | `true` |

The semantic cache configuration parameters are as follows:

| Parameter | Type | Required | Default | Description | Valid Values | Example |
|-----------|------|----------|---------|-------------|--------------|---------|
| `enabled` | boolean | No | `false` | Enable semantic caching | `true`, `false` | `false` |
| `similarity_threshold` | float | No | `0.85` | Similarity threshold for cache hits | 0.0 - 1.0 (inclusive) | `0.85` |
| `embedding_model` | string | No | `"sentence-transformers/all-MiniLM-L6-v2"` | Model to use for generating embeddings | Valid HuggingFace model path | `"sentence-transformers/all-MiniLM-L6-v2"` |
| `max_cache_size` | integer | No | `1000` | Maximum number of cached entries | ≥ 1 | `1000` |
| `max_size_percentage_trigger` | float | No | `0.95` | Percentage of max_size that triggers eviction | 0.0 - 1.0 (inclusive) | `0.95` |
| `eviction_percentage` | float | No | `0.1` | Percentage of max_size to evict when max_size_percentage_trigger is reached | 0.0 - 1.0 (inclusive) | `0.1` |
| `similarity_metric` | string | No | `"cosine"` | Similarity metric for comparing embeddings | `"cosine"`, `"euclidean"`, `"dot_product"` | `"cosine"` |

Notes:
1. The possible values for `tool_calling` have the following significance:
   - `none`: No tool calling capabilities. Tools provided in requests will be ignored and no tool calls will be made.
   - `non-native`: Basic prompt-based tool calling support. Useful for models which do not support native-tool calling.
   - `native`: Use the native tool calling capabilities of the model by leveraging the model's specific tool calling mechanism and chat template. The model must support native tool calling, otherwise results are undefined.
2. `max_prompt_size` limits the input prompt length and context window. It is model specific, so we don't recommend changing it un less you know the exact capabilities of the model. The default value is preconfigured for the Qwen2.5-7B model.
3. Ensure `enabled` is set to `true` only for the model you want to use. Only one model can be active at a time.
4. If no model has been set to enabled, the server will start, but won't be able to process completions as there are no active models.

####  Example server_config.json
```json
{
    "log_level": "INFO",
    "model_config_path": "/usr/share/llm/{}/",
    "model_tokenizer_path": "/usr/share/llm/{}/tokenizer",

    "llm_params": {
        "generate_max_tokens": 512,
        "seed": 42,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 0.0,
        "repeat_penalty": 1.12,
        "repeat_last_n": 32,
        "ngram_penalty": 10,
        "target_token_post_mcp": 1,
        "target_token_pre_mcp": 1,
        "target_prompt_post_mcp": 1,
        "target_prompt_pre_mcp": 1,
        "is_model_specd": 0,
        "frequency_penalty": 1.12,
        "suppress_penalty": 100.0
    },

    "available_models": [
        {
            "name": "qwen2_5-7b",
            "description": "Qwen2.5 7B instance",
            "type": "text",
            "tool_calling": "native",
            "max_prompt_size": 2047,
            "enabled": true
        }
    ]
}
```

### III. Running the server from sources

1. Start the server:
```bash
uv run uvicorn src.eiq_aaf_connector.main:app --host 0.0.0.0 --port 8000
```
    You can customize the host and port addresses in the above command.

2. After server init, run the following command to check that the server is working:
```bash
curl -H 'Content-Type: application/json' -d '{ "model":"qwen2_5-7b","messages":[{"role":"user", "content":"Who are you?"}]}' -X POST 0.0.0.0:8000/v1/chat/completions
```

3. You can navigate to the UI documentation at http://0.0.0.0:8000/docs to interact with the API endpoints and test different requests using an OpenAPI interface.


## Feature Matrix

| Feature | TextLLM | Qwen2.5-VL |
|---------|---------|------------|
| Tool Calling* | ✅ | ❌ |
| Token Streaming | ✅ | ✅ |
| Auto Prompt Truncation** | ✅ | ❌ |
| Structured Output | ✅ | ❌ |
| Guided Generation for Tool Calling | ✅ | ❌ |
| Prompt Caching* | ✅ | ❌ |
| Video Input | ❌ | ✅ |
| Conversation Context | ✅ | ✅ |
| System Prompt | ✅ | ✅ |
| Semantic Prompt Caching | ✅ | ❌ |

*Note: Feature availability may depend on model configuration and capabilities.

**Auto Prompt Truncation automatically drops old messages when conversation exceeds max_prompt_size.

## TESTING

To run local testing suites, you can use tox or pytest directly, but we recommend using tox.

### Testing locally with tox

Run all tests and evals:

```bash
uv run tox
```

Run source-based tests:

```bash
uv run tox -e dev
```

Run tests on built wheel:

```bash
uv run tox -e built
```

Run eval suite:

```bash
uv run tox -e eval
```

Run semantic cache tests:

```bash
uv run tox -e semantic-cache
```

### Testing locally with pytest

Run all tests:

```bash
make test
```

If you just want to run a single test, do it like this:

```bash
make test-setup # Install test dependencies
uv run pytest tests/test_main.py::test_load_model
```

### Troubleshooting

#### Cryptic error messages and/or failing `test_main.py::test_load_model` test

This typically indicates that the ARA module has crashed.

The ARA module then needs to be power-cycled. This applies to both the PCIe version and to the USB version.

In both cases, it is best to also restart the host.

Remember to remount the model drive, e.g.:

```bash
sudo mount /dev/sdb1 /usr/share/llm
```

## DEV COMMANDS
### Code Quality

1. Autoflake to remove unused imports:
```bash
uv run find src tests -name "*.py" -type f -exec autoflake --in-place --remove-all-unused-imports --remove-unused-variables {} \;
```

2. isort to sort imports:
```bash
uv run isort src/ tests/ --profile black
```
