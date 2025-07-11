# Kinara OpenAI-Compatible Server API Documentation

This document describes the API endpoints for the OpenAI-compatible server for LLMs running on Kinara NPU.

## Base URL

```
http://{host}:{port}
```

## Authentication

Currently, no authentication is required for API access.

## API Endpoints

### 1. List All Models

Get a list of all available models.

**Endpoint:** `GET /v1/models`

**Response:**
```json
{
  "data": [
    {
      "id": "model-name",
      "description": "Model description",
      "ready": true
    }
  ]
}
```

**Status Codes:**
- `200 OK` - Success

**Example:**
```bash
curl -X GET http://localhost:8000/v1/models
```

---

### 2. Get Model Details

Get information about a specific model.

**Endpoint:** `GET /v1/models/{model_name}`

**Path Parameters:**
- `model_name` (string, required) - The name of the model

**Response:**
```json
{
  "data": {
    "id": "model-name",
    "description": "Model description",
    "ready": true
  }
}
```

**Status Codes:**
- `200 OK` - Success
- `404 Not Found` - Model not found

**Example:**
```bash
curl -X GET http://localhost:8000/v1/models/qwen2_5-7b
```

---

### 3. Add Model

Load a new model or update existing model configuration.

**Endpoint:** `POST /v1/models`

**Request Body Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `name` | string | Yes | Model name |
| `model_path` | string | No | Path to the model files |
| `tool_calling` | string | No | Tool calling mode. See below for valid values |
| `config` | object | No | Model-specific configuration |

**Tool Calling Modes:**
- `"native"` - Use model's built-in tool calling capabilities
- `"non-native"` - Use prompt-based tool calling (for models without native support)
- `"none"` - Disable tool calling completely

**Request Body Example:**
```json
{
  "name": "model-name",
  "model_path": "/path/to/model",
  "tool_calling": "native",
  "config": {}
}
```

**Response:**
```json
{
  "detail": "Loading in progress." | "Already loaded."
}
```

**Status Codes:**
- `201 Created` - Model already loaded
- `202 Accepted` - Model loading initiated
- `422 Unprocessable Entity` - Invalid request

**Example:**
```bash
curl -X POST http://localhost:8000/v1/models \
  -H "Content-Type: application/json" \
  -d '{
    "name": "qwen2_5-7b",
    "model_path": "/models/qwen2_5-7b",
    "tool_calling": "native"
  }'
```

---

### 4. Remove Model

Unload and remove a model from the server.

**Endpoint:** `DELETE /v1/models/{model_name}`

**Path Parameters:**
- `model_name` (string, required) - The name of the model to remove

**Status Codes:**
- `200 OK` - Model successfully removed
- `404 Not Found` - Model not found
- `500 Internal Server Error` - Could not delete model

**Example:**
```bash
curl -X DELETE http://localhost:8000/v1/models/qwen2_5-7b
```

---

### 5. Chat Completions

Generate chat completions using a specified model (OpenAI-compatible endpoint).

**Endpoint:** `POST /v1/chat/completions`

**Request Body Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `model` | string | Yes | ID of the model to use |
| `messages` | array | Yes | Array of message objects |
| `tools` | array | No | Available tools for function calling |

**Message Object Structure:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `role` | string | Yes | Role of the message author (`system`, `user`, `assistant`) |
| `content` | string | Yes | Content of the message |

**Tool Object Structure:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `type` | string | Yes | Type of tool (currently only `function` supported) |
| `function` | object | Yes | Function definition object |

**Function Object Structure:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | Yes | Name of the function |
| `description` | string | Yes | Description of what the function does |
| `parameters` | object | Yes | JSON Schema object describing the function parameters |

**Request Body Example:**
```json
{
  "model": "model-name",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user",
      "content": "Hello, how are you?"
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {
              "type": "string",
              "description": "The city and state, e.g. San Francisco, CA"
            }
          },
          "required": ["location"]
        }
      }
    }
  ]
}
```

**Response (Standard):**
```json
{
  "id": "chatcmpl-{uuid}",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "I'm doing well, thank you! How can I help you today?"
      }
    }
  ]
}
```

**Response (With Tool Calls):**
```json
{
  "id": "chatcmpl-{uuid}",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [
          {
            "function": {
              "name": "get_weather",
              "arguments": {
                "location": "San Francisco, CA"
              }
            }
          }
        ]
      }
    }
  ]
}
```

**Status Codes:**
- `200 OK` - Success
- `404 Not Found` - Model not found
- `422 Unprocessable Entity` - Invalid request format
- `503 Service Unavailable` - Model is still loading

**Example:**
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2_5-7b",
    "messages": [
      {"role": "user", "content": "What is the capital of France?"}
    ],
  }'
```

---

### 6. Get Model Metrics

Retrieve performance metrics for a specific model.

**Endpoint:** `GET /metrics/`

**Query Parameters:**
- `model_name` (string, required) - The name of the model

**Response:**
```json
{
  "model-name": {
    "llm_load_duration": 42.5,
    "llm_first_infer_duration": 23.4,
    "llm_prompt_evaluation_duration": 4096,
    "llm_generate_next_token_duration": 1234,
    "llm_token_generation_time": 42.5,
    "llm_average_token_per_second": 23.4,
    "input_token_num": 4096,
    "generated_token_num": 480
  }
}
```

**Status Codes:**
- `200 OK` - Success
- `404 Not Found` - Model not found

**Example:**
```bash
curl -X GET "http://localhost:8000/metrics/?model_name=qwen2_5-7b"
```

---

### 7. Update Model Parameters

Update runtime parameters for a loaded model.

**Endpoint:** `POST /params`

**Important:** You must provide either `params` OR `post_processing_strategy`, but not both.

**Request Body Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `model_name` | string | Yes | Name of the model to update |
| `params` | object | No | Model parameters to update (mutually exclusive with `post_processing_strategy`) |
| `post_processing_strategy` | string | No | Post-processing strategy (mutually exclusive with `params`) |

**Available Parameters (for `params` object):**

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `temperature` | float | - | 0.0-2.0 | Controls randomness in generation |
| `top_p` | float | - | 0.0-1.0 | Nucleus sampling parameter |
| `top_k` | integer | - | ≥0 | Top-k sampling parameter |
| `generate_max_tokens` | integer | 512 | ≥1 | Maximum number of tokens to generate |
| `n_ctx` | integer | 2048 | - | Context window size |
| `seed` | integer | 42 | - | Random seed for reproducible generation |
| `repeat_penalty` | float | 1.12 | ≥0.0 | Penalty for repeating tokens |
| `repeat_last_n` | integer | 32 | - | Number of last tokens to consider for repeat penalty |
| `n_vocab` | integer | 152064 | - | Vocabulary size |
| `ngram_penalty` | integer | 10 | - | N-gram penalty |
| `target_token_post_mcp` | integer | 1 | 0-1 | Target token post MCP |
| `target_token_pre_mcp` | integer | 1 | 0-1 | Target token pre MCP |
| `target_prompt_post_mcp` | integer | 1 | 0-1 | Target prompt post MCP |
| `target_prompt_pre_mcp` | integer | 1 | 0-1 | Target prompt pre MCP |
| `is_model_specd` | integer | 0 | - | Whether model is specified |
| `frequency_penalty` | float | 1.12 | - | Penalty for token frequency |
| `suppress_penalty` | float | 100.0 | - | Suppression penalty |

**Post-Processing Strategies:**
- `"greedy"` - Always selects the token with highest probability (deterministic)
- `"sampling"` - Samples from the probability distribution (non-deterministic)

**Request Body Example (Update Parameters):**
```json
{
  "model_name": "model-name",
  "params": {
    "temperature": 0.8,
    "top_p": 0.95,
    "generate_max_tokens": 200,
    "repeat_penalty": 1.1
  }
}
```

**Request Body Example (Update Post-Processing Strategy):**
```json
{
  "model_name": "model-name",
  "post_processing_strategy": "greedy"
}
```

**Status Codes:**
- `200 OK` - Parameters updated successfully
- `404 Not Found` - Model not found
- `422 Unprocessable Entity` - Failed to update parameters or invalid request

**Example (Update Parameters):**
```bash
curl -X POST http://localhost:8000/params \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "qwen2_5-7b",
    "params": {
      "temperature": 0.9,
      "generate_max_tokens": 150
    }
  }'
```

**Example (Update Strategy):**
```bash
curl -X POST http://localhost:8000/params \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "qwen2_5-7b",
    "post_processing_strategy": "greedy"
  }'
```

---

## Error Responses

All error responses follow this format:

```json
{
  "detail": "Error message describing what went wrong"
}
```

For validation errors (422 status), the response may include more detailed information:

```json
{
  "detail": [
    {
      "loc": ["body", "field_name"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

## Model States

Models can be in the following states:

- **ready: true** - Model is loaded and ready to process requests
- **ready: false** - Model is currently loading or unavailable

## Notes

1. The `/v1/chat/completions` endpoint is designed to be compatible with OpenAI's API format
2. Model loading is asynchronous - use the `/v1/models/{model_name}` endpoint to check if a model is ready
3. Performance metrics are model-specific and may vary based on the implementation
4. When updating parameters with `/params`, you cannot mix parameter updates with strategy changes in the same request
5. Tool calling support requires the model to be loaded with appropriate `tool_calling` configuration

## Example Workflow

1. **Check available models:**
   ```bash
   curl http://localhost:8000/v1/models
   ```

2. **Load a new model:**
   ```bash
   curl -X POST http://localhost:8000/v1/models \
     -H "Content-Type: application/json" \
     -d '{"name": "qwen2_5-7b", "model_path": "/models/qwen2_5-7b"}'
   ```

3. **Wait for model to be ready:**
   ```bash
   # Check status until ready is true
   curl http://localhost:8000/v1/models/qwen2_5-7b
   ```

4. **Update model parameters:**
   ```bash
   curl -X POST http://localhost:8000/params \
     -H "Content-Type: application/json" \
     -d '{
       "model_name": "qwen2_5-7b",
       "params": {"temperature": 0.8}
     }'
   ```

5. **Generate a chat completion:**
   ```bash
   curl -X POST http://localhost:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen2_5-7b",
       "messages": [{"role": "user", "content": "Hello!"}]
     }'
   ```

6. **Check model performance:**
   ```bash
   curl "http://localhost:8000/metrics/?model_name=qwen2_5-7b"
   ```

7. **Use tool calling:**
   ```bash
   curl -X POST http://localhost:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen2_5-7b",
       "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
       "tools": [{
         "type": "function",
         "function": {
           "name": "get_weather",
           "description": "Get weather for a city",
           "parameters": {
             "type": "object",
             "properties": {
               "city": {"type": "string"}
             }
           }
         }
       }]
     }'
   ```
