# OpenAI Compatible server for LLMs running on i.MX devices with Kinara NPU

## Prerequisites
Tested on imx-image-full lf-6.6.36 on i.MX 8MP.

The Kinara Runtime SDK and the Kinara LLM Edge Studio must be installed on the board.

*Note:* It is highly recommended to use ssh instead of the serial port when running the uv commands.

## Instructions
1. Clone the repo on the board
2. Install uv:
```bash
python3 -m pip install uv
```
3. Download dependencies:
```bash
uv sync
```
4. If you want a model loaded at startup, ensure the server is configured to load at least one model. In config/server_config.json, write "enabled": true for
at least one model. For example, for qwen2_5-7b-float-int4:
```json
{
    "name": "qwen2_5-7b-float-int4",
    "description": "Qwen2.5 7B instance",
    "type": "text",
    "tool_calling": "native",
    "enabled": true
}
```
5. Start the server:
```bash
uv run uvicorn src.naf_connector.main:app --host 0.0.0.0 --port 8000
```
6. After server init, run the following command to check that the server is working:
```bash
curl -H 'Content-Type: application/json' -d '{ "model":"qwen2_5-7b-float-int4","messages":[{"role":"user", "content":"Who are you?"}]}' -X POST 0.0.0.0:8000/v1/chat/completions
```

Or, alternatively, by using pytest to check the functionality:
```bash
uv run pytest [-s]
```