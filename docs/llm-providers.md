# LLM providers

FinVigil's LLM client (`src/finvigil/llm.py`) calls any OpenAI-compatible `/chat/completions` endpoint. The LLM writes narrative text only. The risk score always comes from the XGBoost model.

Settings come from environment variables with the `FINVIGIL_` prefix, or from a `.env` file.

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `FINVIGIL_LLM_PROVIDER` | `ollama` | One of `offline`, `ollama`, `deepseek`, `qwen`, `azure` |
| `FINVIGIL_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible base URL |
| `FINVIGIL_LLM_MODEL` | `qwen2.5:7b` | Model ID sent to the endpoint |
| `FINVIGIL_LLM_API_KEY` | empty | Sent as a Bearer token when set |
| `FINVIGIL_LLM_TIMEOUT_SECONDS` | `30.0` | Request timeout |

## Offline

```bash
export FINVIGIL_LLM_PROVIDER=offline
```

No network call is made. FinVigil returns deterministic text and estimates the token counts. The test fixture sets this mode, but `test_real_subprocess_restart_checkpoint_durability_and_idempotency` starts new processes that read the settings again. Export the variable before `pytest` to keep those offline too.

## Local model with Ollama

```bash
ollama pull qwen2.5:7b        # or: ollama pull deepseek-r1:8b
export FINVIGIL_LLM_PROVIDER=ollama
export FINVIGIL_LLM_BASE_URL=http://localhost:11434/v1
export FINVIGIL_LLM_MODEL=qwen2.5:7b
```

## Hosted OpenAI-compatible endpoints

```bash
# DeepSeek
export FINVIGIL_LLM_PROVIDER=deepseek
export FINVIGIL_LLM_BASE_URL=https://api.deepseek.com/v1
export FINVIGIL_LLM_MODEL=deepseek-chat
export FINVIGIL_LLM_API_KEY=your_api_key_here

# Alibaba Cloud Qwen (DashScope compatible mode)
export FINVIGIL_LLM_PROVIDER=qwen
export FINVIGIL_LLM_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1
export FINVIGIL_LLM_MODEL=qwen-plus
export FINVIGIL_LLM_API_KEY=your_api_key_here
```

Hosted endpoints need your own account and spend your quota.

## Behaviour to know

- **Reasoning text.** The client strips a `<think>...</think>` block, such as DeepSeek-R1 emits, out of the answer and stores it separately. It also reads a `reasoning_content` field when the response has one. Tested by `test_deepseek_r1_think_tag_extraction`.
- **Reply length.** Each call asks for at most 280 output tokens, at temperature 0 by default.
- **Silent fallback.** If a call fails for any reason, the client returns the deterministic fallback text. The model name then ends in `-fallback` and `is_live_call` is false. `test_llm_mock_provider` covers a normal answer and a 503 with a fake HTTP transport. No test calls a live endpoint.
- **Token counts.** The client uses the provider's `usage` numbers when they are present. Otherwise it uses a regex estimate.
- **`azure`.** The provider setting accepts `azure`, but the client has no Azure-specific code. It is sent the same OpenAI-compatible request.
