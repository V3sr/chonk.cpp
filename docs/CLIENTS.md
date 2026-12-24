# Connect a client to chonk.cpp

## Start the server

```bash
chonk run nemochonk --port 8080              # v2.3.0 and later: downloads the model if needed
chonk -m MODEL.gguf --preset auto --port 8080  # a GGUF file that you already have
```

From a Linux source checkout, use `python chonk_launch.py --bin-dir llama_src/build/bin` instead of `chonk` (or `python chonk_launch.py` when `llama-server` is already on `PATH`). `chonk run` and `chonk serve` print the client URLs and the exact context size when they start.

| API | Base URL | Clients on this page |
|---|---|---|
| OpenAI | `http://127.0.0.1:8080/v1` | Cline, Roo Code, OpenCode, Continue, Open WebUI |
| Anthropic | `http://127.0.0.1:8080` | Claude Code |

The server does not check the API key unless you set one, so `chonk` is only a placeholder. The server also accepts any model name.

The launcher can print the settings for four clients without starting a server:

```bash
chonk clients claude-code --port 8080 -c 65536
chonk clients cline
chonk clients openwebui
chonk clients openai
```

Without `-c`, `chonk clients claude-code` asks the server on that port for its context size. The output uses `export` on Linux and `$env:` (PowerShell) on Windows. `--os linux` or `--os windows` selects one. The equivalent launcher flag is `--print-client-config NAME`, which also works together with `--print-cmd`, `--dry-run` and `--json`.

## Claude Code

bash or zsh:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=chonk
export ANTHROPIC_MODEL=chonk
export ANTHROPIC_DEFAULT_HAIKU_MODEL=chonk
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
claude
```

PowerShell 5.1 or newer:

```powershell
$env:ANTHROPIC_BASE_URL = 'http://127.0.0.1:8080'
$env:ANTHROPIC_API_KEY = 'chonk'
$env:ANTHROPIC_MODEL = 'chonk'
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = 'chonk'
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = '32768'
claude
```

- `CLAUDE_CODE_MAX_CONTEXT_TOKENS` must match the `-c` value of the server, or `-c` divided by `-np` with more than one slot. Claude Code does not know the context size of a local model, so without this value it can send more than the server accepts. `--preset auto` picks the context for your GPU, and `chonk run` prints the number to use.
- The URL has no `/v1`. Claude Code uses the Anthropic API and adds `/v1/messages` itself. The server also has `/v1/messages/count_tokens`, so no proxy is needed.
- Claude Code asks once whether to use the API key from your environment. Answer yes.
- Coding agents send long system prompts and tool definitions, so the default context of a small card can be too short. `--preset long-ctx` picks a larger one, and `-c` sets an exact size.

**What we checked:** the two routes exist in the server source, and tests check the printed settings. We have not yet run a full Claude Code session against a chonk.cpp server on a GPU, so tool use and long sessions are not verified.

## Cline and Roo Code

In the extension settings in VS Code, enter:

| Field | Value |
|---|---|
| API Provider | OpenAI Compatible |
| Base URL | `http://127.0.0.1:8080/v1` |
| API Key | `chonk` |
| Model ID | `chonk`, or the printed ID |

Set the context window to the `-c` value of the server.

## OpenCode

Add a provider to `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "chonk": {
      "name": "chonk.cpp",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "chonk" },
      "models": {
        "chonk": { "name": "chonk.cpp", "modelID": "chonk", "limit": { "context": 32768, "output": 8192 } }
      }
    }
  }
}
```

Set `limit.context` to the `-c` value of the server.

## Continue

Add the model to `~/.continue/config.yaml`:

```yaml
name: chonk
version: 1.0.0
schema: v1
models:
  - name: chonk.cpp
    provider: openai
    model: chonk
    apiBase: http://127.0.0.1:8080/v1
    apiKey: chonk
    defaultCompletionOptions:
      contextLength: 32768
    capabilities:
      - tool_use
```

Set `contextLength` to the `-c` value of the server.

## Open WebUI

```bash
export OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=chonk
export ENABLE_TITLE_GENERATION=False
export ENABLE_TAGS_GENERATION=False
export ENABLE_FOLLOW_UP_GENERATION=False
export ENABLE_AUTOCOMPLETE_GENERATION=False
open-webui serve
```

The four `ENABLE_*` switches stop Open WebUI from sending extra requests for chat titles, tags, follow-up questions and autocomplete. On a server with one slot, those requests wait in the same queue as your chat.

Open WebUI saves these values on its first start and then ignores the variables. If it has run before, add the URL as an OpenAI connection and turn the four features off in its admin settings.

If Open WebUI runs in Docker, `127.0.0.1` is the container itself. Use `http://host.docker.internal:8080/v1`, and start the server with `--host 0.0.0.0`. On Linux, also pass `--add-host=host.docker.internal:host-gateway` to `docker run`.

## Other OpenAI clients

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=chonk
export OPENAI_MODEL=chonk
```

The official OpenAI SDKs read the first two variables. To check the connection, run `curl http://127.0.0.1:8080/v1/models`.

## WSL2

Update the NVIDIA driver in Windows. Do not install a Linux NVIDIA driver inside WSL2, because it replaces the driver files that Windows provides. Run `nvidia-smi` in WSL2 to check that the GPU is visible.

## Access from other machines

`--host 0.0.0.0` makes the server reachable from your network. Set `LLAMA_API_KEY` before you start it, and use that key in the client instead of `chonk`.
