# Connect a client to chonk.cpp

## Start the server

Choose one command to start the server.

```bash
chonk run nemochonk --port 8080                # download missing files
chonk -m MODEL.gguf --preset auto --port 8080  # use a local GGUF
```

From a Linux source checkout, replace `chonk` with `python3 chonk_launch.py --bin-dir llama_src/build/bin`. The launcher checks local build and bundle directories for `llama-server`. Use `--bin-dir` for any other location.

| API | Base URL | Clients on this page |
|---|---|---|
| OpenAI | `http://127.0.0.1:8080/v1` | Cursor, Cline, Roo Code, OpenCode, Continue, Open WebUI |
| Anthropic | `http://127.0.0.1:8080` | Claude Code, OpenClaw |

## Print settings with chonk connect

In a second terminal, choose the command for your client. It prints settings for the local server without editing any files.

```bash
chonk connect claude-code
chonk connect cursor
chonk connect openclaw
```

- For **Claude Code**, run the printed shell commands. Pass the server's `-c` and `-np` values to include the per-slot context limit.
- In **Cursor**, enter the printed OpenAI base URL, key and model name under Settings > Models. Use direct local mode so requests can reach loopback.
- For **OpenClaw**, merge the printed JSON into your config to set the Anthropic Messages provider and default model.

Use `--port` and `--model` if the server uses a different port or model ID. Replace the placeholder key (`chonk-local` for `chonk connect`, `chonk` in the examples below) with your server's `LLAMA_API_KEY` if configured.

## Set the context per slot

Use the context printed by `chonk run` or `chonk serve`. Each client gets the total context (`-c`) divided by the number of slots (`-np`). For example, `-c 65536 -np 2` gives each client 32,768 tokens. Include both values when printing settings for a multi-slot server.

CUDA's `--preset long-ctx` increases the context budget for long system prompts and tool definitions. Vulkan uses static layer placement, so all presets start at 8,192 total tokens, including `long-ctx`. The launcher allows at least 512 tokens per slot, subject to the model's trained context limit. Use `-c` to override the preset if you have enough memory.

Use `chonk clients` for additional clients or to detect the Claude Code context automatically.

```bash
chonk clients claude-code --port 8080 -c 65536 -np 2
chonk clients cline
chonk clients openwebui
chonk clients openai
```

Without `-c`, `chonk clients claude-code` asks the server on that port for its context size. The output uses `export` on Linux and `$env:` (PowerShell) on Windows. `--os linux` or `--os windows` selects one. The equivalent launcher flag is `--print-client-config NAME`, which also works together with `--print-cmd`, `--dry-run` and `--json`.

## Claude Code

For Bash or zsh, run `chonk clients claude-code -c 32768 --os linux`.

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_API_KEY=chonk
export ANTHROPIC_MODEL=chonk
export ANTHROPIC_DEFAULT_HAIKU_MODEL=chonk
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768
claude
```

For PowerShell 5.1 or newer, run `chonk clients claude-code -c 32768 --os windows`.

```powershell
$env:ANTHROPIC_BASE_URL = 'http://127.0.0.1:8080'
$env:ANTHROPIC_API_KEY = 'chonk'
$env:ANTHROPIC_MODEL = 'chonk'
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = 'chonk'
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = '32768'
claude
```

Set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the per-slot context (`-c` divided by `-np`). Claude Code can otherwise send more tokens than the server accepts. When prompted, allow it to use the key from your environment.

Leave `/v1` off the base URL. Claude Code adds `/v1/messages` itself. The server source also defines `/v1/messages/count_tokens`.

Tests check the printed settings. We have not yet run a full Claude Code session against a chonk.cpp server on a GPU. Tool use and long sessions remain unverified.

## Cline and Roo Code

In the extension settings in VS Code, enter:

| Field | Value |
|---|---|
| API Provider | OpenAI Compatible |
| Base URL | `http://127.0.0.1:8080/v1` |
| API Key | `chonk` |
| Model ID | `chonk`, or the printed ID |

Set the context window to the per-slot context (`-c` divided by `-np`).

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

Set `limit.context` to the per-slot context (`-c` divided by `-np`).

If you see a Jinja error about alternating roles, check the message history. Some chat templates, including NemoChonk's, reject two user turns in a row or a user turn immediately after a tool result.

Keep the `/v1` base URL above. Send the assistant's tool calls, the matching tool results, and the assistant's continuation in that order before the next user turn. If OpenCode sends them out of order, report the bug to OpenCode.

If you have a trusted template that allows this sequence, pass `--chat-template-file path/to/template.jinja` directly to `llama-server`.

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

Set `contextLength` to the per-slot context (`-c` divided by `-np`).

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

In Docker, `127.0.0.1` points to the container. Use `http://host.docker.internal:8080/v1` for a server on the host. On Linux, add `--add-host=host.docker.internal:host-gateway` to `docker run`.

Binding to `--host 0.0.0.0` exposes the server on all network interfaces. Set `LLAMA_API_KEY` on the host before starting the server, configure the same key in Open WebUI and restrict network access to trusted clients.

```bash
# On the host, with LLAMA_API_KEY already exported
chonk run nemochonk --host 0.0.0.0 --port 8080
```

## Other OpenAI clients

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=chonk
export OPENAI_MODEL=chonk
```

The official OpenAI SDKs read the first two variables. To check the connection, run `curl http://127.0.0.1:8080/v1/models`.

## WSL2

Update the NVIDIA driver in Windows. Do not install a Linux NVIDIA driver inside WSL2, because it replaces the driver files that Windows provides. Run `nvidia-smi` in WSL2 to check that the GPU is visible.
