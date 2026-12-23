# Connect a client to chonk.cpp

The launcher can print the settings for four clients:

```bash
python chonk_launch.py --print-client-config openwebui
python chonk_launch.py --print-client-config cline
python chonk_launch.py --print-client-config claude-code
python chonk_launch.py --print-client-config openai
```

This prints the settings and exits. It does not start the server or query the GPU. Pass the same `--host` and `--port` that you start the server with, and `-m` to use the model's filename as its ID. With `--dry-run` or `--json`, the settings are printed together with the launch plan.

The output uses `export` on Linux and `$env:` (PowerShell) on Windows. `--os linux` or `--os windows` selects one.

## Start the server

```bash
python chonk_launch.py --bin-dir ./build/bin -m MODEL.gguf --preset auto --port 8080
```

The server does not check the API key unless you set one, so the printed `chonk-local` is only a placeholder. The server also accepts any model name.

## Open WebUI

```bash
export OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=chonk-local
open-webui serve
```

Open WebUI saves these values on its first start and then ignores the variables. If it has run before, add the URL as an OpenAI connection in its admin settings.

If Open WebUI runs in Docker, `127.0.0.1` is the container itself. Use `http://host.docker.internal:8080/v1`, and start the server with `--host 0.0.0.0`. On Linux, also pass `--add-host=host.docker.internal:host-gateway` to `docker run`.

## Cline

In the Cline settings in VS Code, enter:

| Field | Value |
|---|---|
| API Provider | OpenAI Compatible |
| Base URL | `http://127.0.0.1:8080/v1` |
| API Key | `chonk-local` |
| Model ID | `chonk`, or the printed ID |

Set the context window to the `-c` value of the server.

## Claude Code

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=chonk-local
export ANTHROPIC_MODEL=chonk
export ANTHROPIC_DEFAULT_HAIKU_MODEL=chonk
claude
```

This URL has no `/v1`. Claude Code uses the Anthropic API and adds `/v1/messages` itself.

Coding agents send long system prompts and tool definitions, so the default context of a small card can be too short. `--preset long-ctx` picks a larger one, and `-c` sets an exact size.

## Other OpenAI clients

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=chonk-local
export OPENAI_MODEL=chonk
```

The official OpenAI SDKs read the first two variables. To check the connection, run `curl http://127.0.0.1:8080/v1/models`.

## Access from other machines

`--host 0.0.0.0` makes the server reachable from your network. Set `LLAMA_API_KEY` before you start it, and use that key in the client instead of `chonk-local`.
