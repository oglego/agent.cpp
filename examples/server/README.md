# Agent Server Example

Serve an agent over an **OpenAI-compatible HTTP API**. Any OpenAI client, UI or SDK (Open WebUI, Continue, LangChain, the `openai` Python package, `curl`...) can talk to it, and the agent's tools run **server-side**: the client just sees a model that can act.

```
client ──POST /v1/chat/completions──▶ agent-server ──▶ Agent loop ──▶ llama.cpp
                                                         │
                                                  tools (calculator, MCP)
```

## Building Blocks

### Agent Loop

Every request runs one full `Agent::run_loop`, so the model can call tools several times before the client sees an answer. The loop is capped by `--max-iterations` so a confused model cannot hold a slot forever.

### Callbacks

A per-slot `RequestHooks` callback connects the loop to the HTTP response and enforces the iteration cap. `ErrorRecoveryCallback` (from `examples/shared`) turns tool failures into results the model can see.

### Tools

The demo `CalculatorTool` is on by default (`--no-calculator` to disable). With `--mcp-url`, every tool of an [MCP](../mcp/README.md) server is added too (requires building with `-DAGENT_CPP_BUILD_MCP=ON`).

## Building

> [!IMPORTANT]
> Check the [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) for CMake flags for your hardware.

```bash
cd examples/server

git -C ../.. submodule update --init --recursive

# add -DAGENT_CPP_BUILD_MCP=ON to enable --mcp-url (requires OpenSSL)
cmake -B build
cmake --build build -j$(nproc)
```

## Running

```bash
./build/agent-server -m granite-4.0-micro-Q8_0.gguf
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 1234 * 5678?"}]}'
```

Add `"stream": true` for server-sent events. In Open WebUI, add an OpenAI connection with base URL `http://127.0.0.1:8080/v1` (any API key unless you set `--api-key`).

| Flag | Description |
|------|-------------|
| `-m <path>` | GGUF model file (required) |
| `--host`, `--port` | Bind address (default `127.0.0.1:8080`) |
| `--parallel <n>` | Concurrent slots, each with its own KV cache (default 1) |
| `--ctx <n>` | Context size **per slot** (default 10240) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` (or set `AGENT_SERVER_API_KEY`, which keeps the key out of `ps`) |
| `--system <text>` | System prompt |
| `--mcp-url <url>` | Add the tools of an MCP server |
| `--max-iterations <n>` | Model calls per request (default 8) |
| `--max-queue <n>` | Requests allowed to wait for a slot (default 16); further requests get HTTP 503 with `Retry-After` |
| `--queue-timeout <s>` | Seconds a request waits for a slot before HTTP 503 (default 60) |
| `--max-tool-output <n>` | Truncate each tool result to `n` bytes so it cannot overflow the context (default 8192, `0` = unlimited) |
| `--stream-all` | Stream every turn and tool result, not just the final answer |

Endpoints: `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`.

## How it works

**Slots.** All slots share one set of model weights (`Model::create_with_weights`), so `--parallel 4` costs four KV caches, not four models. A request takes a free slot or waits for one. Each slot remembers the conversation its KV cache was built from, and a follow-up request is routed to the free slot that shares the longest message prefix with it, so only the new messages need processing. Unrelated conversations take the longest-idle slot instead of evicting a warm one.

**Stateless API.** OpenAI clients resend the whole history each time. The server rebuilds the conversation per request and returns only the final answer; the intermediate tool calls are not part of the client's history. Client `tools` are ignored: the server owns the toolset. Client `system` messages are merged with `--system` into one system message.

**Streaming.** By default only the final answer is streamed. Whether a turn is a tool call is only known once the model finished it, so a turn is held back until then and the answer arrives in one delta (the connection is kept alive meanwhile). With `--stream-all`, every token streams live, including raw tool-call text, followed by `[tool name -> result]` markers.

**Disconnects.** If a client goes away (streaming or not), generation is aborted and the slot is freed.

**Overload.** Waiting requests are bounded by `--max-queue` and `--queue-timeout`, and a few worker threads are reserved so `/health` and `/v1/models` stay responsive while all slots are busy.

**Supported request fields.** `messages` (text only; the last one must be a `user` message) and `stream`. Sampling parameters (`temperature`, `max_tokens`, `stop`, ...), `tools` and `usage` accounting are not implemented yet; unknown fields are ignored.

## Testing

```bash
cd ../..  # From examples/server, go to the project root
git submodule update --init --recursive

cmake -S . -B build -DAGENT_CPP_BUILD_TESTS=ON
cmake --build build --target test_server --parallel
ctest --test-dir build -R '^ServerTests$' --output-on-failure
```

## Security

The server binds to `127.0.0.1` by default. `POST /v1/chat/completions` requires `Content-Type: application/json`, and while bound to a loopback address only loopback `Host` headers are accepted. Together these stop web pages open in your browser from driving the agent (cross-site requests and DNS rebinding). Request bodies are limited to 4 MiB. Tools run with the server's privileges, so think before adding powerful ones (do not expose the [shell](../shell/README.md) tool over a network) and set `--api-key` if you bind to anything but localhost. There is no TLS; put a reverse proxy in front for remote use.
