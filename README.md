# Muse Gateway

Run Codex or Claude Code against your own Muse account, using [muse-sdk](https://github.com/blhsing/muse-sdk) for direct sign-in and native communication.

## Install and run

Install Python 3.10+ and Git. With [uv](https://docs.astral.sh/uv/):

```sh
uv tool install git+https://github.com/blhsing/muse-gateway.git
muse-gateway login --profile personal
muse-gateway codex
```

Or, with Claude Code already installed:

```sh
muse-gateway claude
```

The launchers start a loopback-only gateway, set process-scoped provider configuration, run the existing client, and shut down the gateway when the client exits. Pass client arguments after `--`, for example `muse-gateway codex -- exec "List the files in this directory"`. Use `--profile personal` before the separator to select a particular account. With multiple signed-in profiles, the gateway uses available quota and maintains conversation affinity.

You can also install with `python -m pip install git+https://github.com/blhsing/muse-gateway.git`.

## Run a shared local endpoint

```sh
muse-gateway serve --port 8765
muse-gateway setup codex
muse-gateway setup claude
```

The setup commands display the provider configuration for the running gateway. Use the value from `muse-gateway token` as the local API credential. The service binds exclusively to 127.0.0.1 and exposes:

- `GET /v1/models`
- `POST /v1/responses` (OpenAI Responses)
- `POST /v1/responses/compact`
- `POST /v1/messages` (Anthropic Messages)
- `POST /v1/messages/count_tokens`

Use model `muse-spark-1.3` with the HTTP Responses or Messages wire protocol. HTTP streaming uses SSE. Codex is configured for HTTP instead of WebSocket transport. Reasoning effort supports low, medium, high, xhigh, and max. Usage counts are local estimates. Native Muse requests stay in a profile-specific side conversation when the caller transcript is a verified continuation. The SDK coordinates account-wide effort changes with active turns. Compatible requests may share the same profile concurrently.

With an explicit effort, the gateway tries eligible profiles whose root and subagent already match. Conversation affinity, quota and turn count break ties. If a switch is necessary, the least recently used available profile goes first. Recency is tracked per gateway process from the time a turn reserves a profile. Unused profiles come first.

While the local server runs, it reads each available profile’s native reasoning settings once per minute to keep the connection ready. These reads send no prompt, perform no configuration write and leave recency unchanged. They can wake an idle VM and use network resources. Profiles in backoff or with known exhausted quota are skipped.

For diagnostics, include `"muse_timing": true` in a Messages or Responses request. The final `usage.muse_timing` includes milliseconds for account and effort coordination, session setup, send acknowledgement, history reads and remaining upstream wait. The wait includes detection and handling time. Muse can generate during history reads, so these measurements cannot isolate server compute. A live completion can wake the history reader early. Structured output still requires validation against history.

The gateway returns caller tool calls as protocol items; your Codex or Claude client executes them according to its own permissions. A tool-enabled reply must contain either validated tool calls or an explicit final outcome. For requests without tools, the gateway waits for an explicit final outcome and emits just the answer. This buffers text until validation so interim updates cannot corrupt structured output. Invalid replies receive one recovery attempt before the gateway reports failure.

Desktop clients have separate provider configuration. Claude Desktop's third-party-provider mode can use a compatible Messages gateway when supported by the installed client and its configuration. This initial release provides launchers for the command-line clients; Desktop setup and validation are pending. Existing application authentication, settings and projects are preserved.

## Native web search

Muse Spark 1.3 supports native web search. Offer `{"type":"web_search"}` in `tools` for `/v1/responses` or `{"type":"web_search_20250305","name":"web_search"}` for `/v1/messages`. Muse decides when to search. Caller-defined functions named `web_search` still run in the client.

Both APIs preserve source links. Responses adds `url_citation` annotations for native `external_link` cards. Inline links may have no annotations.

The gateway skips native search integration for `tool_choice: "none"`, cache-only requests, domain filters, location constraints and usage limits.

## Development

```sh
uv sync
uv run python -m unittest discover -s tests -v
```

Muse Gateway is an independent integration with Muse. It uses your own signed-in account; availability and quota limits are determined by Muse. See [muse-sdk](https://github.com/blhsing/muse-sdk) for direct authentication and native API details.
