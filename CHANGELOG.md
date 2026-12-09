# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Go's `Decide` asks the same typed questions as Python's `decide`.** It
  takes a `Binary`, `Label` or `Score` question per id, posts them to Jev
  (`spawnllm.Jev`) or OpenAI Decisions (`spawnllm.OpenAIDecisions`) in one
  request through the core's `decide_plan` and `decide_resolve` ops, and
  returns a `BinaryAnswer`, `LabelAnswer`, `ScoreAnswer` or `Refused` per id.
  The key comes from `TYPESAFE_API_KEY` or `OPENAI_API_KEY`, else the
  Keychain item `spawnllm key set` stores, and `TYPESAFE_BASE_URL` applies as
  it does in Python, so a Go program asks Jev with no Python or subprocess.
- **`spawnllm decide` asks typed questions from any shell.** It reads one JSON
  object on stdin, the `state` to judge and `questions` mapping each id to a
  `binary`, `label`, or `score` question's fields, and prints each answer as
  JSON with its type, probabilities, and confidence, so a tool with no Python
  packages can ask Jev through a subprocess. `--provider` picks `jev` or
  `openai` and `--timeout` caps the whole call; a missing key, a bad request,
  or a failed call exits 1 with the reason.
- **`TYPESAFE_BASE_URL` sends Jev decisions through a gateway.** With it set,
  `decide` posts to `<base>/v1/systemone` instead of TypeSafe's host, so a
  Sprites Connector can add the real key and the machine holds only a
  placeholder `TYPESAFE_API_KEY`. OpenAI Decisions is unchanged.
- **`decide` and `decide_sync` ask typed questions of TypeSafe Jev or OpenAI
  Decisions.** A `Binary`, `Label`, or `Score` question set runs unchanged
  on either provider (`JEV`, pinned to `jev-1.13.0`, or `OPENAI`, on
  `gpt-6-luna`), and every answer comes back in declared order: a
  `BinaryAnswer` with `p_yes`, a `LabelAnswer` or `ScoreAnswer` with
  per-option probabilities and a confidence, or `Refused` when OpenAI
  declines one question and answers the rest. The Rust core owns both wire
  mappings and the retry policy as the `decide_plan` and `decide_resolve`
  ops, pinned by 21 new golden vectors that include one recorded response
  from each provider. The policy retries 408, 429, 5xx, 529, and a lost
  connection, backing off from 0.5s to a 5s cap and honoring `retry-after`
  and `retry-after-ms`, but only while the retry fits inside the caller's
  `timeout`. A 401 or 422 raises `DecideError` on the first try. Each
  process keeps one keep-alive client, and a warm three-question Jev call
  measured 120 to 130 ms end to end from a Mac. Keys come from
  `TYPESAFE_API_KEY` or `OPENAI_API_KEY`. On macOS, an unset variable falls
  through to the Keychain item that `spawnllm key set jev` (or `openai`)
  writes from stdin, read at call time.
- **The OpenAI-compatible endpoint backend sets `reasoning_effort`.** A typed
  `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high` or `xhigh`)
  on the endpoint config goes into every `/chat/completions` request body,
  and leaving it unset sends nothing, as before. Python takes
  `OpenAiEndpointBackend(..., reasoning_effort="none")`, typed
  `TReasoningEffort`; Go takes `OpenAIOpts{ReasoningEffort:
  ReasoningEffortNone}`; Rust takes `OpenAiEndpoint { reasoning_effort:
  Some(ReasoningEffort::None), .. }`. Cerebras' `qwen-3.8-27b` reasons by
  default. For one 850-token rewrite prompt it spent a median 6,300
  reasoning tokens to produce 520 output tokens, 4.4s at p50 and 7.4s at p95
  over 12 calls. With `reasoning_effort: "none"` the same calls took 0.73s at
  p50 and 1.15s at p95. The Rust `OpenAiEndpoint` struct gains a public
  field, so a struct literal that names every field must add it.

### Changed
- **Python's `decide` reads the Keychain key once per process.** `api_key`
  keeps the key it read from the Keychain, so a long-lived process such as a
  hook worker no longer spends a `security` call, about 17 ms, on every
  decision. A 401 or 403 from the provider drops the kept key, and the next
  call reads the Keychain again; `spawnllm key set` replaces it in the
  process that ran it. The environment variable still wins over both.

### Fixed
- **The Go module runs in binaries signed with the hardened runtime.** It
  runs the core under wazero's interpreter rather than its compiler, which
  writes machine code into memory it maps executable; macOS kills a binary
  signed with the hardened runtime and no JIT entitlement on its first core
  call, with `SIGKILL (Code Signature Invalid)`. The core's ops are small JSON
  transforms: a `Decide` call's core work takes about 4 ms interpreted against
  under 1 ms compiled, and the first call is faster, 27 ms against 150 ms,
  since nothing is compiled first.
- **Every `claude -p` run starts light.** The core's Claude plan now sets
  `DISABLE_AUTOUPDATER` and thirteen other switches on every run, so a long
  call no longer starts the plugin auto-update pass partway through, and no
  run starts telemetry, error reporting, IDE auto-connect, claude.ai MCP
  connectors, bundled skills, file checkpointing, or native file watchers.
  The Python, Go, and Rust hosts inherit it through the plan, the Agent SDK
  backend merges the same map, and `ClaudeCliBackend.light_env()` returns it
  for callers that launch `claude` themselves. A `RunSpec.env` entry still
  overrides any of them.
- **Isolated Claude runs read the macOS Keychain before
  `~/.claude/.credentials.json`.** Claude Code reads its Keychain item first
  and the plaintext file only when the item is missing; every host read them
  the other way round, so a stale file shadowed the live login and runs
  failed with `Failed to authenticate: OAuth token revoked`. A run whose
  token the CLI rejects now retries once per remaining source and skips that
  token for the rest of the process. The new `claude_auth_rejected` core op
  recognizes the rejection, and `claude_isolation_seed` takes an ordered
  `credentials_json` list plus `rejected_tokens`.

### Security
- **The Go module builds with go1.26.11.** It fixes the standard library `net/http`
  vulnerability govulncheck reports in go1.26.10, which failed CI's `vuln` job.

## [0.13.4] - 2026-09-17

### Security
- **Isolated `claude` runs no longer write the claude.ai token to disk.** The
  isolation seed copied the whole Keychain credential into a
  `.credentials.json` under the per-process `CLAUDE_CONFIG_DIR`, and every
  host removed that dir only at process exit, so a parent killed by a signal
  (a hook host at Claude Code's hook timeout, an `os._exit`) left the token
  copy behind; one machine held 77 such dirs. Claude Code also migrated each
  seeded file into a Keychain item named after the throwaway dir, and those
  outlived the run too. The core's `claude_isolation_seed` now hands the
  access token back as an `env` map, `CLAUDE_CODE_OAUTH_TOKEN`, that every
  host sets on the child, and seeds only the account pointer; nothing secret
  touches the filesystem, a leaked dir holds no credential, and the child
  stores nothing in the Keychain. A `CLAUDE_CODE_OAUTH_TOKEN` already set
  on the host process outranks the stored credential, as it does in Claude
  Code, so the seed reads no credential source and the child inherits it.
  The Python host resolves the token on every run rather than once per
  process, so a renewed Keychain token reaches the next run of a long-lived
  backend. Claude Code authenticates from that variable without refreshing
  it, so a run started after the Keychain's access token expired fails with
  its `401 OAuth access token is invalid` instead of refreshing; any Claude
  Code session on the machine keeps the Keychain token current.

## [0.13.3] - 2026-09-17

### Fixed
- **Isolated `claude` runs from the default config home find the Keychain
  token again.** With `CLAUDE_CONFIG_DIR` unset, Claude Code stores the
  claude.ai token under the bare `Claude Code-credentials` Keychain item and
  suffixes the name with `-<sha256(CLAUDE_CONFIG_DIR)[:8]>` only when the
  variable is set, even when it names the default path. The isolation seed
  looked up the suffixed name for the default home too, so on a machine with
  no `~/.claude/.credentials.json` file every isolated run started without a
  token and failed with `Not logged in · Please run /login`. The core now
  hands the bare name to the host for the default home and the suffixed one
  for a set `CLAUDE_CONFIG_DIR`.
- **The isolated config dir and its credentials file are owner-only from the
  moment they exist.** The Rust host created the temp dir with the process
  umask (0755 under the usual 022) and every seeded file at 0644, wrote the
  token, and only then chmodded it to 0600, so another local user on a shared
  tmp could read the token in that window, and a run killed inside it left
  the file readable. The Python host wrote the file before its chmod too. Both
  now create the dir 0700 and each file with its final mode, `O_EXCL`, before
  writing a byte; the Go host already did.
- **The Keychain service name follows Claude Code 2.1.274's rule exactly.**
  The core trimmed trailing slashes before hashing `CLAUDE_CONFIG_DIR`, but
  Claude Code hashes the NFC form of the variable exactly as set, so `/x/`
  named a different item than Claude Code wrote and the run started without
  a token. The digest now covers the value as set, NFC-normalized; only the
  filesystem paths joined under it are trimmed. A defined
  `CLAUDE_SECURESTORAGE_CONFIG_DIR` takes over both the credentials file
  location and the digest (empty means the default home and the bare item),
  and a set `CLAUDE_CODE_CUSTOM_OAUTH_URL` selects the
  `Claude Code-custom-oauth-credentials` items, as they do in Claude Code.
  An empty `CLAUDE_CONFIG_DIR` reads the bare item, as an unset one does.

## [0.13.2] - 2026-09-14

### Fixed
- **The codex `small` and `medium` tiers run under a ChatGPT sign-in.** Both
  resolved to `gpt-5.4-mini`, which codex rejects on every call when signed in
  with a ChatGPT account: `The 'gpt-5.4-mini' model is not supported when using
  Codex with a ChatGPT account.` They now resolve to `gpt-5.6-luna:low` and
  `gpt-5.6-luna:medium`. `gpt-5.6-luna` is in the model list codex fetches for a
  ChatGPT account and in the catalog bundled with the CLI for API-key auth, and
  both mark it `supported_in_api`. `large` stays `gpt-5.5:medium`.

## [0.13.1] - 2026-09-14

### Fixed
- **A permanent CLI error no longer retries because the echoed prompt contains a
  three-digit number.** The retry policy matched any bare `5xx`, `overloaded`,
  or `rate limit` anywhere in the error message, and `codex` echoes the prompt
  into stderr ahead of its error line. A prompt mentioning "512 MiB" made
  codex's `status: 400` "model is not supported" error look transient, so every
  call burned about 137s of backoff before failing. The policy now reads only
  the error message's last non-empty line, the line where `codex` prints
  `ERROR: ...` and `claude` prints `API Error: ...`, and counts a 5xx only in
  a status position, such as `"status":503`, `last status: 502`, `API Error: 500`, or
  an HTTP backend's `exited 503:` header. A 4xx is never transient.

## [0.13.0] - 2026-09-02

### Fixed
- **A newline-free stderr blob past 64 KiB no longer crashes a CLI-backed run.**
  `_tee_stderr` drained stderr with `async for`, which uses
  `StreamReader.readline` and caps a line at 64 KiB — a longer newline-free
  write from the child (e.g. `claude` emitting a large single-line diagnostic)
  raised `LimitOverrunError` mid-drain and took down the whole call. It now
  reads in fixed 64 KiB chunks, so stderr of any size and line length is
  captured whole. This mirrors the file-backed stdout fix that already dodges
  the same 64 KiB pipe boundary.

### Changed
- **Claude runs no longer inherit the host's user settings, and that is a default
  change.** `claude -p` loads `user`, `project`, and `local` settings unless told
  otherwise, which handed every spawned session the caller's hooks. On a machine
  with a real hook stack those hooks dominate the call. A one-word prompt to
  `claude-haiku-4-5` measured 63s with the host's hooks against 6s without, and
  the session exited printing `SessionEnd hook … failed`. Non-isolated runs now
  plan `--setting-sources project`; isolated runs keep the `--setting-sources ""`
  they already passed. The new `ClaudeConfig.setting_sources` (Go
  `SettingSources`) names the sources instead, on isolated runs too. Pass
  `("user", "project", "local")` to restore what non-isolated runs did before, or
  `()` to load none. `--settings` is no substitute, because settings merge: a
  `{"hooks":{}}` payload leaves the inherited hooks in place.

## [0.12.0] - 2026-07-28

### Changed
- **The Apple backend no longer needs the `apple` extra, `apple-fm-sdk`, or
  Xcode.** A prebuilt Swift sidecar ships inside the macOS platform wheel
  (`macosx_26_0_arm64`), so installing spawnllm on an Apple-Intelligence-capable
  Mac carries the backend with no extra, no compiler, and no network fetch at
  runtime — `uvx spawnllm` now reaches it too, where the sdist previously
  compiled a Swift package into every ephemeral environment. Linux and
  pre-macOS-26 machines get the pure-Python `py3-none-any` wheel and report the
  backend as not installed, exactly as before.

### Added
- Structured output on the Apple backend now enforces schema constraints
  during generation: the sidecar compiles `minimum`/`maximum`,
  `minItems`/`maxItems`, and string-valued `enum` into the framework's native
  constraints exactly (a non-string `enum` such as `Literal[1, 2]` fails the
  call before generation rather than dropping the constraint), and compiles
  `pattern` — stripped entirely in 0.11.0 — into a shape
  constraint covering length, separators, and character families, widening the
  bracket character classes Apple's decoder rejects to the narrowest escape it
  accepts (`^[A-Z]{3}-\d{4}$` decodes as `\w{3}-\d{4}`, measured at full
  extraction accuracy). pydantic remains the exact validator: a value that
  fits the widened shape but violates the regex raises `ValidationError`.
- The Go module and Rust crate gain the Apple backend. Previously the one
  in-process, Python-only backend, it is now an ordinary CLI-style provider
  planned by the shared core, so all three hosts drive Apple's on-device
  Foundation Models through the same sidecar. With no wheel to carry the
  binary, both hosts embed a binrun descriptor pinning the sidecar release
  build's version, size, and sha256: when `spawnllm-apple` is not on `PATH`,
  the host hands the descriptor to `binrun`, which fetches the archive from
  the GitHub release, verifies it against the pinned digest, caches it, and
  runs it. binrun is the one prerequisite — `brew install yasyf/tap/binrun`,
  or `go install github.com/yasyf/binrun/cmd/binrun@latest` — and without it
  the backend reports not installed. The platform requirement is Python's,
  unchanged: macOS 26+ on Apple Silicon with Apple Intelligence enabled.
- The backend behaves the same in all three hosts. Auto-selection skips it
  unless the request asks for the `small` tier, since the device hosts one
  small model; off macOS every host reports it not installed rather than
  fetching a binary the platform cannot run; and the `AppleConfig` sampling
  combinations Python has always rejected — `sampling_top`,
  `sampling_probability_threshold`, or `sampling_seed` set without
  `sampling="random"`, and `sampling_top` set together with
  `sampling_probability_threshold` — are now rejected by the shared core, so Go
  and Rust refuse them with the message Python raises.

### Fixed
- `AppleConfig.sampling_seed` is honored: a fixed seed now reproduces the same
  generation run over run. The old backend dropped the seed in `apple-fm-sdk`'s
  C bridge, so seeded runs still sampled freely; the sidecar calls Swift's
  `SamplingMode` directly. A negative seed now raises `ValueError` — the
  framework takes a `UInt64`.
- Concurrent Apple runs no longer contend: each request is its own sidecar
  subprocess with no shared session lock, so parallel `asyncio.gather` calls
  all succeed where the in-process SDK raised `ConcurrentRequestsError`.

### Removed
- The `apple` extra and the `apple-fm-sdk` dependency.

## [0.11.0] - 2026-07-27

### Added
- `AppleBackend` (`apple`): an in-process backend over Apple's on-device
  Foundation Models framework, via the optional `apple-fm-sdk` package
  (`uv pip install 'spawnllm[apple]'`). No credential, no network, no model
  download — generation runs against the model Apple Intelligence keeps
  resident on the device, so it needs macOS 26+ on Apple Silicon with Apple
  Intelligence enabled; the SDK is sdist-only and compiles a Swift dylib at
  install time, and its build backend rejects the Command Line Tools, so
  installing needs full Xcode 26+. Auto-selection tries it last, after every
  CLI backend, and only for `model="small"` — `medium`, `large`, a concrete
  provider model id, or no model never reach it automatically; an explicit
  `backend=AppleBackend()` always does. Generation is Python-only, like MLX.
- `AppleConfig`: the session and decoding knobs the Apple backend applies —
  `use_case` (`"general"`/`"content_tagging"`), `guardrails`
  (`"default"`/`"permissive_content_transformations"`), `instructions`,
  `temperature`, `maximum_response_tokens`, and the flat sampling knobs
  (`sampling` as `"greedy"`/`"random"` plus `sampling_top`,
  `sampling_probability_threshold`, `sampling_seed`). Passed via
  `RunSpec(provider_configs={"apple": AppleConfig(...)})`.
- Structured output on the Apple backend dispatches through the core's new
  `apple` strict-schema dialect, nested response models included. Apple's
  schema importer rejects JSON Schema `pattern`, so the dialect strips it: a
  `Field(pattern=...)` constraint is not enforced during generation and can
  still fail `model_validate` afterward. Self-referential models extract
  cleanly; only a mutually recursive pair (A referencing B referencing A)
  degrades, coming back as an error `Response` rather than a crash.

## [0.10.0] - 2026-07-19

### Added
- `ClaudeSdkBackend` (`claude-sdk`): an in-process Claude backend over the
  `claude-agent-sdk` package, whose wheel bundles the Claude Code CLI — no
  install beyond `uv add "spawnllm[sdk]"`. It authenticates with the same
  ambient subscription OAuth as the standalone CLI (keychain login or
  `CLAUDE_CODE_OAUTH_TOKEN`), registers first in the auto-selection chain, and
  takes the `general` specialty; schema strictification and result resolution
  still dispatch through the core's claude dialect. Python-only, like MLX —
  the core and the Go/Rust bindings never learn the provider.
- `RunSpec.api_auth` (default `False`), threaded through `call`/`extract`, the
  `spawnllm call --api-auth` flag, the Rust builder, and the Go spec.
- The `capabilities` op exposes each provider's API-key env vars as
  `api_key_vars`.

### Changed
- **Child processes no longer inherit provider API-key env vars by default**,
  in all three languages: every exec plan carries `env_unset` (claude:
  `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN`; codex:
  `OPENAI_API_KEY`/`CODEX_API_KEY`; gemini: `GEMINI_API_KEY`/`GOOGLE_API_KEY`;
  antigravity: `GEMINI_API_KEY`/`ANTIGRAVITY_API_KEY`), and each host strips
  those keys from the inherited environment before the plan and spec overlays.
  A stray exported key can no longer silently switch billing from your CLI
  login to API credits; opt back in with `api_auth=True`. An explicit
  `RunSpec.env` entry always survives the strip. Auth probes still read the
  ambient environment, so a Gemini-family backend that reports ready via an
  API key alone needs `api_auth=True` at run time.

## [0.9.1] - 2026-07-19

### Fixed
- A nonzero-exit `claude` run now surfaces the CLI's own failure reason: the
  core's `resolve` op reads the error envelope claude writes to *stdout* on
  failure ("Failed to authenticate: OAuth session expired and could not be
  refreshed", "You've hit your session limit · resets 9pm") instead of the
  usually-empty stderr, which rendered every such failure as a blank
  `claude exited 1: `. Envelope cost/usage accounting on the exit path is
  unchanged. When no error envelope is present the stderr tail is used as
  before, now falling back to the raw stdout tail when stderr is empty (all
  providers).

## [0.9.0] - 2026-07-19

### Changed
- **The Python package now runs on `spawnllm-core`**, the same Rust engine the Go
  and Rust bindings use: argv planning, output parsing, strict-schema transforms,
  JSON extraction, retry policy, auth probes, and Claude isolation seeding all
  dispatch through the core's wasm32-wasip1 build, loaded via `wasmtime`. The
  hand-written Python duplicates are gone; Python owns only I/O — subprocess
  spawning, temp files, the keychain, HTTP, and the MLX engine. Public API is
  unchanged.
- The conformance oracle inverted: `rust/conformance-gen` now generates the
  golden vectors from the core (byte-identical to the retired Python generator
  on the whole committed corpus), and Python replays them through its wasm glue
  exactly like Go does. A behavior change now lands core-first: edit the Rust
  core, regenerate vectors, and every host inherits it.
- The wasm blob is no longer committed; every surface builds it from source
  (`bash scripts/build_wasm.sh`, CI artifact job, release workflows). Wheels and
  sdists ship the freshly built blob and stay `py3-none-any`.
- Edge-case output now matches the core's serialization: large-exponent floats
  format as `1e20` (not `1e+20`), the Claude isolation seed writes sorted-key
  raw-UTF-8 JSON, a `RunSpec.schema` given as a pre-serialized *string* is
  parsed and re-serialized rather than passed through byte-for-byte, and JSON
  extraction recognizes only objects and arrays — a bare scalar reply no longer
  parses as a structured value (it never could through Go or Rust).
- Tests that patched per-backend auth internals patch
  `spawnllm.backends.base.subprocess.run` instead.

### Removed
- `openai` and `anthropic` are no longer runtime dependencies — the core's
  `strict_schema` op replaces their private transform functions. They remain in
  the `dev` extra, where a cross-check test pins the core against the live SDK
  output.
- The Python conformance generator (`tests/conformance/`) and the per-backend
  argv/parse internals it snapshotted (`build_command` bodies, `result_text`,
  `result_value`, `envelope_error`, `schema_arg`, `structured.first_json_value`,
  `is_transient`, `backoff`).

## [0.8.0] - 2026-07-19

### Added
- Go (`github.com/yasyf/spawnllm/go`) and Rust (`spawnllm` on crates.io) bindings
  covering the full portable surface — `run`/`call`/`extract`, backend selection,
  and status — against the claude/codex/gemini/agy CLIs and OpenAI-compatible
  endpoints. All drift-prone logic lives once in the new `spawnllm-core` Rust
  crate: linked natively by the Rust crate, embedded as a wazero-run WASM blob by
  the Go module (no cgo), and pinned to the Python implementation by 117 shared
  conformance vectors generated from it (`tests/conformance/`). Versions release
  in lockstep across all three languages.

### Changed
- **Breaking:** `ClaudeConfig.tools` is now `tuple[str, ...] | None` instead of a
  raw flag string: `None` keeps the CLI's default toolset, `()` disables every
  built-in tool (emitted as `--tools ""`), and names spread variadically
  (`("Bash", "Read")` → `--tools Bash Read`). The old empty-string sentinel
  (`tools=""`) becomes `tools=()`.

## [0.6.2] - 2026-07-14

### Added
- `CodexConfig.service_tier` (default `"fast"`), emitted as `-c service_tier=<value>`
  on every `codex exec` invocation; `None` drops the flag. Isolated runs pass
  `--ignore-user-config`, which silently dropped a user's `service_tier = "fast"`
  pin in `~/.codex/config.toml` and turned xhigh/long prompts into 10-30+ minute runs.
- `CodexConfig.developer_instructions`, emitted as `-c developer_instructions=<value>`
  and serialized as a TOML string so the value always arrives as a string (codex
  parses `-c` values as TOML; a bare `true` would otherwise coerce to a boolean).
- The codex argv always passes `--color never`, keeping ANSI codes out of the streamed log.

## [0.6.1] - 2026-07-13

### Added
- `OpenAiEndpointBackend` — an `LlmBackend` that POSTs to any OpenAI-compatible
  `/chat/completions` endpoint over raw `httpx` (no subprocess), with structured
  output via a strict `response_format` json_schema. Constructed explicitly with
  a `base_url` + literal `model`; never auto-selected. Its `transport` param
  injects an `httpx.AsyncBaseTransport` into the async client, so a caller can
  supply a record/replay caching transport.

## [0.5.5] - 2026-07-05

### Fixed
- The `codex` backend passes `--skip-git-repo-check`, so `codex exec` no longer
  refuses to run when `cwd` is an untrusted or non-git directory (it exited with
  "Not inside a trusted directory and `--skip-git-repo-check` was not specified").
  The read-only sandbox already confines the run, so the trust gate added nothing
  and only silenced structured verdicts made from scratch directories.

## [0.5.4] - 2026-07-02

### Fixed
- Isolated `claude` runs seed auth from the caller's effective config home
  (`$CLAUDE_CONFIG_DIR` when set, else `~/.claude`) instead of hard-coded `~/.claude`
  paths, and fall back to the home's macOS Keychain item
  (`Claude Code-credentials-<sha256(home)[:8]>`) when the home has no
  `.credentials.json` file. Sessions under a relocated config home (cc-pool) no longer
  run isolated spawns with stale or missing credentials.

## [0.4.0] - 2026-06-22

### Added

- `RunSpec` and `RunResult`: a spec-driven execution contract. `RunSpec` carries
  the common fields spawnllm translates per backend (`prompt`, literal `model`,
  `schema`, `agent`, `cwd`, `env`, `timeout`, `max_attempts`) plus
  `provider_configs`, and `RunResult` returns raw `stdout`/`stderr`/`returncode`.
- `ClaudeConfig`, `CodexConfig`, and `GeminiConfig`: typed provider configs that
  the matching backend applies, exposing each CLI's real flags (Claude's
  permission/mcp/system-prompt/settings/disallowed-tools/budget/turns zoo,
  Codex's sandbox knobs, Gemini's approval mode and extensions).
- `run`/`run_sync`: async-first raw entries that select a backend, retry the
  transient `529 Overloaded` envelope with backoff, and return a `RunResult`.
- `call`/`call_sync`: prompt-ergonomic entries that map tiers to literal models,
  serialize the response schema, and parse the structured result.
- `CliBackend`: the subprocess mid-class carrying the argv/`Invocation` machinery
  and spec-driven `build_command`.
- `MlxBackend`: an opt-in local backend adapting `MlxEngine` to the execution
  contract. It is constructed explicitly and never auto-selected.

### Changed

- The backend contract is now spec-driven: `LlmBackend` exposes
  `aexecute`/`execute` taking a `RunSpec`, and `CliBackend.build_command(spec)`
  builds the invocation from the spec's common fields and provider config.
- `call` is now `call`/`call_sync`: the canonical entry is async with the bare
  name, and the sync companion takes the `_sync` suffix.

### Removed

- BREAKING: `ClaudeCliBackend.cc_sentiment`, `build_argv`, `inline_system_prompt`,
  `verbose`, and the static `parse_result_envelope` are gone, along with the old
  synchronous `call` signature. Drive the backend through `RunSpec` +
  `ClaudeConfig` and `run`/`run_sync`/`call`/`call_sync` instead.

## [0.3.1] - 2026-06-19

### Added

- `call` accepts `cwd` and `timeout`, forwarding both to the spawned CLI so
  callers can run the backend in a chosen working directory and bound its
  runtime. `timeout` keeps the previous fixed value of 180 seconds as its default.

## [0.3.0] - 2026-06-18

### Changed

- `schema_for` is now a method on `LlmBackend`, so each backend emits the strict
  JSON schema its CLI expects. The Claude backend applies the Anthropic SDK's
  `transform_schema` and the Codex backend the OpenAI SDK's
  `to_strict_json_schema`. `openai` and `anthropic` join the runtime dependencies.
- Backends build their invocation through `backend.invocation`, a new
  `Invocation` seam carrying argv, stdin, an optional result file, and any temp
  files to clean up. The Codex backend now reads its final message from a `-o`
  file instead of its interactive stdout log.

### Removed

- The top-level `schema_for` function is gone; call `backend.schema_for(model)`
  instead. This is a breaking change to the public API.

## [0.2.0] - 2026-06-18

### Added

- Gemini-family fallback backends for when Claude and Codex are unavailable.
  `GeminiCliBackend` drives the `gemini` CLI and `AntigravityCliBackend` drives
  its `agy` successor, both authenticating OAuth-first with no injected API keys.
  `gemini` reads its credentials from `~/.gemini/oauth_creds.json` while `agy`
  reads the macOS keychain, and both produce structured output by prompt-injecting
  the JSON schema since neither CLI exposes a schema flag.
- `select_backend` returns the first installed and authenticated backend, trying
  claude, then codex, then agy, then gemini, and accepts an optional specialty to
  reorder that chain. It raises `BackendUnavailable` when none are ready. `call`
  now auto-selects a backend when none is passed.
- `spawnllm status` reports each backend's install and auth state and the
  selected backend. `gemini` and `antigravity` are now valid `spawnllm call
  --backend` choices and appear in `spawnllm backends`.

### Changed

- Status checking now spans every backend. `check_status` is a method on each
  `LlmBackend` and returns the provider-neutral `BackendReady`,
  `BackendNotInstalled`, or `BackendNotAuthenticated`.

### Removed

- The Claude-specific `ClaudeStatus`, `ClaudeReady`, `ClaudeNotInstalled`, and
  `ClaudeNotAuthenticated` types and the standalone `check_status` function are
  gone. Use `BackendStatus` and `backend.check_status` instead. This is a
  breaking change to the public API.

## [0.1.3] - 2026-06-10

### Fixed

- `parse_structured_output` now unwraps the single result-envelope object the
  Claude CLI emits with `--output-format json`. Previously only stream-json
  event lists were handled, so the envelope failed validation instead of
  yielding its `structured_output`.

## [0.1.2] - 2026-06-10

### Fixed

- The Claude backend no longer sets `CLAUDE_CODE_SIMPLE=1` in the subprocess
  environment. On current Claude CLIs the flag breaks claude.ai keychain auth,
  so every spawned call failed with "Not logged in".

## [0.1.1] - 2026-06-10

### Changed

- `parse_structured_output` and `extract_structured` are typed generically
  over the response model. Passing `response_model=SomeModel` returns
  `SomeModel`, not `str | BaseModel`, so consumers no longer need a cast.

## [0.1.0] - 2026-06-10

First release, published to PyPI as `spawnllm`.

### Added

- Claude and Codex CLI backends with structured Pydantic output and
  small/medium/large model tiers.
- Subprocess transport: `run_cli`, `arun_cli`, `collect_process`, and
  `map_concurrent`.
- Local MLX engine with adapter fusion, prompt-cache reuse, and batched
  generation.
- Click CLI: `spawnllm backends` and `spawnllm call`.

[Unreleased]: https://github.com/yasyf/spawnllm/compare/v0.13.4...HEAD
[0.13.4]: https://github.com/yasyf/spawnllm/compare/v0.13.3...v0.13.4
[0.13.3]: https://github.com/yasyf/spawnllm/compare/v0.13.2...v0.13.3
[0.13.2]: https://github.com/yasyf/spawnllm/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/yasyf/spawnllm/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/yasyf/spawnllm/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/yasyf/spawnllm/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/yasyf/spawnllm/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/yasyf/spawnllm/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/yasyf/spawnllm/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/yasyf/spawnllm/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/yasyf/spawnllm/compare/v0.6.2...v0.8.0
[0.6.2]: https://github.com/yasyf/spawnllm/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/yasyf/spawnllm/compare/v0.6.0...v0.6.1
[0.5.5]: https://github.com/yasyf/spawnllm/compare/v0.5.4...v0.5.5
[0.5.4]: https://github.com/yasyf/spawnllm/compare/v0.5.3...v0.5.4
[0.4.0]: https://github.com/yasyf/spawnllm/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/yasyf/spawnllm/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/yasyf/spawnllm/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/yasyf/spawnllm/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/yasyf/spawnllm/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/yasyf/spawnllm/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/yasyf/spawnllm/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/yasyf/spawnllm/releases/tag/v0.1.0
